# pythontk/file_utils/ma_file

**Role**: The file converter: a Maya scene (`.ma`) and a Blender scene, each made from the other by reading the file and applying one mapping. This package reads and writes the `.ma` with no Maya and names no host; blendertk's [`env_utils/ma_file`](../../../../blendertk/blendertk/env_utils/ma_file/) makes and states Blender's side. The transfer that runs it (documents, landing order, bridges) has [its own rules](../../core_utils/handoff/AGENTS.md).

**Nav**: [← pythontk](../../../AGENTS.md) · [← root](../../../../AGENTS.md) · [the mapping and its known issues](../../../docs/reference/formats/scene_conversion.md) · [the design](../../../docs/design/scene_conversion.md)

**What it is for** (a change names the goal it serves):

1. **The file stands on its own**: any Maya opens the `.ma`, any Blender the `.blend`, with no tool of ours, no file beside it and nothing to finish.
2. **There and back is the scene as it was**: from either app, as many times as it travels, less construction history.
3. **Nothing live is baked**: a key stays the key a person set, a rig a rig its controls drive.
4. **What cannot cross is said**: by name, in the log, its place kept.

## The data rules

- **A pure mapping.** The result depends on what the file holds, never on who wrote it, which trip it is, what tool is installed or which frame it stands at: a scene that plays is read, landed and judged at the one frame `MaEval.measured_at` picks. A scene made in Blender, one returning from Maya and one made outside our tools map alike.
- **What we convert to has the shape a person working in that app would have made**: a joint is a bone, a blend shape a shape key, a control a bone or a curve; no helper where the app has a native way.
- **The app's own word first.** In order: the other app's equivalent; the same thing said another exact way (an uneven NURBS as Bezier pieces, math as a node tree); the attribute itself, riding the other app's node by name, with the nearest effect shown; then left out, and said.
- **One app's settings ride by name.** Maya's keep their long name on Blender's node, Blender's are spelled as Maya's are (`show_in_front`: `showInFront`). Which exist is asked of the app (`MaNodeTypes`, `bl_rna`), never listed by hand; only what a conversion states by other means is (`MaEval.STATED`, `Settings.STATED`). Only what differs from the app's default rides.
- **A mark only where the reader's own rule would land otherwise.** The rule is tried first (`trial`, `look`, `length`); a file whose every thing lands by rule carries no mark. A mark is declared once (`MaNodes.MARKS`, `NodeUtils.TRANSFER_PROPS`), is no attribute a person gave, and never tells which trip it is or keeps a copy.
- **No record of a trip.** No copy of the source, no ids, no history in either file.
- **Exact math, measured.** A formula is worked out from its parts and held to numbers read in the app itself, for unusual values too (negative scale, uneven weights, every rotate order). "Close" is a known issue with its size.
- **Both directions are one declaration** wherever the two halves can share it (`SceneCrossing`, `MaNonLinear`, `MaCurveShape`, `MaLightTable`, `LatticeKeys`).

## Where code goes

| Part | Holds |
|:--|:--|
| `ma_text`, `ma_edits`, `ma_eval`, `ma_math`, `ma_functions`, `ma_quaternions` | the text as nodes, a reference's edits with it; what they compute at a frame. The rule of a math node is said once, in `ma_functions`: the evaluator, the rig reader and the rig writer all take it from there |
| `ma_cut` | some objects of a file, and what they are worked out from, as a small file to import: every statement as it stands, no value read |
| `ma_nodes` | what stands in the scene and how it moves; the marks |
| `ma_shapes`, `ma_surface`, `ma_nurbs_surface`, `ma_rivets`, `ma_lattice`, `lattice_keys`, `ma_nonlinear`, `axis_deform`, `ma_smooth`, `ma_cameras`, `ma_lights`, `ma_sky`, `ma_materials`, `ma_shaders`, `ma_sequences` | one kind of thing each, both ways where it can |
| `ma_rig_reading`, `ma_scene`, `ma_rigging`, `ma_expression`, `ma_humanik*`, `ma_ik`, `ma_bend`, `ma_reach`, `ma_ramp`, `ma_bendy_bones` | a rig as the neutral `RigGraph`, read and written |
| `ma_history` | what each record changed of the text, told by the text itself, so one is taken back while others stay |
| `ma_turns` | a turn keyed by quaternion: how Maya plays three curves as one, and the curves of one app that play the other's, on a person's keys |
| `ma_deforms`, `ma_stack`, `ma_deform_numbers`, `ma_blend_shape`, `ma_shape_weights`, `ma_cluster`, `ma_falloff`, `ma_wire_deformer`, `ma_mush` | what moves a mesh, in Maya's order of them, whether each works, and what of it Blender plays; a blend shape's targets; a weight as a number of the node that draws the mesh, so any record drives it; a cluster as a weighted bone, a soft modification as one whose weights are how far each point is |
| `ma_clips` | the clips a scene keeps by name, those that play and those that wait: the Time Editor's animation sources |
| `ma_time_editor` | what the Time Editor plays: its clips, their tracks and how they mix |
| `ma_mesh_steps`, `ma_played_steps` | a mesh's modeling history: what each step that keeps the points and faces makes of it, by a law measured in Maya; a number of it, or of a curve's points or history, that something plays, as a target of a blend shape, held against the history itself, in the text before anything is read |
| `ma_still` | the math nothing moves: each wire that carries its number made that number, before anything is read; what a node only passes on: each wire from what feeds it; keys that go through a unit conversion, as keys of what they end in; a setting a person made on such a node, named |
| `ma_many_shapes`, `ma_several_curves` | a transform that draws several things: each past the first on a transform of its own; its curves one curve, what each has of its own under both names (`<shape>.<attribute>`): in the text before anything is read, and back on the way home, so that no reader has the case |
| `ma_colors` | the color a control is drawn in: which override, layer or wireframe color wins, and one written; Blender's half is `rig_utils/_control_colors` |
| `ma_layers`, `ma_mutes`, `ma_bookmarks` | animation layers: how Maya plays them, told as `AnimationLayer`s, and written; a channel's `mute` and the keys under it; the Time Slider's bookmarks |
| `ma_parts`, `ma_shading`, `ma_landing` | writing: keys, skins, shaders, then what a sender states |
| `ma_records`, `ma_key_stash` | what our tools keep in the scene: its records, and the keys parked beside what plays |
| `ma_reading`, `ma_unread` | the reader's front door; what only Maya can work out, and what is left out |
| blendertk `ma_making`, `ma_stating` | making Blender's data, stating Blender's scene; their `_<kind>` modules hold one kind each, `_left_out` names what stays behind (`ma_unread`'s other half); a surface's cage is `node_utils/_nurbs_surface`, a node group any tool may use |

A node is called what its path says (`RigGraph.leaf`), never what its id spells, and what is made of names stays in the first one's namespace (`MaText.named_after`).
A kind of thing gets a module of its own; `ma_making` and `ma_stating` only call it. It names `MaEval` in annotations alone (`TYPE_CHECKING`): the evaluator imports the kinds, at its top.
What no node can say is raised as `ptk.RigRefusal`; any other exception is a fault of ours.

## Adding or changing a mapping

1. Set it to unusual values in both apps, headless, and write down what each file holds and each app draws.
2. Declare it once, host-free, with the formula; then the two directions.
3. Red tests first: the declaration against the measured numbers (`tests/test_ma_<kind>.py`), and two laps in Blender (`blendertk/tests/test_ma_<kind>.py`).
4. Add it to the odd scenes (`m3trik/tests/rig_transfer/odd_maya.py`, `odd_blender.py`), which hold each original against its own round trip.
5. Add it to the compiled scenes, each case still files or a function of its own, all run joined as one scene; those named after `--` run by themselves:
   - *from Maya*: `tests/fixtures/ma_<name>.ma.gz`, beside it as `.json.gz` what real Maya plays of it, and a row of `SCENES` in `blendertk/tests/test_maya_scene_trip.py` (`tests/ma_cases.py` joins them, each in a namespace);
   - *from Blender*: a function under `@scene()` in `blendertk/tests/test_blender_scene_trip.py`, its docstring the bug;
   - a new row of the page, mark, sentence of the log or word of the rig contract is red until a case brings it about, or is listed with the reason none does (`test_held_cases.py`, `marks.py`, `notices.py`, `rig_words.py`).
6. Update [the mapping page](../../../docs/reference/formats/scene_conversion.md) in the same change: its row, or its known issue. A known issue that is work is a backlog entry too; one that is fixed leaves both.

**Proof**: `test_ma_*.py` here and in blendertk; `blendertk/tests/test_ma_every_type.py` (one of every type each app has); `tests/test_conversion_page.py` holds the page to the marks; `m3trik/tests/rig_transfer` runs both apps and compares whole scenes. A row of its tables that gets worse is a failure, never a table to rewrite.

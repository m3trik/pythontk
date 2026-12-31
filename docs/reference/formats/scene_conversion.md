# Scene conversion

What each thing in a Maya scene becomes in Blender, and back: the mapping the file converter applies, for anyone reading
a converted file, or changing the converter.

## The rule

- **A file in, a file out.** A Maya scene is its `.ma` text, read and written with no Maya; a Blender scene is read and
  made in Blender. The converted file needs no tool of ours, and no file beside it but the images and sounds it names.
- **The same file gives the same result**, whoever wrote it and however often it has traveled. A scene converted there
  and back equals itself, setting by setting, less its construction history and what [the known issues](#known-issues) name.
- **Nothing live is baked.** A key stays the key a person set, with its tangents; a constraint, a driver and a control
  rig stay live. What the tables and [the known issues](#known-issues) do not name as sampled is not.
- **Two ways out of Maya.** From an open Maya, what only Maya works out (a simulation, a plug-in's node, steps
  still live in the history) is worked out there first and arrives as keys or as the shape it makes. In a closed `.ma` read
  with no Maya it holds still: *baked* below means the first, and the second keeps the pose or the mesh the file holds. The
  log names each.
- **Units and axes**: Maya's Y up and centimeters, Blender's Z up and meters. A Maya file in any working
  unit, or in radians, is read exactly, its rig too. A scene is shown in the units it was worked in, there and at
  home, and the numbers in its expressions stay as typed. The unit each app starts with is the other's: Maya's centimeter
  arrives as Blender's meter. A scene that holds work keeps its own. A Blender scene's *Unit Scale* is honored, its rig too. A Z-up Maya file is read as one, and
  written as one into a Maya whose scene is up along Z, with the same rig as a Y-up one: a root made in a scene up the other way
  holds the change in its rotate axis, so its channels are the ones it had. The scene
  keeps its own frame rate, and keys keep their seconds; one Maya has no unit for plays there at the nearest it has, each
  key at its frame.
- **What only one app has rides by name.** A setting with no equal is kept on the other app's node under its own name, a
  custom property or an added attribute, and set again on the way back. Only one that differs from its default rides.
- **What cannot cross is named in the log**, and the object keeps its place. What plays in one app and stands still in the
  other stands as at the scene's first frame. Where something there is still next to nothing for the size it comes to (a prop
  that pops in, under a tenth of its largest along any axis), it stands as at the first frame at which the fewest are.
- **A fault costs what it was met at.** Where the converter itself fails on one node, constraint, driver, material or light,
  that one arrives as keys, plain, or without the part that failed, as the log says. What drives the same node as a
  failed constraint is keyed with it, and so is what followed a control whose own motion was lost. The rest of the file
  arrives as it does without the fault.

## Objects and places

| Maya | Blender | Notes |
|:--|:--|:--|
| transform | object | channels and keys as set, turns past 360 degrees too |
| group | Empty, drawn at almost no size | |
| locator | Empty, Plain Axes, its size the locator's scale in the scene's working unit, as Maya draws it | |
| a transform that draws several things: a second mesh, a light beside a mesh, curves beside a surface | an object for each past the first, under it and at no move from it, named as its shape | the first is a mesh, then a camera, a surface, curves, a light; all its curves are one object. They return as shapes of one transform; one that was moved, keyed, given something or has something under it since returns as a transform of its own |
| several curves under one transform, beside a mesh too | one curve object that holds them all | live, and each a shape of its own again at home. What one of them has of its own (an attribute, a color, its switch) is a property of the curve's data, `<shape>.<attribute>`; `curveNames` keeps their names. One that a path or a point goes along, or that something bends by itself, is an object of its own under the control or its bone, and a shape of it again at home (one a skin bends: a node under it) |
| joint | bone | runs to its first child; a chain's end is as long as the bone before it. One that nothing draws and that rests at its parent's tip is a connected bone: turn *Connected* off to slide it. Any other is free |
| node over a skeleton | the armature; one that draws something is that object, the armature under it | *Rest Position* rides it by name, `posePosition`; one under another armature's bones says it posed too, and lands as an armature of its own. A group sized unevenly as its joints were bound, or since over an IK chain or a joint that sets a sized parent's size aside, is an object over an armature of its own: no bone passes such a skew on. Under a **joint** sized so, the joints that take its size are one, hung on that joint's bone. A mesh skinned to joints of several armatures is worn in the one over them all, where a hidden bone follows each joint of another; at home it is one skin on the joints themselves |
| joint with curves of its own | bone, the curves its custom shape | a bone's custom shape is curves of its joint, a mesh's edges included, and *Draw Style* is None |
| a joint's *Draw Style* None, without curves | its bone hidden in *Pose Mode* | neither app draws or picks it, and both show what it holds; its style and its own switch ride on the bone, and a style that plays hides it as it plays. A bone hidden in Blender is its joint switched off, or, where it holds something that shows, a joint of that style. *Bone*, *Joint* and *Multi-child as Box* are a drawn bone, the last two riding by name |
| rotate order | rotation mode | |
| rotate curves in a quaternion interpolation (slerp, squad, tangent dependent) | the four curves of a quaternion | on the same keys. Where the rotate order is not `xyz`, or one angle is read, driven or limited by itself, the three angles, with helper keys; they return as Maya's own |
| rotate curves, in quaternion interpolation where Maya's own play is Blender's, else by angles | the four curves of a quaternion, or of an axis and an angle | on the same keys, the rotate channels free to key; a helper key only where no curve on a person's keys plays the same; one angle's curve alone where a quaternion whose other numbers are not keyed with the rest turns about that one |
| rotate pivot and scale pivot, one point | the origin, with Delta Location | where the two stand apart, the one point a turn and a still scale are both about; Maya's two ride by name |
| a rotate pivot the origin cannot be: a light's, a camera's or a lattice's; one the size is keyed or driven about another than; a keyed one; that of a node whose mesh others draw too | a Pivot constraint, *Rotate Pivot*, last on the object, that names no target | the object's channels are the node's. A keyed pivot is keys of its *Offset* and of Delta Location. Where a constraint places or turns the node, a Transformation of no input, *Pivot Stand*, stands before it. A node that nothing moves has neither: its pivots ride by name |
| rotate axis of an object whose turn is keyed, driven, limited or read | a Transformation constraint of no input, *Rotate Axis*, after what else turns it | one fixed turn after the object's own. Of a turn that stands still it is in the object's rotation, and rides by name |
| rotate axis at a root | Delta Rotation | the turn between Y up and Z up |
| joint orient | the bone's rest | rides the bone by name where the skin was bound with the joint turned: the rest holds both |
| a joint that sets its parent joint's own size aside (`segmentScaleCompensate`) | *Inherit Scale*: *None* where nothing over that parent can bring a size; *Full* where something can and the parent has no size of its own; else *None* and a Copy Scale, *Size From Above*, of the bone whose size reaches that parent | a control sized evenly grows the whole limb, stretching or not. The switch returns as it was, and a bone a person set to *None* returns as one that sets it aside |
| translate of a joint that stands turned from its parent's axes | the bone's location, its *Local Location* off, where something plays or reads it | each Maya channel is one channel; rides by name where a landing would set it the other way |
| turn of a joint bound turned, one of its angles driven or read by itself | the bone's Euler rotation, under a Transformation constraint that holds one fixed turn (`Turn Counts From`) | the bone's angles are Maya's |
| rotate axis of a joint, or of what stands still | part of the bone's rest where a rig turns the joint, else of its turn | rides by name, and is stated again on the way back; so is the *Rotate Order* of one whose turn is a quaternion here |
| shear | `shearXY`, `shearXZ`, `shearYZ` on the object, and a modifier that shows it on a mesh | a curve, or anything else drawn, is not shown sheared; what hangs under it stands right |
| inherits transform, off | an object at the root that names what it hung under | |
| a file reference | the referenced scene's own nodes, under the group *Group Reference* made | read from the file it names; a send from an open Maya writes them in |
| instance | objects that share their data | of a mesh or a NURBS surface that a skin or a lattice bends, each but the first wears a modifier (*Instance*) that draws the first's points, live, in its own materials |
| an instance whose places wear other materials | objects that share their mesh, those materials in their own slots | |
| a group and what it holds | an Empty that places a collection | Blender's alone: each place gets nodes of its own, an instance of the shape where the file holds it standing the same |
| display layer | collection, and a bone collection for its joints, which are hidden while it is off | what plays of it is keyed on the scene, `<layer>.<setting>`, as a collection has no keys: its color plays, its switch does not (see the known issues) |
| set | collection, and a bone collection for its joints | a collection's color and custom properties ride its set |
| visibility | hidden in the viewport and in renders | the finer switches of both ride by name. A node's own switch and its shape's are each themselves, keys and drivers included: where one of them alone hides a node, the hide flags are it; where more do, each is a property `visibility` (of the object, and of its data; a mesh's, and a locator's shape, on `drawn.visibility` of the object) that the flags read, with what hides whatever holds the node. Maya's others, a *Drawing Override*'s and *LOD Visibility*, hide it too; one that plays returns so, and stands in Blender (see the known issues) |
| a compound whose parts are its own name and their places (`pair0`, `pair1`), one of them keyed or driven | one custom property of that many numbers | an array in Maya while nothing moves a part of it: Maya keys none |
| an attribute a person added (`addAttr`) | custom property | its limits, rest, choices (*enum*), color, lock and nice name (`foot roll` beside `foot_roll`); its own keys. It has `_` after its name there where Maya, or this converter, would take that for something else: a channel (`scale`, `tx`), a short name of anything the node has (`ca` on a light), what the light's own statement says (`intensity`), one of the marks below (`givenName`), a text called as what is said of another (`grip_description` beside `grip`), a second one Maya would spell alike. `visibility` is the switch itself |
| that attribute, where what plays it goes past its *Minimum* or *Maximum*: its keys, a curve's swing between two of them, a wire, a layer | an open end, with a soft one in its place | Maya holds at its ends what a person sets and nothing that plays; Blender holds both. So such an end lands soft: a drag still stops there, typing does not. It comes home as the attribute's own (`maya_ends` keeps it). An end nothing passes stays hard. A Blender property keyed past its hard ends goes with its keys held there, one more key wherever it reaches or leaves one, and a driver of one through a `clamp` |
| limits of translate, rotate and scale | *Limit Location*, *Limit Rotation*, *Limit Scale*, in the owner's own space | each holds the channel, live; what reads the channel reads it held. A bound, and what switches it on, stay keyed or driven as they were, by a channel of the very node too, and may be read. Ends of a turn that cross or are switched apart are two limits, the least first, and so are any that cross on an axis that runs the other way. Keys that go past a limit where Blender's own would hold them elsewhere (past half a turn, a size that comes round; between two frames too) hold themselves by a *Limits* modifier on their curve, *Channel Limits*, and return as set. Where Blender's own limit cannot hold (a mirrored object's turn, a size limited only below 0), the curve alone holds, the limit rides as a property, and the log names it; where no curve can either, see the known issues. A limit across a joint's own axes (a bone at a slant to the one above it) is solved in Maya, live |
| a size of 0 | the smallest size there is, shown as 0.000 | as Maya itself makes it, so what hangs there, a constraint and a limit play on; it returns as 0 (see the known issues) |
| `<name>_description`, a text beside an attribute a person added | the custom property's description | |
| `<name>_choices`, a text beside a choice (*enum*) a person added | the identifiers, descriptions and icons of its choices | only where they say more than the words Maya shows |
| an attribute of several switches (`addAttr` of a compound of `bool`) | custom property of that many switches | Maya has no array of them |
| limits of a joint an IK turns | the bone's IK limits | the other joints go on until the chain reaches |
| an axis a joint keeps from its IK (*Degrees of Freedom* off) | the same, at the one value the joint has there | the switch itself rides by name (`jointTypeX`) |
| the color a control is drawn in: a *Drawing Override*, by index or RGB, on its shape, its transform or a group or joint above it; a display layer's; its *Wireframe Color* | the color of the bone, on its pose bone; of a curve object, its *Viewport Display* color | the color Maya draws it in at that place, by whichever of those wins there: an index by Maya's own palette, an RGB as the scene's view shows it. What was set rides by name where Blender's color alone would not write it again, digit for digit, so an index returns as that index and a group's color stays the group's; a property of these changed in Blender is the color the file returns with, and the one it lands in next. One whose own RGB is all there is to say has no such property. An index that is keyed or driven plays, and so does what picks the color: a switch, *RGB* or *Index*, the display type, *Use Object Color*. Bones show it in *Pose Mode*, curves once *Wireframe Color* is *Object* (see the known issues) |
| a *Drawing Override* by RGB on the control's shape, on the control itself where others share its curve; the *Wireframe Color* of a joint that no curve draws, its override where one above it has a color | a color set in Blender, or changed there: a theme's, a bone's own, an object's; one a group or a layer gave it that is over it no more | the unselected color, as Blender's factory theme has it. A color nobody touched is Maya's to say (`maya_color` tells which). The rest rides by name where that would not tell it: the theme's color (`colorPalette`), a selected bone's (`colorCustomSelect`), a mesh's (`color`), which draws nothing in Maya, for a material may read it |
| the other settings of a *Drawing Override*, and the rest | custom properties | nothing in Blender enforces them |

## Meshes and what bends them

| Maya | Blender | Notes |
|:--|:--|:--|
| mesh | mesh | UV sets, color sets, hard edges, creases of edges and points; normals only where a mesh has its own, not those either app would show by itself. What an open Edit Mode holds is in the file, and it stays open |
| a primitive whose history is live (cube, sphere, cylinder, cone, plane, torus, pyramid, prism, pipe) | mesh | made from its settings, as Maya makes it, UVs included |
| a modeling history that keeps the points and faces: UVs projected (planar, cylindrical, spherical), cut, sewn, moved, flipped, normalized, copied or deleted; edges softened or hardened; faces reversed; vertices, edges or faces moved | the mesh as those steps leave it | each by Maya's own law, in their order; the steps themselves are not kept |
| a number of such a history that is keyed or driven, into which every point goes in a straight line (a plane's height, a cylinder's radius, how far a *Move Vertex* goes, a point's own offset) | a shape key a number, by its name, keyed or driven as that was | it rests as at the frame the scene is measured at, its first as a rule, and one on an animation layer stays on it. The numbers of one mesh are held against its history together; one a hand moves goes as far as the log says. It returns as a target of a blend shape, not as the step |
| edges no face has | the same edges of the mesh | in Maya straight curves beside the mesh, each saying which `vertex` its points are: Maya fails on a mesh that holds one. A point no edge has rides on the mesh, as `unjoinedPoints`: Maya opens one that holds it as data loss |
| *Quad Split*, on a mesh something is laid on | the corner each face of four starts at | Blender parts such a face from its first corner to its third; the face attribute `quadSplit` says which start a corner on, and they return as they were |
| skin cluster | Armature modifier, vertex groups | dual quaternion is *Preserve Volume*; a joint's *Hold Weights* is the group's lock; weights that do not add up to 1, which Blender takes as shares, are *Normalize Weights: Post*; the rest of its settings ride the mesh, `<skin>.<setting>`; a mesh made in Blender that hangs with its armature takes nothing of its parent in Maya, where its joints alone move it; an *Envelope* that stands still under 1 is the modifier's vertex group, `<skin>.envelope`; one that plays, or of a mesh moved since its bind, is an input of the *Skin Envelope* modifier, keyed as it was, with *Skin Held* before the Armature |
| a skin cluster, or a lattice's deformer, that a parenting stands for | parent type *Armature* or *Lattice* | the attribute `parentType`, by which it returns |
| joints along a bone, worked out live by one `expression` from two or three `decomposeMatrix` | a *Bendy Bone*, a joint for each place between two segments | its settings are attributes of its joint (`bbone...`), keyed or driven as they were; the skin holds to those joints by the shares Blender gives its segments |
| cluster | the *maya_cluster* node group, its handle the Empty it points at | weights are a vertex group of its name; its envelope is an input, keyed as it was |
| a skinned mesh its transforms move too: its own channels, or a group above it, moved since the bind | the same modifier between *Bind Place* and *Own Move* | the mesh stands where Maya's node does, its channels live; it returns as a skin on that node. Its joints are one armature's, under two groups too, unless a size is uneven (see *node over a skeleton*). Where something stands on the mesh, a hidden empty that stands as the armature does is read in its stead, so a rivet there may move a bone of that armature |
| a skinned mesh in no group, its joints under one moved, turned or sized since the bind | the mesh on its armature, its own channels kept, the difference in its parent's inverse | the common rig whose top group is sized and whose geometry is not. It follows that group, as in Maya; its channels return as they were, or as a hand moved them (`maya_parent` says it hangs at the root) |
| a skin whose *Geom Matrix* is wired from where its mesh stands over the rig's group (a `multMatrix`), in *Relative Space* Local | the Armature modifier of a mesh its armature does not carry, one of the two moved without the other, or of one something else hangs under | what moves the armature's object alone moves no point, in both; the mesh keeps its own channels and parent |
| a skin's *Relative Space* | Local rides the mesh, `<skin>.relativeSpaceMode`; Custom is an object *Own Move* reads | a Custom matrix that stands still returns as World, with the binds to match: the same points |
| blend shape | shape keys | on a mesh or a curve; a weight's driver is the key's: a wire, a driven key, an expression, math, a `combinationShape`. An in-between is a key a driver plays; a target's painted weights are the key's vertex group, one switched off is muted. An *Envelope* or a group's weight that stands still is in the shape, one that plays multiplies the weight. A slider's range is a clamp; its ends, its lock and *Relative To*, and a name Maya has not the characters for (`<weight>_givenName`), ride the blend shape, `<weight>_<setting>`; so does the name of the shape it rests in (`restShape`). Under a modifier that passes their sum through (Mirror, Array) each stays a target, of what the modifier makes of it. Several blend shapes on one mesh are one block of shape keys, and come home as they were, each by its name; so do targets in groups |
| blend shape after a skin, a lattice, a cluster or a bend | shape keys, held until their place by two modifiers (*Held*, and one of its name) | one more, further on, is a modifier for each target, played by its key; *Envelope* as above |
| blend shape target that is another mesh or NURBS surface, still live | a modifier that reads that object, played by the target's key | *Origin* Local or World; what it reads may be bent, skinned or moved itself |
| vertices moved on top of a deformer (*Tweak*) | a modifier after it, the moves an attribute of the mesh (`point_moves`) | they stay the shape's own moves, or a `tweak` between two deformers |
| `deltaMush` | the *maya_deltaMush* node group | Maya's formula; weights are a vertex group of its name, its envelope an input, keyed as it was. Blender's own Corrective Smooth is a `deltaMush` there, near to it, and itself again here |
| `softMod` | the *maya_softMod* node group on the mesh or the curve, its handle the Empty it points at | Maya's formula, live: radius, center, falloff curve and envelope are inputs, radius and envelope keyed as they were on a mesh; weights are a vertex group of its name, and with *Falloff Masking* off the points it is given are one more, `<name>.given` |
| `wire` | the *maya_wire* node group on the mesh or the curve | Maya's formula, live whatever moves its curves and their bases; painted weights are a vertex group of its name, a mesh's envelope an input, keyed as it was |
| a deformer's *Envelope*, a non-linear deformer's settings, driven | a driver on that input of its modifier | a wire, a driven key, an expression or math; what reads such a number reads what drives it, for Blender reads a driven one late |
| a deformer's *Node State* | its modifier shown or hidden, in the view and in renders; of a blend shape, a factor of its weights | any deformer, on a mesh, a curve or a lattice: *Has No Effect* and *Blocking* are hidden, the others shown; keyed in steps, or driven, live both ways. A modifier hidden here goes home as *Has No Effect* |
| smooth mesh preview | Subdivision modifier, Catmull-Clark | levels, render levels, borders, UV borders; creases show alike. It lands with *Limit Surface* off, as Maya shows it; a hard edge Maya shows soft adds *Soft Edges*. Other settings ride the mesh, Blender's as `subdivision<Setting>` (its name, that its faces are shaded flat, whether it shows where the preview does not say). Where something stands on the mesh it lands switched off |
| lattice | Lattice object and modifier | where Blender's own bends otherwise, a node group that works Maya's formula; weights, or a part of the mesh, are the modifier's vertex group |
| a cluster, a blend shape, or keys, on a lattice's own points | a Hook, shape keys, or keys on the points of the Lattice | live, and the same nodes at home; a shape key's driver is the weight's wire, driven key, expression or math. A lattice a skin, a delta mush, another lattice, or one cluster that takes it whole moves is a cage of its points, dressed as a mesh is; so is one Blender's own would bend otherwise |
| bend, twist, flare, squash, sine, wave | Simple Deform where it draws the same, else a node group named for the deformer | live, its inputs named as Maya names them; weights, or a part of the mesh, are a vertex group |

## Curves, surfaces and hair

| Maya | Blender | Notes |
|:--|:--|:--|
| NURBS curve | NURBS spline, Poly at degree 1 | degree 1 to 5, weights, closed and periodic; uneven knots as the same curve in joined Bezier pieces; a periodic one of no more spans than its degree as an open one of every point Maya has, which ends where it starts, and is periodic again at home where what moves it moves its ends alike |
| control points of a curve, or a number of its history (a circle's radius), keyed or driven | a shape key for each number that moves, keyed or driven as that was | live both ways; they return as targets of a blend shape, each by its name |
| NURBS surface that something bends, keys or reads, or that Blender's own cannot say | a mesh of its points, drawn by the *NURBS Surface* node group, its last modifier | weight, move or key its vertices as any mesh's: skins, shape keys, clusters, lattices, wires and bends move them as they do a mesh's points. Degree 1 to 7, open or periodic, any knots, weighted points. The knots and weights are vertex attributes (`knot_u`, `knot_v`, `nurbs_weight`); *Points U* says how many points a row has, *Resolution* how finely it is drawn. Give or take rows and set *Points U*: it is drawn on evenly spaced knots, and goes home so. A periodic way of fewer spans than its degree is an open one of every point Maya has, here and at home |
| any other NURBS surface | Blender's own Surface object | each of its patches is a shape of the one node, with its own material; where Maya's parameters do not run from 0, one a span, they ride it as `nurbs_range` |
| Bezier curve | Bezier spline | how each point holds its handles rides the curve shape, by Blender's own numbers (`handle_left_type`, `handle_right_type`); the handles of a curve made in Maya are *Free*, where they stood |
| keys on the `controlPoints` of a Bezier curve that a cluster or a blend shape moves | *Automatic* and *Vector* handles, which go with the points beside them | a key a frame, on those handles alone, of how far each is from where the clusters take it; at home the handle's type says it |
| curve with Arnold's *Render Curve* | a strand of a Hair Curves object | its width is twice the strand's radius |

## Cameras, lights and materials

| Maya | Blender | Notes |
|:--|:--|:--|
| camera | camera | lens, film and how it fits the frame, shift, clipping, focus, f-stop, orthographic width; one of these a rig drives is a driver, but for the shift |
| a camera's *Focus Distance*, worked out from where a node stands before it | *Focus Object*, a bone too | by a `multMatrix` of the two, live in both; the distance along the view |
| Render Settings: *Image Size* | Output: *Resolution* and *Pixel Aspect* | the size each app starts with is the other's |
| *Color Management*, where a scene has it other than a new one | a property of the scene, `colorManagement` | an RGB is shown as that view shows it, and returns as it was, view and all; Blender's own view stays Blender's |
| lights, or cameras, that say the same `sharedData` | objects that share their light or camera | each has a shape of its own in Maya, whose instanced light lights from one place alone |
| point, spot, directional, area light | Point, Spot, Sun, Area | stated in UsdLux terms, with Arnold's controls written on Maya's node; an intensity, an exposure, a diffuse or specular share, a cone, a radius or a sun's angle that a rig drives is a driver; each other setting of Maya's, and what a person gave the light, rides by name with its limits, description, keys and drivers; *Emit Diffuse* or *Emit Specular* off is a share of 0, and returns as the switch. Its node is as any other: its size, its visibility, their keys, limits and drivers are the object's. An area light is an object as large as its node along the Z, and its *Size* is how the X and the Y stand to that, keys included; where a rig, a limit or what hangs under it takes part in that size, all three are the object's |
| Arnold area light, quad or disk | Area | |
| Arnold sky dome | the World | its image, color, level and turn |
| Lambert, Blinn, Phong, Phong E, Standard Surface, OpenPBR, Stingray PBS, USD Preview Surface | Principled BSDF | maps with their gain, inversion, placement, tint and UV set; each of those numbers, and each of the shader's own (its coat, sheen, anisotropy and thin film too), keyed or driven as it was. A Lambert, Blinn, Phong or OpenPBR returns as one while it can say all the material holds, else as a Standard Surface |
| what wears a shader | what wears a material: a mesh, a text, a curve, a metaball, what Geometry Nodes paint | each face its own, by the shader, whatever two materials are called |
| Surface Shader | an Emission, over a Transparent BSDF where it is see-through | drawn unlit in both |
| a Standard Surface, by what it is by its type alone: no highlight, all metal, all glass, see-through | Diffuse, Glossy, Metallic, Glass, Refraction, Transparent and EEVEE Specular BSDF | returns as itself while it can say all the material holds, else as a Principled BSDF. One over a Transparent BSDF has its opacity in the Mix Shader's factor |
| a Standard Surface of its color | Toon, Translucent, Subsurface Scattering, Sheen, Hair and Principled Hair BSDF | Maya shows the color alone, and the log says so; returns as itself |
| a shader's color | *Viewport Display* > *Color* of the material | what a *Solid* view draws it in. It follows the shader each time the file lands, one edited in Blender too, until a person sets it by hand. Then it rides as `materialDiffuseColor` and stays; so does the one a material made in Blender has, its gray too, where its shader is of another color |
| `bsdf<Input>` and `material<Setting>`, attributes of the shader | what only Blender's shaders and materials hold (a subsurface, a Toon's size, backface culling, the color of a solid viewport), where it is not as Blender makes it | read by nothing in Maya, and returned |
| what a shader holds that no Principled BSDF has (a Blinn's roll off, a translucence), an attribute given to it | a custom property of the material, by Maya's name | read by nothing in Blender, and returned |
| `place2dTexture`: *Repeat UV*, *Offset*, *Rotate UV* | a Mapping: Scale, Location, Rotation | one node for the maps that share it; in Maya, one more for each other way they are seen past their edges, whose *Repeat UV*, *Offset* and *Rotate UV* are wired from the first. Where the rotation moves, or an offset does under a slanted one, a Vector Rotate after the Mapping turns the image about its middle, and each of Maya's numbers is one of Blender's. An image set to *Clip* lies by the frame (*Coverage*, *Translate Frame*, *Rotate Frame*), worked out by an expression (`<placement>_frame_EXP`) where it turns or grows as it plays, or shares its placement with one that repeats; a frame in a Maya file is the Mapping that places the image so |
| `file`: *Filter Type* Off; its placement's wrap off, over a black *Default Color*, or mirrored | an Image Texture: *Closest*; *Clip*, or *Mirror* | another setting of these is left out, and the log names it. A frame that is sheared or whose *Coverage* is keyed, and the gaps a *Coverage* under 1 leaves where it repeats, are left out, and the log names them |
| `bump2d`: *Bump Depth* | a Bump's *Strength* | from 0 to 1. A Normal Map's *Strength* rides by name |
| `file` with *Use Image Sequence*: *Image Number* and *Frame Offset* | an Image Texture of an *Image Sequence*: *Offset*, *Start Frame*, *Frames*, *Cyclic* | `frame` on the Image Number is Blender's own playing; one held at its ends, or started over, is `clamp` or `floor` there. Keyed or driven, it is *Offset* that is |
| the scene's shots, their sounds and the emissive groups | the scene's own records, with the sounds in the sequencer | on the nodes Maya keeps them on (`data_internal`), a group's tags on its material; and for each sound the `audio` node Maya plays it by. A sound placed in Maya itself is read from its own `audio` node, unless it is muted; one cut at its head is a strip with an offset here, and has its *Source Start* again at home |
| an expression `<placement>_offset_EXP` over a placement's offset | a turn about another point than the middle, or a Location that moves under a slanted Rotation of the same Mapping | Maya turns an image about its middle alone; the turn stays the placement's own number, and what moves the offset is the expression's input |
| *Color Gain* and *Color Offset* of a file, *Alpha Gain* and *Alpha Offset* | a Vector Math, or a Math, set to *Multiply Add*, right after the image | |
| *Invert* of a file | an Invert Color after the image and its gain | returns as a `reverse` after the file, the same picture |

## Rigs and animation

| Maya | Blender | Notes |
|:--|:--|:--|
| key curve | F-curve | tangents of every kind, weights, steps and cycles, by Maya's own rules; keys outside the scene's own frame range too, and a rig is checked against its source on those frames as well |
| a breakdown key | a key of type *Breakdown* | |
| a breakdown key with a special tick | a key of type *Generated* | a helper key: one a conversion had to add. Keyed over, it is a person's, in both |
| a `mute` node on a channel | a muted F-curve, or a muted driver | the keys stay under it, and it holds the number it held; the node's own *Hold Time* is none of Blender's |
| Time Slider bookmark | timeline marker | its frame, name and color, which rides on the scene; a bookmark's length too. A marker's camera is the scene's camera, and switches none in Maya |
| driven key | driver whose curve holds the keys | on each channel it sets; one that sets several returns as one for each. An infinity that repeats is a Cycles modifier on that curve. A line before a stepped first key lands with one more key a hair after it, marked generated, and is left out on the way home |
| *Pre* / *Post Infinity*, one *Linear* and one *Constant* | *Linear Extrapolation*, the end that holds with an outer handle of no length | it holds wherever its key is moved |
| *Stepped Next* tangent | *Constant*, and a key 0.02 of a frame after it, marked generated | left out on the way home; where the next key holds the same value it is a plain step |
| an on/off or a choice keyed on a slope | the same keys, and a *Constant* one, marked generated, wherever the slope comes to the next | Maya switches at the half, Blender plays such a one from key to key; left out on the way home while the keys beside it stand as they did. One a person keyed so in Blender goes to Maya in steps, as it plays |
| several driven keys on one channel (a `blendWeighted`), its weights | one driver that adds what each curve gives, each curve on a property of a hidden Empty | both ways, driven by lengths and angles; it returns as the `blendWeighted` |
| a key curve another curve gives its time (a warp of one channel) | a driver on `frame` through both curves | returns as driven keys |
| a `remapValue` with a bent ramp | a driver whose curve holds the ramp | straight and spline stops; a smooth or a stepped one is baked |
| clusters on a curve | a Hook modifier for each, on the points it takes, its *Strength* the *Envelope*; one for each weight where they differ | in part, where the handle does not turn; its handle the hook's object or bone, its name kept; *Relative*, where curve and handle hang under one parent that moves, as any other |
| a skin cluster on a curve; clusters on one whose knots are not even, or whose length a rig reads | the curve in joined Bezier pieces, each point hooked to a hidden Empty that stands at a fixed mix of the curve's own points, which a hidden armature moves, a bone for each joint or cluster | degree 1 to 5, open, closed or periodic, points that pull unevenly; at home the same NURBS curve, its knots in the proportions they had |
| clusters on a curve that was grouped or moved since they were bound, or that plays | the same hooks, and one more, last, to a hidden Empty (`<curve>.gone`) that goes as the curve does | Maya moves such a point by its handle and by where the curve has gone, so twice where both hang under one group; each point taken whole, by one cluster. A hook a person puts after that one counts from where the curve is, as any |
| the scene's Time Warp | keys, one a frame | the log says so |
| a still *Offset Parent Matrix* | the object's parent inverse, whole, or the bone's rest where the matrix only moves and turns | the node's own channels stay as typed. A node at the top of the file, whose channels play in such a matrix or which it skews, hangs from the one empty over the file's top nodes |
| math, or an expression | a driver whose curve is bent by a Generator, a *Built-In Function* or *Limits* | the modifier's math is part of the driver's expression, and returns there |
| point, orient, scale, parent, aim constraint | Copy Location, Copy Rotation, Copy Scale, Child Of, Track To | offsets, an aim's as a Transformation constraint after it; an offset keyed or driven is the channels of a hidden Empty (`<node>.offset`) that stands off what is followed, an aim's the turns of that constraint; weights keyed or driven: two that share it are the second's keyed influence; any others keep Maya's names, as keyed properties the influences read. Several constraints of Blender's that are one in Maya keep their names: the first's is the node's, each other's the label of its weight |
| a turn shared by several targets, by *Average*, *Shortest* or *Longest* | two near turns: Copy Rotations; else one *Mix Space* node group for each target, in a row, on a hidden object | each weight keyed on the node, by Maya's name |
| several targets one of which weighs less than none, by its keys or by what drives it | the same *Mix Space* node groups, for the place too | Maya goes straight on past a target; an influence stops at it |
| a constraint that turns a node, where its target or its parent is sized unevenly, or mirrored and set aside by a joint; a parent constraint held off a joint that sets a size aside | a *Seen Space* node group for each target, before the *Mix Space* on the same hidden object | both ways, its weights keyed too |
| an aim constraint whose node hangs in what is sized unevenly, set aside by the joint or not; or one that plays through a pose where its up says nothing of how the node stands (along that up; with none, straight back), where Blender's own constraint turns it otherwise there; or one whose axis, up axis or up vector is keyed or driven | an *Aim Space* node group on a hidden object, whose turn the node copies | both ways: every kind of up, its offset, the node's rotate axis, several targets; each number that plays is an input of the group, its keys on a property named as Maya's |
| normal constraint on meshes and NURBS surfaces, tangent constraint on curves | on the hidden object of an *Aim Space*, one node group before it for each shape: *Surface Normal* or *Curve Tangent* | both ways: every kind of up, the weights keyed, mixed with keys or under a layer; on a face of more than four corners too, where it is flat and faces evenly. What is baked is in the known issues |
| a point, orient or scale constraint that skips an axis | the copy of its kind with that axis off, in the space the node's channels move along: its parent's, or that of a hidden Empty (`<node>.axes`) where any of them runs another way | the axis it skips stays the node's own, with its keys |
| an aim constraint, or one of those two, that skips an axis of the turn | a Transformation constraint for each angle it gives, read off the hidden object | the axis it skips stays the node's own, with its keys |
| two nodes that aim at each other, a piston | an aim each; one of them stays free, and an empty beneath it, `<name>.turn`, aims for it and holds its children (a joint, or a node a point constraint places, turns itself and is read off a hidden empty at its origin) | whatever they carry |
| a parent and a scale constraint to the same targets, the second's weights wired from the first's | Copy Transforms | one constraint, with the node's own place and turn keyed beneath it or not; where a size leaves the two apart, Blender's own math instead (below) |
| an orient and a scale constraint to the same targets, with one weight | Copy Transforms on a connected bone | Blender leaves such a bone at its parent's end, whatever a constraint gives it |
| a `wtAddMatrix` of what each target does since the rest, into *Offset Parent Matrix* | Armature constraint | the weights keyed or driven; the node's own channels and keys live beneath, in both |
| an aim that holds its up only while a switch is on (a `condition` on its *World Up Type*) | two IKs on one chain, the one with a pole muted while the other works | the attribute `poleHolds` on the chain's first joint, driven or keyed as the two mutes were |
| an expression, over the bone's own channels | a bone that takes part of what its parent does: *Inherit Scale* other than *Full*, no inherited turn, no *Local Location* | it returns as those settings; *None* is the joint's own `segmentScaleCompensate` |
| *Offset Parent Matrix*, still, of what was made in Blender | the parent's inverse of an object, where it skews the object, or is turned while the object's own channels play, are held by a limit or are read by a driver | its keys and drivers stay as set |
| geometry constraint on one mesh | Shrinkwrap, *Nearest Surface Point*, *On Surface* | over the node's own channels and keys, held to their limits first; its *Node State* is the influence, 1 or 0, keyed in steps |
| geometry constraint on one NURBS surface | a node group, *NURBS Surface by Axis* | alone, or beside a point or parent constraint: the nearest place of the surface itself, not of the faces that draw it |
| a geometry constraint beside a point or parent constraint, over a ground that stands still | a node group, *Surface by Axis* | Maya lays the node along each axis in turn, in the order its channels are wired; over a ground that moves, or where one wire gives the place, it is the Shrinkwrap |
| geometry constraint on one curve | the same group, *Surface by Axis*, on the curve itself | open or closed, straight or smooth, whatever it hangs in; over the node's own channels, keys and limits. What aims beside it looks from there |
| an expression that works out the constraint's own math, over the node's own channels | any other constraint, or a stack of them: Transformation, Stretch To, Maintain Volume, Pivot (but one last on an object that names no target: a rotate pivot), Floor, *Limit Distance*, a Limit in another space, the mixes of Copy Rotation and Copy Transforms, Damped and Locked Track and Child Of over a node's own motion, two or more keyed influences in a row, several copies each in part, a Copy Scale in part or over keys, a Track To with a Locked Track in part | each strength, and each setting that plays or is read, is an attribute there, keyed or driven as it was; it returns as Blender's own constraints, with their settings |
| a `network` node linked to the node they are on | constraints that move nothing: muted, or with nothing to read yet | each strength, and each setting that plays or is read, is an attribute there; they return in their places among the others |
| an aim whose up is its target's own Z | Track To, *Target Z* | |
| the up of an aim, a path or a spline IK whose object is gone from the scene | for an aim or a path at that object, a hidden Empty where it last stood; else the direction it gave | Maya keeps the object's last place and plays on by it; the Empty returns as that place |
| pair blend (a constraint over a node's own keys) | the constraint's influence, over the object's own keys | both keep their keys; several targets, or weights that may all reach nothing, are held whole by a hidden Empty, which the object copies by that influence. Where the node's own angles pass what their turn tells (90 degrees about the middle axis, more than 270 in all), an object's are read off a hidden Empty that plays its keys, `<name>.own`, and a joint copies a hidden Empty they are worked out on, `<name>.sum` |
| one weight for some axes and another for the rest (two pair blends, a key or a layer on one channel) | a constraint for each weight, or one Transformation constraint whose drivers hold them all | each axis goes by its own, and the others stay live; a weight below 0 or past 1 goes straight on, as in Maya. Each weight past the first is an attribute of the node (`<constraint>.taken2`), keyed or driven, and is a pair blend's own `weight` in Maya. Keys beneath a channel the constraint sets whole stay on it, and play nothing in either app |
| a pair blend, or keys on some axes, over a motion path, a follicle or a point on a mesh | a hidden Empty rides, and the node takes its share of the Empty's place and turn | as over a constraint; an axis it leaves the node keeps its keys |
| animation layer | an NLA track with one strip, on each object it moves: one action for the whole layer, by its name | additive layers *Combine*, an override is *Replace*; the weight is the strip's influence, keyed too; muted, locked and nested as they were. A Blender track that plays one action where it was keyed is a layer in Maya |
| scale constraint with several targets, an offset or weights that let go, or on a joint that sets its parent's size aside | a hidden Empty with a Copy Scale a target, its *Power* the weight, and the offset as its own size; the node copies that by *Power* 1 / all weights | weights and offset come home as they were |
| scale constraint whose node or target hangs in what is sized unevenly, or whose target sets a size aside | a *Mix Size* node group for each target, in a row, on the same hidden object | weights and offsets come home as they were; an uneven parent gives the size Maya works out, which is no length read in the world |
| animation layer over a constraint; a constraint mixed with the node's own keys | the constraint held by a hidden Empty; its place is copied by *Offset*, its angles added by a Transformation constraint, its size multiplied by a Copy Scale's *Offset* | the layer's keys stay the object's own, and move it from where the constraint puts it; an override fades the constraint out as it fades in. Own angles past what their turn tells are read as for a pair blend |
| animation layer over a motion path, a follicle or a point on a mesh | a hidden Empty rides; its place is copied by *Offset*, its angles added by a Transformation constraint | the layer's keys stay the object's own, as over a constraint |
| animation layer over a channel that a driven key, an expression, a math node, a matrix or a wire plays | the driver on the same channel of a hidden Empty; its place is copied by *Offset*, its angles added by a Transformation constraint, its size multiplied by a Copy Scale's *Offset* | the layer's keys stay the object's own, and move it from where the driver puts it; an override fades the driver out as it fades in. So for a driver added to a channel's own keys with no layer between |
| an animation source of the Time Editor that nothing plays | an action no object plays: kept by a fake user, stashed, or on a muted track | by its name, its slots, its frame range and its own properties; its strips as they were, each on its track, its curves as they are. In Maya: *Time Editor > Animation Sources*, to lay on a track or to apply |
| a clip on a Time Editor track | an NLA strip of the action its source is | by its name and its track's; its start, scale, cut and repeats; a crossfade is a fade or keys on the strip's influence, two tracks at once an influence of a half. Strips no layer plays (in a row, repeated, stretched, faded) are such clips in Maya, those of all objects in one composition; a lone strip where its action was keyed is a layer |
| a muted track or clip, a track played alone (*solo*) | a muted track | |
| an animation source that shares the scene's curves | the action that plays | written only where the action is not called `<object>Action`, or its track, strip or range says more |
| keys parked in Key Stash | the same clips in Key Stash | each by its name, its notes and its shot, its curves as they are; it plays nothing until it is retrieved, and then what it did |
| motion path, its node at the top of the file | Follow Path, then a Locked Track that turns the up axis | its place keyed or driven (in Blender on the constraint's *Offset*, or on the curve's own time), each axis either way round, up by the scene, a vector, an object, an object's axis or what a matrix network works out (a hidden Empty stands as that does, and it returns as the network's output on *World Up Matrix*); a node that keeps its own turn, or a joint, copies a hidden helper that runs the path |
| motion path into the *Offset Parent Matrix* (through a `composeMatrix`, and a `multMatrix` under a parent) | Follow Path on the node itself, over its own place, turn, size and keys | what a Blender path is; the curve's *Twist Method* and *Tilt* cross as a driven key of *Front Twist* over the path's own *U Value* |
| keys on *Front Twist* of such a path, over its driven key | the Follow Path alone, on a curve that bends as the scene plays | how a curve twists follows from all its points at once; the place on it, and the curve, are live |
| a motion path's *U Value* through a driven key that cycles; a place before it that goes on past 0 and 1 | the Follow Path alone, run past the ends of its curve | Maya's own path stands still at both ends; one keyed past them holds there in Blender by a *Limits* modifier |
| motion path with a bank, twists, *Parametric Length* or the curve's normal for up; one whose node hangs under a group, or whose curve is sized unevenly or is periodic on no more spans than its degree | the *Motion Path* node group, on a hidden object: each of those an input there, named as in Maya | each keyed or driven as it was; read off the curve as it stands, a skinned one too. Under a group it gives its node's own channels there, as in Maya, so the node moves with that group too |
| a `pointOnCurveInfo` that places a node: straight, through a `pointMatrixMult` or a `vectorProduct`, or in a matrix network (a `fourByFourMatrix` of its tangent, its normal and their cross) | the *Curve Point* node group, on a hidden object: *Parameter* and *Turn On Percentage* are inputs there, named as in Maya | the parameter keyed or driven as it was; read off the curve as it stands, a skinned one too, or as it lies in its own space (*Local*); the same node at home |
| a `nearestPointOnCurve` that places a node, or whose *Parameter* sets a point of a curve or a motion path | the *Nearest Curve Point* node group, on a hidden object: the node it is nearest to is its input *Place* | follows that node and the curve, moved by hand too; the same node at home |
| a number of such a place, how long a curve is (`curveInfo`), how long it is up to a place (`arcLengthDimension`) | a driver's *Transform Channel* of a hidden Empty the node group stands at that number, along X | a whole length comes home as a `curveInfo` |
| a rivet: a follicle, or a point on poly constraint, on a mesh or, by weight, on several, whatever deforms them | the *Rivet* node group, on a hidden object, one a mesh, each going on from the one before: the place in the map an input there, *U Value* and *V Value*, as is its *Weight* | the node rides the mesh as it bends, on faces of any number of corners, bent or not; each value keyed or driven as it was; its UV set, *Flip Direction*, the constraint's offsets and where it rests (*Rest Translate*, *Rest Rotate*) are inputs too, worked out in what the node hangs in, uneven or mirrored too, as Maya does. Past its map a constraint rests and a follicle is held at the edge, as in Maya. One of several hidden in the view and in a render goes home as a target of weight 0; hidden all, they stay behind, and the log names them. A follicle under a group gives its node's own channels there, as in Maya, so it moves with that group twice |
| a follicle on a NURBS surface | the *Surface Rivet* node group, on a hidden object: *U Value* and *V Value* are how far along each way it is, 0 to 1 | exact on the surface, whatever bends it; each value keyed or driven as it was |
| a `uvPin` on a NURBS surface | the *NURBS Surface Pin* node group, in that network's node tree | in the surface's own space or the world's, its coordinate still, keyed or driven |
| a `uvPin` or a `proximityPin` on a mesh, alone or in a matrix network | the *UV Pin* or *Proximity Pin* node group, in that network's node tree | the place, the map and the mode are inputs there, a place driven as it was; what a proximity pin takes along moves where its input is moved |
| IK handle, spline IK | Inverse Kinematics, Spline IK | with its pole, or the direction its pole vector gives; its twist; either keyed or driven too; a spline IK's up control may be what a matrix network works out; and a preferred angle as the bones' own turns. A constraint or keys on a spline IK's handle stay, in both apps, beneath the solve, which stands it. Of a chain with a group between two of its joints a hidden twin chain of the joints alone is solved, whose turns the bones copy |
| a single-chain IK handle, whose own turn holds its chain's plane | over one joint (a foot's ball or toe), a Copy Rotation of that turn and a Damped Track, with no solver; over more, an IK whose pole the turn carries | both ways, exact: it returns as the same handle |
| an IK handle over the joints above the last, held off its goal by a parent constraint, and an orient constraint on the last to that goal | Inverse Kinematics with *Rotation* | the end is exact; with no pole each app's own solver bends the knee |
| an IK handle's own pole vector, with no constraint | the location of a pole object, under a hidden one that stands where the chain starts and turns as the handle's space does | each of its three numbers as Maya holds it, along the axis it is turned onto: standing, keyed (same frames, same tangents) or driven. One that moves can be picked and keyed there, and returns to the handle's `poleVector` |
| IK of three joints or more, or of two, with a pole | the same constraint, and on each bone past the first one Transformation, *Fold*, that stands it where Maya's solver folds it, by how far the goal is; Blender's solver ends it on the goal. The numbers are on hidden Empties (`<bone>.fold`, `<joint>.reach`), none on a bone, and the chain looks at one more, beside the line to the goal, that follows your pole | any control may be turned, sized or mirrored by hand, and the limb stands as in Maya. So may each bone of a limb of two that bends in one plane be sized, or all the bones of any limb alike (for one of the others see the known issues). Blender's own solver bends some of these another way: delete the Folds and it does. A joint that turns about more than one axis is held within its limits by a Limit Rotation on its bone |
| an aim constraint whose *Offset*, and the turn of each joint after the one it aims, are driven keys over how far its target is | an IK of three bones or more, or of one with a pole, made in Blender: with IK limits, stretch or stiffness too | the goal and the pole lead it in both apps, and no joint is keyed. In Maya its strength is *Blend Aim* on the first joint, and a pole angle that moves is `poleAngle` on the constraint. It returns as the IK it was, each setting with it |
| an IK's limits on its first joint | the hidden twin chain of an IK/FK switch takes the solve, the bones copy all of it, and a Limit Rotation holds the first after it | Blender's solver turns the first bone past any limit |
| an IK's twist that moves | the chain's pole is a hidden Empty that goes round the line to the goal with it (*Goal*, *Pole*, *Twist*), beside the pole as it was | keyed or driven, both ways |
| a spline IK, *Root on Curve* off, on its curve's own points taken to the first joint (a `transformGeometry`) | Spline IK with *Chain Offset* | Blender takes the whole curve along to the chain; Maya's *Root on Curve*, off, alone strides toward it, and is marked on the bone. It reads a hidden curve shape (`<curve>_laid`) |
| a spline IK that Blender's own cannot match: its chain or its curve alone under an uneven size, a first joint off its curve with *Root on Curve* off, a chain longer than its curve, a *Closest* up axis, joints whose bones do not run along the axis the handle calls forward | the *Spline Handle* node group, on a hidden object: a point a joint, each bone taking its own by a Geometry Attribute constraint | its inputs are the handle's settings, by Maya's names. The curve, its points, the up objects and what holds the chain are edited as ever, and the chain follows. Blender's own Spline IK is tried first, and kept where it plays as Maya's does. It returns as the same handle |
| a spline IK's roll and its Total, Start/End and Ramp twist | a turn on each bone after its solve | a ramp returns with a color at each joint |
| IK or spline IK blend under 1, keyed or driven (an IK/FK switch) | a hidden twin chain the IK solves, each bone copying its twin's turn, the blend its influence | each joint's own keys play under the copy, mixed as Maya mixes them; a switch made this way in Blender returns as one handle and its blend. An IK made in Blender at part strength is a handle with that blend too, and returns as itself, with no twin |
| an IK handle whose second joint has its rest split between *Joint Orient* and *Rotate Axis*; the first too, where it stands turned | an IK made in Blender on a limb whose bones' axes stand off the plane it bends in | Maya's solver bends such a joint out of that plane otherwise. Turned by hand or keyed, the knee bends by one channel there; skins and what hangs on it follow the bone's own axes, and its keys, those that wait too, return as they were, on the channels they were on |
| two handles over joints they share: Maya solves the one that starts lower last, and of two from one joint the one of the higher *Priority* | two IKs, one after the other | in both apps a joint takes the last of the two that is on, and both return as handles, with their *Priority*. Of two on one bone Blender plays the first that works; elsewhere the one that waits is solved on a hidden twin chain, whose copies its bones take while the other is off. What is keyed is in the known issues |
| a wire, a driven key, math or an expression that sets an attribute of a shape | a driver on that property of the object's data, or of the data of a bone's custom shape | read by a rig there as well |
| what the scene's time drives: an expression over `frame` or `time`, a wire or a driven key from the time node | a driver that says `frame` | counted in frames in both |
| a constraint's weight, a motion path's position or twist, an IK's pole angle or how much of a constraint a node takes, that math sets or something else reads | the setting itself; where what reads it moves its own node, a property named for the constraint, on the bone it moves; for an object, on a hidden Empty beside it | the constraint's influences read it |
| a rig's number on an attribute that holds whole numbers, or on and off | a driver that rounds as Maya does | Blender's own cut returns as an expression that cuts |
| the math nodes a rig is made of: on numbers, angles, vectors and quaternions' numbers | one driver for each channel they drive | a kind with a newer twin returns as the older node of the same rule; math longer than a driver holds is worked out in parts, each a driven property (`part1`, `part2`) of one hidden Empty; a network past 20,000 characters lands as one program, a step a node, and one more past each driven key within it, which stays the curve it is; each comes home as one `expression` |
| an attribute of a `network` node that a control, keys or math feeds, and that feeds the rig | nothing of its own: what it moves is driven by that control, or plays those keys, a key for a key | the log names it; at home the wire goes straight. Its minimum and maximum hold nothing back, as in Maya |
| math over a node's three sizes | a driver that reads an *Average Scale* | in any of its spaces |
| expression | a driver for each number it sets, an `if` or a `? :` a choice within it; a node tree where it loops, keeps whole numbers or vectors, or leaves a number as it was | an expression that reads what it was itself when it last ran (`a.tx += 1`) is baked |
| matrix network, or another node's *World Matrix* or *Matrix* wired straight into *Offset Parent Matrix* | Child Of that takes the target's size too, or a node tree | the node's own channels and keys play beneath it |
| `composeMatrix`, `fourByFourMatrix`, `pickMatrix`, `parentMatrix`, a `choice` of matrices, `holdMatrix`, `passMatrix`, in a matrix network or alone | a matrix of the same numbers or parts, or a mix, in that network's node tree | each number, weight and share keyed or driven; a `parentMatrix` and a driven `choice` return as the `blendMatrix` they are |
| `aimMatrix`, `blendMatrix`, in a matrix network or alone | the *Aim Matrix* or *Blend Matrix* node group in that network's node tree | each setting of an aim is an input there, named as in Maya; its envelope keyed or driven too. A blend parts a sheared matrix as Maya does |
| `addMatrix`, `wtAddMatrix`, a `passMatrix` that sizes what it passes | the *Add Matrix* node group, one for each matrix added | each weight a number, keyed or driven |
| a `decomposeMatrix` wired into every channel of one node (*Translate*, *Rotate*, *Scale*, *Shear*) | one constraint in place of the node's channels, by a node tree of the matrix | the node shows a shear, and what it holds follows it; a node with a pivot, an orient or *Segment Scale Compensate* of its own, or a wire that leaves one out, is told a channel at a time |
| where one node stands, read by another: a `decomposeMatrix`, a `distanceBetween`, a Distance Tool's shape, a twist or a quaternion of it, in a third node's space or in the world | a driver's *Transform Channel* or *Distance* | on the node itself where that is the number, else on a hidden Empty that copies the node, in that space; two that read one matrix come home as one |
| the angle between two nodes, worked out from the quaternions of two `decomposeMatrix` | *Rotational Difference* | |
| any other node that sets a channel (one of a plug-in) | keys, or its place where it stands still | the log names it |
| HumanIK character | bones, FK controls, live hips, spine and limbs | each control is drawn, and picked, on the joint it moves, by an outline where Maya gave it no curve; how far an effector reaches crosses as it is set: a number, keys or a control; each joint takes its size from the character's reference, the hips from their control (a *Copy Scale*), so a character sized by hand grows whole |

## The marks

A mark is written only where the other app's reader, going by the tables above, would land the thing otherwise. A file
with nothing unusual in it carries none.

| On a Maya node | Says |
|:--|:--|
| `givenName` | the name an object, its data, a constraint, an IK, a path, a material, a set, a layer or a clip was given, where Maya spells it otherwise or numbers it. Of two sets, or two display layers, that say one name (one duplicated in Maya), the first has it, the other its Maya name |
| `sharedData` | what the light, or the camera, is called that several objects share; and the light, or the armature, of one object, where it is not called as that |
| `boneLength`, `boneTailRadius` | how long the bone is drawn, in the joint's own space as a child's translate is, and how wide at its tail |
| `boneAxes` | the bone's axes from its joint's, as a quaternion, where a constraint that reads them stands on a bone that runs otherwise |
| `boneBend` | which place along a *Bendy Bone* the joint is |
| `useConnect` | off on a joint that stands at its parent's end and whose bone is not joined to it; on where that of a control is |
| `emptyDisplayType`, `emptyDisplaySize` | how the Empty is drawn |
| `hideInViewport`, `disableInViewports`, `disableInRenders` | which of Blender's switches hides it, read while Maya hides it too |
| `stillInViewports`, `stillInRenders` | on a node whose *Visibility* plays one of the last two alone: whether the other, which stands still, hides it |
| `excludeFromViewLayer` | a collection left out of the view layer, on its set |
| `restsWhole` | the joint's rotate axis and joint orient are one rest, split so that Maya's IK bends it as Blender's does |
| `keyedAxes` | on the key curves of such a joint: which axes of its rest as one are keyed, where not all are; the others hold still |
| `rotationMode` | Blender's rotation mode, where a landing would choose another: a quaternion or an axis and angle that Maya's own curves do not say, one at rest, an Euler mode on a bone at rest |
| `holdsTurn` | on a key curve of one key: it holds a joint's turn under an IK taken in part, or a channel of the place of a node laid on a surface that moves, and is no key a person set |
| `constraintStack` | the Blender constraints an expression works out, an IK was made of, or a `network` node keeps, each with its settings; on a node with limits of its own, their order, their names and *Affect Transform*, where Maya's limits do not tell them |
| `constraintFrame` | on the product that moves a node by such constraints: the still *Offset Parent Matrix* it held before, which its own channels count from |
| `sourceShader` | on a Standard Surface: the shader it was, where a file can state that one only with a plug-in (Stingray PBS, Arnold's), or it is one of Blender's |
| `constraintOwner`, `constraintTargets` | on such a `network` node, as links: whose constraints they are, and what they read; the first alone on an IK, where the bone that holds it is not the last it turns |
| `alignedUp` | on an aim constraint: which way its up turns where its aim lies along that up. Read by a Track To alone; an aim Maya plays otherwise there arrives as Maya plays it, without |
| `lastSlotIdentifier` | the slot its actions have, where that is not called as the object |
| `nlaTracks` | the NLA tracks it plays from or keeps beside, where they say more than its layers do: each by its name, whether it waits, and its strips with their settings. Those that went as clips of the Time Editor are not in it |

On an animation source, `useCyclic` is the action's *Cyclic Animation*.

| On a Blender object, bone or World | Says |
|:--|:--|
| `maya_node_type` | which Maya node an Empty or a bone stands for; `shape` on an object that is one more thing its parent's transform draws |
| `maya_name` | its Maya name, where Blender numbered or cut it; on a material, a collection and an action too |
| `maya_composition` | the composition of Maya's Time Editor whose clips its NLA tracks are, where they would be read as layers, or where its name is not `Composition1` |
| `maya_keying` | which of its properties Maya keeps no keys on, each `shown` in the channel box or `hidden` |
| `maya_locked` | which of its properties Maya keeps locked, each by its name; Blender locks none |
| `maya_nice_names` | what an artist has Maya call its properties (*Nice Name*), each by its name |
| `maya_ends` | the *Minimum* and *Maximum* of its properties that are played past them, each by its name |
| `maya_effector`, `maya_pole` | on the bone that holds an IK: what a person named the IK's effector, and its pole vector constraint |
| `maya_shape` | on a light, a locator's Empty or a bone that stands for one: what a person named its shape, where that is not Maya's own name (`keyShape` under `key`) |
| `maya_root_off_curve` | on the bone that holds a Spline IK: Maya's *Root on Curve* is off, where the chain strides toward its curve |
| `maya_parent`, `maya_parent_bone` | what it hangs under in Maya, taking nothing of its place (*Inherits Transform* off), on an object or a bone; on a skinned mesh hung on its armature here, where it hangs there (empty: the root) |
| `<set>.unmapped` | on the corners of a mesh: which of them the UV or color set of that name leaves out |
| `linked_as` | on a bone: the word a link to it is held by, so that a link outlives the bone's name |
| `maya_inherits` | whether a skinned mesh took what it hangs under in Maya, where one made here would not, or the other way about |
| `maya_origin` | where the object's origin stands in its points as Maya has them, beside `rotatePivot` and its three, where those alone would not tell: a mesh several objects share has one origin, the pivot of the first |
| `primary_bone_axis`, `secondary_bone_axis` | which of the joint's axes the bone runs along, in the words of Blender's FBX exporter |
| `joint_axes_turn` | the joint's axes from the bone's, as a quaternion, where the bone runs along none of them |
| `bound_size` | the size the bone's node had when its skin was bound, below zero along each axis it was mirrored: a bone's rest holds neither, so its scale counts from there, and the bones under it are read mirrored |
| `maya_color` | the color a landing gave a control or a material, and the group or display layer that gave it: so one a person sets is told from one nobody touched. A control whose color says all there is has none |
| `maya_layer` | on a bone collection: the display layer, a collection here, that draws its joints |
| `rig_graph` | a helper the rig needed: no object of the scene |
| `rig_root` | the empty at rest a landed rig hangs from, named for its file: no node while it rests. Moved, keyed, driven or constrained, it goes home as a group, its constraints as Maya's. Moving, turning or sizing it does what a group over the file's top nodes does in Maya |
| `rig_home` | on a collection: the one a file with a rig landed in (`file`), or the child of it that holds the helpers (`helpers`) |
| `base_weight` | on a material: how much of its base color shows (a Lambert's diffuse), which the Principled BSDF has no input for |
| `maya_blend_shapes` | on a mesh's shape keys, where they were several blend shapes, one whose targets are in groups, or one switched off for good: the name of each, its targets, its groups (each its name, the one it is in, its targets), and of one switched off its *Node State* and which targets it had hidden by themselves |

Maya's own attributes that ride by name for the same reason: `overrideEnabled`, `overrideVisibility`, `lodVisibility`
and a shape's `visibility` (a node's own too, where it is off under one that is off); a locator's `localPosition` and `localScale`, and what else its shape holds, as `drawn.<attribute>` of its Empty or bone; the three shears; `rotateAxis`; `jointOrient`
on a bone bound turned; `restTranslate` and `restRotate` where a constraint holds the node elsewhere; `segmentScaleCompensate` off on a joint under no joint, and on where its bone takes all of its parent's size; `rotatePivot`,
`rotatePivotTranslate`, `scalePivot` and `scalePivotTranslate` where the two pivots stand apart, were moved, or are not the object's origin (a light's, a camera's, a lattice's, that of a node whose mesh others draw too; on a skinned mesh too, or an object a rig moves, whose parent's inverse cannot hold a moved pivot). On a node laid on a surface, `<constraint>.walks`: no channel of its
own sets its place in Maya (see the known issues). On the scene, `colorManagement`, and `<layer>.<setting>` for what plays of a display layer. The file's own info holds `linearUnit`, `angularUnit`, `imageSize` and
`frameRate`, each where the scene was worked in what Maya has no word for.

## Known issues

What does not cross as it was, and what arrives. The log names each as it happens, but for those marked *unsaid*.

### Working on a landed rig in Blender

- **A joint of the *Draw Style* None cannot be picked in Blender's view**, as in Maya's: press Alt+H in *Pose Mode* to show every hidden bone. One still shown when the scene is sent back is drawn
  as a bone in Maya too. *Unsaid.*
- **A control with a custom shape, hidden in Blender while it holds something that shows,** is shown in Maya. Hide what it holds too, or hide its curves in Maya. *Unsaid.*
- **A rig copied in part**: press Select All, then Alt+D, and the copy stands alone and shares the keys. A character of several copied by itself, or a rig whose
  helpers' collection is hidden (show it first), reads the first one's helpers, and the log names what does in a whole copy; Ctrl+C and Ctrl+V takes a character's along. Shift+D gives the copy its own keys, but where a
  hidden Empty plays an object's own angles (`<name>.own`), those set on the copy later are not read. *Unsaid.*
- **A rig hidden by H on its root**: that hides the empty alone. Hide its collection. *Unsaid.*
- **A rig sized by Alt+S on an object at the top of a file, or by Ctrl+A over all of it**: size it by its root. An object there holds the file's unit in its size, which
  both set to 1, a hundred times too large. *Unsaid.*
- **An object at the top of a file held by a Child Of alone** keeps its size when the rig is sized by its root; moved and turned, it follows. *Unsaid.*
- **A node at the top of the scene whose constraint skips an axis, or that a geometry constraint moves, put under a group in Blender**: make that group in Maya, before
  the conversion. Under one made later it still counts along the world's axes, by up to 1.3 cm on a car. Taken out of a group, a channel its constraint skips counts from where the group stood
  until the file is loaded again. *Unsaid.*
- **A rig sized unevenly in Blender, by its root or a group made there**: an aim under it, and a node several constraints share, come home as keys, each node where
  Blender showed it: Maya's own constraint would turn it otherwise. Landed in Blender once more, such a node stands without its skew.
- **A rig sent back with its root moved, turned or sized** is live, under a group that stands where the root did, but for a node a scale constraint sizes under a parent whose uneven size plays, which comes as keys: Maya sizes by the parent's inverse, whose axes the group turns, and no one offset says it.
- **A bone renamed in Blender whose own place, turn or size a driver reads** (each bone of an IK limb, whose length its *Fold* goes by; an IK's twin of a sized joint; a matrix read off a bone's size): rename it in Maya instead. Blender keeps the
  old name in that driver, which holds the value it had until the bone has its name back. A limb whose lengths or sizes play stands up to 23 cm off; any other is right until a bone of it is sized. The rest of the rig follows. *Unsaid.*
- **Blender's own Bake Action over objects** misplaces those at the top of the scene, whose turn from Maya's up axis is a delta. Over bones it is right. *Unsaid.*
- **A control or a joint sized by hand in Blender**: size a control evenly, and all of it is exact, as is any size the file brings. Sized unevenly by a control that is a bone, over a limb whose joints hold or play a size of their own,
  the joints past the one that sets its parent's size aside take the size axis by axis and stand up to 5 cm off, where Maya skews them; a limb whose joints have no size is exact. A joint the file gives no size of its own passes one on to the joints
  under it, where Maya's stays its own. *Unsaid.*
- **One bone of an IK limb sized by hand in Blender, where the limb has three bones or more, or bends about two axes**: the limb still meets its goal, but folds as at the lengths it landed with, so the joints between stand elsewhere than in Maya: up to
  34 cm in limbs of half a meter, most where the goal is near the limb's root. Size all its bones alike, or the control over it; or size the bone in Maya and send the scene again. *Unsaid.*
- **An elbow or a wrist of an IK limb cannot be moved by hand along the bone before it in Blender**, where it rests at that bone's end: the two are connected there. Size the bone before it. *Unsaid.*
- **A control mirrored by hand in Blender (a size of -1), over or beside a node that takes its turn from another by an orient, a parent or an aim constraint**: that node turns over, by up to half a turn. Under one sized unevenly it leans. IK limbs
  stand right. Mirror or size the control in Maya and send the scene again: what a file mirrors itself lands right. *Unsaid.*
- **An aimed node that a node group turns (under an uneven size, mixed with keys, leaving an axis out, or through a pose where its up
  says nothing) and that no constraint places, moved by hand in Blender and not keyed**: its aim still counts from where it stood.
- **A curve a cluster holds, whose parent is moved by hand in Blender and the cluster's handle is not**: its points stay with the handle, where in
  Maya they go along with the parent. Move the handle too. *Unsaid.*
- **Two meshes that aim at each other with no control between them**: one of them, moved by hand in Blender, moves
  the other only once it is keyed. A locator, a group or a curve in the loop makes all of it live.
- **An object (no joint) that lies on a curve, or on a mesh axis after axis, moved by hand in Blender**: it goes along
  only once the move is keyed, for a node group there reads keys and no hand. A joint goes along at once.
- **Two targets turned by hand in Blender to more than half a turn apart, or the lead of a turn taken in part to exactly half a turn, where the file never has them so**: key
  that pose in Maya, before the conversion. The node goes the short way between the two, Maya's *Average* the long, and can stand half a turn off until the lead moves on. *Unsaid.*
- **A scene saved in Blender with an older *Rivet* or *Motion Path* group, or with a curve whose length a rig reads,** no longer reads as one. The log names each node it leaves keyed.
  Send it from Maya again.

### Colors of controls

- **A Maya control that is a curve looks gray or black in Blender**: open the *Viewport Shading* menu and set *Wireframe Color* to *Object*. A control that is a bone shows its color in
  *Pose Mode*. An import leaves your viewport as it was. *Unsaid.*
- **Blender draws a control darker than the color it is set to**: an unselected bone by 50 of 255, an object's line at about 60%. The color set is Maya's. *Unsaid.*
- **A color that plays by its RGB in Maya, or by keys or a driver in Blender** stands still on the other side, as at the scene's first frame. The log names it, and the
  setting that plays. Maya's RGB plays on as a property and returns; key an index instead, and it plays in both.
- **A display layer whose color a control sets** (a wire, no keys) returns without that wire: with the control's keys, or as at the scene's first frame where it has none. Wire the control to the curves' own *Drawing Override* instead.
- **A curve that several controls share, one of them given another color in Blender** while a display layer or keys color them, keeps one color in Maya. First give that
  control a curve of its own (*Object* > *Relations* > *Make Single User* > *Object & Data*).
- **A curve that several joints or objects share in Maya** keeps Maya's color settings as properties of each in Blender, whatever its color: what one of them says there is said of all. *Unsaid.*
- **A curve made white in Blender** has no color in Maya, where Maya's settings do not ride with it: an object of no color is white. Set it a shade under white. *Unsaid.*
- **A control of several curves in different colors** has the first one's in Blender. Each has its own again at home. *Unsaid.*
- **A locator, a light, a camera, and what Maya draws as a *Template* or a *Reference*** have no color in Blender, but a locator that is a bone. Their overrides ride and return. *Unsaid.*
- **A pure yellow or green set in Blender is up to 4% darker in Maya**, whose ACES view shows none so bright. It returns as it was. Under a view that is neither ACES, *Un-tone-mapped* nor
  *Raw*, an RGB is near. *Unsaid.*

### Nodes and where they stand

- **A mesh whose own numbers or points are keyed or driven, on an object whose hiding is too**: Blender 5.1 reads freed memory once it is hidden so, and may close,
  whatever made the scene. Keys on the points of a mesh, or on an attribute of a mesh shape that Blender has no word for, land so; the shape's *Visibility* does not. Hiding by hand is safe. *Unsaid.*
- **What hides and shows a node by another switch than its *Visibility*, or that of its shape, as the scene plays**: the *Visible* of a *Drawing Override*, *LOD Visibility*, a display
  layer's switch. It stands in Blender as at the scene's first frame, and so does a layer's *Template* or *Reference* that plays. Its keys, and a control wired
  to the node, return.
- **A lock on a node's *Visibility***, and one on a setting that rides by no name, does not return. *Unsaid.*
- **A joint in a still offset parent matrix that sizes, mirrors or shears** is keyed on each frame in Blender where keys play it, and stands there without the skew. What hangs under it is exact, but
  an IK limb under one of an uneven size, which is baked. It comes home as it was.
- **A still offset parent matrix in Maya's own FBX export**: bake the animation as you export, or Maya drops it. Our exporter folds it into the node first. *Unsaid.*
- **A constraint at part strength on a node in a mirrored offset parent matrix**: Maya picks one of two spellings of a
  mirrored turn by its last digit, and the mix depends on which. On such a frame the node may turn another way in Blender.
- **What hangs under a node whose own shear plays** (keyed or driven, or sized by keys while sheared) stands in Blender as
  that shear stood when it arrived: no parent there passes a moving shear on. It returns by its own channels, as it was.
  A node placed whole by a matrix shows its shear and passes it on.
- **A joint with a shear of its own, or one that is baked where it stands sheared**: it stands in Blender without that shear, and what hangs under it
  as if there were none: no channel of a bone holds one. An object keeps it.
- **A pivot that an expression, a driven key or a wire moves, and one off the origin of a node its size mirrors on one axis
  or on all three**: the node is keyed in place at as many frames as it takes. Blender's Pivot turns a mirrored object by none of its own turn.
- **A sheared node whose mesh others draw too, sized or sheared by hand in Blender**: it turns about its own pivot nearly, not exactly. *Unsaid.*
- **A parent constraint under a turned group of an uneven size, in a file up along Z that goes home up along Y**: keys there.
- **Delta rotation and delta scale** land in the object's own channels, where it stands.
- **An instance of a group** (a transform with several parents) is a node of its own at each place, with its own copy of the
  keys, in Blender and at home; the shapes in them stay instances. It plays the same, but an edit of one no longer edits all. A matrix read off its second place or a later one is baked.
- **The Distance Tool's drawing**, the line and its number, stays behind: Blender draws none. What it measures is live, and
  the log says so.
- **Ten nodes and more, each inside the other, each switched twice over**: one driver cannot read so many, so what it
  leaves out hides nothing there. Each switch still returns.
- **Curves of one node switched one by one**: Blender shows them all, at all times. Each switch is kept, and plays again in Maya.
- **An object of Blender's hidden by keys in the view alone, or in renders alone**: Maya has one switch for both, so it is hidden in both there. It comes
  home as it was; shown again in Maya, or its keys deleted there, it is shown in Blender too.
- **A skinned mesh that hangs elsewhere than its armature and moves apart from it**, while the armature or the mesh is sized to nothing: Maya still shows it, Blender shows none of it. Key its *Visibility* to hide it, and it is hidden in both. *Unsaid.*
- **A joint inside an IK chain, bound turned in the uneven size of the joint over it, which it takes**: its skin bends near to Maya's, without that skew.
- **A joint that a size keyed below 0 mirrors, over joints that set that size aside** (`segmentScaleCompensate`): those are mirrored in Blender too, whose
  bones set a size aside and no mirror.
- **What a constraint holds under a parent sized to 0**: a joint or an object it holds off that parent hangs free of it in the other app. An orient or
  a scale constraint to a target there, and a parent constraint where all three sizes are 0, are keys in Blender; a Copy Scale, a Copy Rotation or a Track To
  there may be keys in Maya.
- **What follows, from outside, a joint that an IK turns in a group with a size of 0**: keyed, for Maya solves that IK another way while the group has no size.

### Constraints

- **Under a parent sized unevenly**, a turn that a pair blend mixes by *Quaternion*, and a scale constraint beneath an animation
  layer: baked. Every other constraint there is live, taken in part, under a layer or on some axes.
- **An object whose own angles are mixed or added to past what its turn tells** (90 degrees about the middle axis, or more than 270 in
  all): turned by hand, it goes by that once it is keyed. A bone goes by it at once.
- **A node turned by hand to a quarter turn about its middle axis, where it was never keyed there**: what is mixed with its angles, or added to them, reads
  the other two as one. *Unsaid.*
- **A constraint mixed with a node's own turn, one angle of which another node sets**: baked.
- **A turn taken in part whose lead comes to exactly half a turn**: which way round Maya mixes it goes by the last digit of its own math. The file's
  play is read as Maya reads it; a lead told one way on one frame and the other on another is baked.
- **A turn a pair blend mixes by *Quaternion*, its own *Rotate Order* another than its node's**: baked. Maya
  leaves it so where the node was constrained before it was keyed.
- **Several turned targets by *No Flip* or *Cache***: Maya's answer depends on the frame played before. They play as
  *Shortest*, which is Maya's own from rest, return by their own name, and the log says so.
- **What a parent constraint is off by, once its target is sized**: Maya sizes it, a Child Of that takes no size does not.
  Where the scene itself sizes the target the conversion sees it and holds the offset by a hidden Empty; sized by hand
  after, the two part. *Unsaid.*
- **A Copy Transforms sized otherwise after the conversion**, unevenly over a turn or by several targets of unlike size:
  Maya's scale constraint gives no shear, and mixes sizes by their logarithms. *Unsaid.*
- **A size mixed over a node's own keys by a `blendColors`**: baked. Maya puts no scale constraint over keys, so only a
  network made by hand has one.
- **A point constraint on some axes only, or taken in part along some, on a joint whose bone leans off its joint's axes**: often
  baked. Under an animation layer it is live.
- **An angle read of a node several targets turn while one alone weighs, past half a turn**: baked, and the log says so.
- **A limited turn that a driver, a constraint or a hand takes past a half circle from the middle of its limits**: Blender's own limit holds
  it at its other side. One a driver of Maya's takes there lands as keys; one of Blender's goes to Maya as it stands here.
- **A limit neither Blender's own nor a curve holds as Maya does** (a channel several animation layers play together past a half circle, or to a size of 0 or below it; a limit
  that plays, of a mirrored object's turn, of a mirrored size through 0 or past its other end, or out of force some of the time on a turn past a half circle): the node goes on past it in Blender. The limit, its keys and its
  drivers are properties of the node and go back as they were, its layers too; the log names the channel.
- **A limit widened, muted or taken off in Blender on a channel whose curve holds itself** (*Channel Limits*): Blender plays on within the old ends, and the file has that,
  a key a frame. The log names the channel. Set the modifier's ends to the new ones, and the keys go as they are set; so they do under a limit made narrower.
- **Keys set in Blender past a limit, where Blender's own holds them at its other side** (more than half a turn away): they go to Maya as they are shown, a key a frame, and the log names the channel.
- **Limits whose ends cross** (a least of 40, a most of -40; a least keyed or driven past its most): keep the least below the most. Maya itself plays them two ways, held to the most by its parallel
  evaluation, now to one and now to the other in serial, and they land as the parallel one plays them. The log names each channel. A rig that reads such a node, in a file saved while it is past its limit, is baked, and named.
  Limits of Blender's that cross play in Maya as they do in Blender, live; where Maya's own would hold the node to the other end, an expression does.
- **A channel that stands still, under a limit that plays past it**: Blender holds it on every frame. Maya does so from when something reads it, and leaves it there as
  the limit goes back. *Unsaid.*
- **A bound that goes by a channel its own node's constraint sets, or by a joint's own size, or a turn of it no one matrix tells**: the bound alone is keyed. The constraint stays live.
- **A joint a constraint turns, whose limits hold another spelling of its turn than the one nearest none** (-100, 180, 180 for 80, 0, 0): baked.
- **Keyed or driven rotate limits of a joint an IK turns**: Blender's IK limits take no key. They stand as at the scene's first frame there; their keys are on properties of the bone and
  go back with it.
- **A Maya constraint whose *Node State* is not *Normal***: its node stands where Maya opens it, at zero, and the
  constraint does not return.
- **A setting of a Maya constraint that is keyed or driven, where Blender has no live form of it**: how an aim finds its up (*World Up Type*), how turns are mixed (*Interp Type*), the
  rest pose of one whose weights reach nothing, the offset of a pole vector constraint, one off what is sized unevenly, and an aim's that turns in another order than XYZ where the aim is
  taken in part or its own axes play. The node is baked, and the log names the setting.
- **A Blender constraint with a vertex group for its target; one with a setting other than its influence keyed or driven, on a
  stack with an IK; one whose setting that plays is a choice from a list, or which axes it takes or turns over; or any on a stack with an IK (a mute, or its eye, and an influence, keyed or driven, are one strength, live; two drivers on one constraint
  are not); an Armature one with *Preserve Volume* or *Bone Envelopes*; one read
  along a curved bone; and a Stretch To whose length was never set**: baked.
- **A Child Of whose inverse Blender has not set yet** (its influence has been 0 since it was added): keyed. Play the scene once before you send it.
- **A Blender constraint that is switched off** returns with nothing to read where what it read is a helper this
  conversion made; the action of an *Action* and the clip of a *Follow Track* stay behind. The log names the constraint.
- **A driver that reads whether a constraint is muted, or one number of a Pivot's *Offset***: baked.
- **A driver that reads one size of a mirrored node**: Blender gives it the size's length, above 0; Maya the channel's own number, below 0. It is baked.
- **In an armature mirrored in Blender, a Copy Rotation off one of its bones, in world space**: baked.
  Blender itself turns it another way than any Maya constraint does.

### Aims

- **An aim with no up taken in part whose weights also all reach nothing, and one
  taken in part, or that skips an axis, on a joint with a rotate axis or with keys on its own place that no constraint places**: baked.
- **A constraint added in Blender to one of two parts that aim at each other** (a piston and its rod): both go to Maya as
  keys. Each aims at a place the other holds, and the added constraint moves the part off it.
- **A curve control in a loop of aims**: its drawing does not turn in Blender; what it holds does.
- **`<name>.turn`** is a node of its own in what Blender exports (FBX, glTF, USD), between a control in a loop and its
  children; in a `.ma` it is not.
- **An aim that comes to where its up says nothing of how the node stands** (along that up; with none, straight back) **and goes back within a few
  frames, in a scene of more than 240**: it can turn by Blender's own rule there. So long a scene is looked at on about 240 of its frames, and wherever the aim could have
  come there between two. *Unsaid.*
- **A Track To made in Blender whose target comes to stand on the very object it turns**: keyed in Maya, and the log names it, for the two turn it otherwise there. One that points by -Z with Y up, as a
  camera's, is live. Keep the target a little off the object, and so is any other.
- **A Track To taken in part on an object that is mirrored, or hangs in what is**: Blender mixes the mirrored place with the one it aims, which no constraint of Maya's does. It arrives keyed.

### IK and spline IK

- **An IK with *Rotation* beside a pole, in part, or on one bone, and one that stretches bones with a size of their own**, arrive keyed.
- **An IK taken in part over joints whose rotate axis stands off the bend**, with keys of their own under it: the chain
  is baked.
- **An IK taken in part with no pole**: each app bends the chain its own way, so its end stands elsewhere too, by 3 to
  8 cm on an arm of 1.3 m. The log names how far.
- **Two Blender IKs on chains that share bones, the later of them in part, or its end on a branch of its own, or within the
  other with no pole to one of them; or two on one bone, of other lengths, whose strengths are keyed to overlap**: a joint
  of Maya's takes one handle or the other, never a part of each, and would stand up to 137 cm off as a hand moves them.
  Both chains are keyed. Give the later one its full strength, or have it on or off alone, and both are live.
- **Two Maya handles that share a joint with limits**: where Blender does not play the two as Maya does, both are keyed, and the log names them.
- **A limb whose knee a driver, a limit or a layer turns by a little off the axis it bends about**: live where the limb
  stands within 1 cm of itself, folded to its shortest; the log says how far off it may stand. Farther off, it is keyed, and named.
- **A knee split so for Maya, then turned there on another axis by what is no key**: it lands rolled by its rotate axis. It
  plays as in Maya.
- **A joint under a Maya IK that lets go, with keys on some of its channels alone**: Maya leaves the others as the IK last
  stood them, whatever pose that was. Here they hold what the file was saved with, and the log names the joint. Key all three.
- **A Copy Rotation, in its own axes, on the first bone of a limb whose IK is taken by half**: the limb stands up to 10
  degrees and 11 cm off in Maya; alike with the IK on, or off. *Unsaid.*
- **A Blender IK over a bone past its first that has keys of its own**: keyed on each joint in Maya, where it stands
  right. A limb of two bones is live where those keys turn its second bone as a hinge, to one side of straight; where
  that hinge is none of the bone's own axes, its keys have to be quaternions. So is each with no such keys. One whose
  *Rotation* is on is keyed too, and one whose second bone a driver or a layer turns off its hinge.
- **A limb of Blender's own IK pulled out straight, past it, or folded to its shortest**: keep it a little bent, and the two are alike. Blender's solver stops short of straight, by up to 0.2 degrees and
  0.017 cm at its end, where the goal pulls on by 2 mm at the end of a limb of 2 m and 9 cm at its knee; Maya's does not. It returns as it was. The log says how far off it stands.
- **An IK of three joints or more whose joints bend out of one plane**: about one in fifteen stands some hundredths of a
  centimeter off, and one in a hundred centimeters: Maya's search takes another of two near ways. The log names one that
  is off at the saved frame, the one whose answer a file holds. *Unsaid* at other frames.
- **A limb whose joints a number moves along their bones** (a length slider, a stretch by *Translate*): live where it has two bones that bend in one plane. One of three bones or more whose lengths change by different shares, or of two that bend about
  two axes, is baked, and named; where it would stand off by less than the check lets through it stays live, up to 0.2 cm off between the frames the check looks at. One whose joint a number moves sideways, off the line its bone runs, is baked, and named.
- **A group between two joints of an IK or a spline IK that is turned, or sized unevenly**: the joints are keyed, and the log says so. Any other such group is live.
- **A group between two joints of an IK or a spline IK, moved, turned or sized by hand in Blender**: the limb does not follow it, as it does its joints. Do it in Maya and send the scene again. *Unsaid.*
- **A knee moved off the line of its bone since its skin was bound, in a limb that bends in no one plane**: keyed, and the log says so.
- **A joint or a group inside an IK limb sized to about twice**: Maya's own solver stops 0.4 cm and more short of the handle there, Blender's reaches it. It returns as it was. *Unsaid.*
- **A limited IK whose goal leaves the reach of its limits**: baked. One dragged there in Blender after the conversion is
  pulled past its limits by Blender's solver. *Unsaid.*
- **An IK with a joint past its first that keeps all three axes at a turn it does not rest at**: the chain is baked. One whose first joint keeps all three is not solved in Maya itself; here its other joints bend.
- **A single-chain IK whose joints rest in one line, or a Blender one with no pole**, is each app's own solver: the chain
  ends where it did, and bends another way. The log says by how much and how many degrees the two part. Give it a pole
  and it is the same in both.
- **A switch made in Blender with a twin chain of its own**: the twin returns as plain bones, beside the hidden one the
  converter makes.
- **A pole vector worked out from where its own chain's first joint stands in the world, or from a node this conversion
  has no word for** (a `surfaceInfo`): the chain is baked.
- **A pole vector worked out from its first joint's own `translate`, where that joint's bone leans off its
  axes**: live in Blender, baked on the way back.
- **A spline IK taken in part, or one that fits its chain to its curve, where the chain alone or the curve alone hangs under what is sized
  unevenly**: baked. So is one whose joints take the size of the joint before them (*Segment Scale Compensate* off) and have one of their own.
- **A spline IK whose up control is *Relative*, or whose twist is set by a texture that is no plain ramp along V**: only
  Maya works out its roll. Baked.
- **A spline IK whose Forward and Up are one axis**: Maya turns it a quarter one way or the other, by what its rounding leaves. Here it takes no turn.
- **A spline IK's handle with something wired into its *Offset Parent Matrix*** stands in Blender without that matrix. The chain is right; what follows
  the handle is baked.

### HumanIK

- **HumanIK's full-body solve**: an effector other than the hips' that pulls while it reaches by place, a chest's end that
  reaches by place or part way by turn, a chest that turns while the hips' effector does not hold their turn whole, a
  fingertip effector that reaches, a head by place over several neck joints, a toe part way by place while its knee
  reaches by place, floor contact, and a solver setting such as *Shoulder Correction*, *Kill Pitch* or a collar's
  stiffness set otherwise than HumanIK makes it. Only HumanIK works these out: Blender plays its solve as keys on the
  joints they move (a chest's end: the spine alone), all of them where one pulls, the hips give way or a setting is set.
  A send from Maya holds that solve; a `.ma` saved by hand holds one pose of it, and the log says so. The controls and
  effectors arrive whole, and back in Maya the character solves again.
- **HumanIK stops short of its own answer**: a joint stands up to 0.1 cm from where Maya leaves it, a foot that does not reach up to 0.2. *Unsaid.*
- **A HumanIK effector whose reach is 0 on every frame** does nothing when its reach is raised in Blender: key it above 0 at some frame in Maya, before the conversion. *Unsaid.* A solver setting that is keyed
  crosses as the number it held; the log names it.
- **A HumanIK character sized unevenly by hand in Blender**, by its reference: it does not deform as Maya's does (up to 92 cm at 1.5, 0.8, 1.2).
  *Unsaid* there; it goes to Maya as keys, and the log says so. An even size is exact.

### Motion paths

- **A motion path that turns a joint with a joint orient, goes by the normal of a polyline for up, or goes round a closed curve by a driven key that cycles, laid by another up than Blender's own**: baked.
- **A Follow Path plays along Blender's curve in straight steps** (*Resolution U*), Maya's along the curve itself: at 12 steps a span they
  part by up to a centimeter and 1 degree on a curve 4 m long. Where free handles break the curve, Blender turns what follows it over the step
  on either side of the point, Maya at the point: up to 16 degrees apart there. A higher *Resolution U* narrows both. A curve made in Maya
  arrives drawn in finer steps; one made in Blender comes home as it was. The log names each path that is off by a centimeter or more.
- **A Follow Path down a curve sized unevenly, one whose curve's time and own *Offset* both move, and one that follows the turns of a polyline**, which Blender turns gradually from piece to piece, Maya at once: baked.

### What is laid on a surface or a curve

- **A geometry constraint of several targets; a Shrinkwrap that keeps a
  distance, aligns to the normal, works in part, by another mode, or beside a constraint that is an expression there;
  Clamp To, Action, Follow Track and Camera Solver**: what they move is baked.
- **A geometry or a normal constraint on a NURBS surface that is trimmed or has a sharp line** (a degree of 1, a knot as
  many times over as the degree): Maya lays a node on the trim's edge, and at times misses the nearest place across a
  line. What it moves is baked, and the log says so.
- **A `pointOnSurfaceInfo` or a `closestPointOnSurface`; a `uvPin` on a NURBS surface that is sized or mirrored, where it
  works in the world's space, or whose *Normalized Iso Parms* are off, where the surface's own do not run from 0 to 1**:
  what they move is baked, and the log says so.
- **A node that lies on a curve and is also placed by driven channels or a motion path**: baked, and the log says so.
- **A curve that a `wire` bends beside a cluster or a skin, by painted weights or a keyed envelope, or one of uneven knots**: it arrives still, as it was before the wire, and what its points place follows that.
- **A motion path with *Parametric Length* or a `pointOnCurveInfo` whose place moves, or a `nearestPointOnCurve` whose *Parameter* is read, on a curve whose spans count unevenly**: what it moves is
  baked, and a cluster or a skin on that curve with it: the curve stands still. At a place that stands still it is live, and returns counted over even spans.
- **What a `pointOnCurveInfo` tells besides its place, its normalized tangent and its normalized normal** (the tangent and the normal as long as they are, the curvature, its center): baked.
- **A node laid on a surface or a curve, a translate channel of it neither keyed nor wired**: Maya counts that channel from where
  the node last stood, so where it stands depends on how the scene was played (a car's wheels: 0.23 cm between forward
  and backward; up to 6 cm on steep hills). Blender counts from the channel's own value. The log names the nodes; a key
  on the channel holds it.
- **The first frame after a file is opened in Maya**: move the time once. Until then Maya lays a node by its whole place, even one it lays along each axis. *Unsaid.*
- **A geometry constraint whose weight is keyed to 0**: Maya keeps the node on the surface as that stood before, and
  Blender lets the surface go on moving it. Its *Node State* lets go of it in both.
- **Something laid on a face of four corners that bends**: triangulate the mesh in Maya, and the two are alike. Maya parts each such face anew as it bends, Blender as
  it rests: 0.1 cm apart on faces of 7 cm bent by 34 degrees, and baked where it is over 1 cm. The log names one that stands off, and by how much.
- **A rivet on a face that crosses itself, or comes to as it bends or is modeled; a follicle that stands still past 0 to 1 on its map, or
  whose keys leave the map of a mesh with a pivot; a constraint told not to rest that is let go of; one with an offset that is driven, moving a bone
  that bends the mesh it rides, on a joint with an orient, or on locked normals a skin moves**: baked where the converter can work it out, else it
  stands still.
- **A follicle whose keys leave its map, saved from Blender up another axis than the file it came from**: baked.
- **A *Rivet*, a *Motion Path* or a *Spline Handle* hidden in the view or in a render alone, or some of the time, by keys or by a driver that plays**: what it moves is keyed, as a render shows it.
- **Keys on the *Weight* of a *Rivet* that is hidden in both**: they stay behind.
- **A node laid on a face of more than four corners that is not flat** stands near where Maya has it, not on the same place.
- **A rivet exactly on the line that parts a face of four corners, or a normal constraint right along a hard edge**: move it a hair to one side. It stands in the right place, but either half, or either face, may give
  its turn, in Maya from frame to frame. *Unsaid.*
- **A pin of more than its mode and its place**: a proximity pin's offsets, or an *Envelope* other than 1; *Relative Space*
  Custom, a normal override or a rail curve; a proximity pin on a NURBS surface, one on a face of five corners or more; a
  `uvPin` of a mesh whose coordinate is keyed, or on a skinned mesh with no *Original Geometry*: baked, and the log says so.
- **A `uvPin` exactly where faces meet, one of them a triangle**: its place is right, its turn about the normal may not be. The
  log says so.
- **A normal constraint on a mesh with a face of five corners or more that is not flat and evenly smooth, or on
  a skinned mesh with a locked normal**: baked, and the log says so.
- **A tangent constraint to several curves, one of which counts its spans by another step than one**: baked.

### Drivers, expressions and math nodes

- **A network of math nodes with more than 100 nodes in a row** arrives keyed.
- **What a node tells of itself** (`angleDimension`): baked. A bounding box and a surface's own numbers stand still.
- **A color node that sets a channel** (`rgbToHsv`, `gammaCorrect`, `floatMask`, `floatCorrect`, `floatComposite`), **and a
  `frameCache`**: what it sets is baked.
- **A frame made of the cross products of cross products** (`vectorProduct` on `vectorProduct`, each made one long): baked,
  as the formula of one number grows past what is worth a driver. An `aimMatrix` says the same frame.
- **An `aimMatrix` whose axis, vector or mode is keyed or driven**: baked.
- **A swing beside a twist, and a distance told in a space that moves, read by a Blender
  driver**: baked.
- **A driver's curve with a Noise, an Envelope, a Stepped or a Smooth modifier, with one that acts in part, for a range or
  a number of times, or with math over its own keys**: what it moves is baked.
- **A driver that calls `noise` or reads `self`; an expression that calls `noise` or `rand`**: what it moves is baked.
- **A channel that goes past its own limits, read by a driver as a property** (a slider keyed past its stop, *Affect
  Transform* off): Maya's limits hold what a reader is given too, so what the driver moves stops there, in Maya and at
  home.
- **A driver that reads a scene's own property**: keyed. Maya has no scene to hold it, and scene properties stay behind.
- **A driver of a delta channel, or one that reads it**: keyed. Maya has no second set of channels: a still delta goes as
  a pivot or is counted into the channels.
- **A driven number that Blender now and then shows a frame late**: set the frame once more, or start Blender with `-t 1`, and it is right. Its threads race for a number a driver sets on an object whose
  other channels keys or another driver play (the switch of a node that several things hide is one), and for a keyed one beside a driven one of its three place, turn or size numbers: about one reading in
  thousands, in hundreds on a busy machine. The log names each object of the second kind; the first is *unsaid*. A mesh that a shape key and a cluster's handle bend, both driven, can be drawn wrong as well,
  on one frame in about 2,000.
- **A setting a person gave a node of math, or a `network` node**: Blender has no such node to turn it on. What it moves stands at its number, and is live beside what else moves it. One that is keyed or driven is passed by: what it moves goes by the keys or the control behind it. Where it rounds the number on the way (an on/off, a whole number) to what does not, or takes a vector of angles part by part, what it moves is baked.
- **Math that reads a node of a plug-in**: baked.
- **A keyed array attribute a person gave a node** (`addAttr -multi`) stays behind: what reads it is keyed, and the log names that.
- **A property that has the name of a setting of the node it goes on, which holds another kind of value there** (`color` on a mesh): it stays behind.
- **A whole number a person gave a node, keyed on a slope that is at a half on a frame** (0 to 4 over 8 frames): on that one frame it may be one more or one less in the other app, for each reckons
  the half its own way. It returns right. An on/off or a choice is the same in both. *Unsaid.*
- **A condition longer than a Blender driver holds** (256 characters) **whose branch divides by, or takes the root of,
  what may be zero there**: baked. Worked out ahead of its condition, that part would fail.
- **An expression that calls a command or a script**: its outputs keep the values the file saved.

### Keys, layers and clips

- **Muting an animation layer over a driven channel in Blender** takes out the layer's own part alone: the driver keeps
  the share it had, where Maya would give it back whole. What it plays here goes home, and lands live again. *Unsaid.*
- **A part of an override over a size a constraint gives, a layer that adds to such a size, a layer that turns by quaternions over a constraint, and a layer over
  a mix whose share is keyed while the layer's is too, or that turns by quaternions**: baked, and the layer is keys there.
- **A layer whose own keys take its weight below 0 or past 1**: one curve with what it plays over. A constraint or a driver beneath it stays live.
- **An animation layer over a given attribute that something drives, a part of an override over a driven size, and a driven size that goes below
  zero under a layer**: baked.
- **What layers play on an on/off, a choice or a whole number, a turn layered by quaternions, and a share of an override
  over a size**: one curve, a key a frame; each clip of such a turn waits beside it, on a muted track.
- **Animation layers on a light, a camera, a material or a visibility**: one curve, a key a frame. A layer whose every
  channel is such, or that holds none, is left out.
- **NLA tracks that play as neither Maya's layers nor its Time Editor's clips do**: a track that adds over clips in a
  row, a strip played backward or by animated time, a track played alone, a muted strip on a track that plays, one
  that plays nothing past its ends. One curve each, a key a frame, and each clip as one that waits. The log names the
  objects.
- **The action of a camera, a light or a material**: one that plays returns as `<name>Action`, one that waits stays
  behind.
- **Of an action that waits, a modifier on a curve, and a second slot that one object has** stay behind, as does a strip with no action.
- **The actions of shape keys that go applied** (a mesh under a *Remesh*, absolute keys) stay behind.
- **A joint bound turned, or with a rotate axis, keyed and read by no rig**: its turn is a quaternion here, keyed where Maya's
  angles were. It returns on the same frames, on all three angles, with a helper key where the shape between two needs one.
- **A quaternion whose one component is driven**: baked, and the log says so. Its rotation mode returns.
- **A turn keyed by quaternion that goes on past its keys in a line, or repeats with an offset**: it is keyed by angles.
- **A key's *Auto (Custom)* tangent, where a studio has a script of its own for it**: give those keys fixed tangents in Maya first. The file does not hold the script, so they play as *Auto Ease*, what Maya ships. The log names the curves.
- **A *Cycle* infinity whose last key is not at its first key's value**: at the one frame each repeat begins, Maya shows the first key's value and Blender the last's. Every other frame is alike. *Unsaid.*

### Shapes, skins and deformers

- **A *Bendy Bone* under a parent sized unevenly** bends near as in Blender, not alike: up to 11 cm in a scene made to show it. The other app's nodes give no skew of a neighbor.
- **A skin whose `bindPreMatrix` is driven while its *Geom Matrix* is not**, and one whose *Relative Space* a network of
  matrices works out, stand as at the scene's first frame; a *Relative Space* that is a joint is held where that
  joint stands, and the log says so.
- **A skin of *Weight Blended* on a mesh**: Blender bends it by the weighted sum alone, up to 0.7 cm off on a tube of a 1 cm radius twisted by 150 degrees. How much of dual
  quaternions each point takes is the vertex group `<skin>.blendWeights`, and returns. What rides the mesh is keyed, at the right place. The log names
  the mesh. On a curve it is exact, and live.
- **An *Envelope* on a mesh of two skins**: Blender shows the deformer in full, and a keyed envelope is
  lost at home. What rides the mesh is keyed, at the right place. The log names the mesh.
- **Two skins on one mesh**: the last one lands.
- **Dual quaternions of joints that are sized** (*Preserve Volume* of sized bones): each app sizes the mesh in its own way, a few millimeters
  apart on an arm. Live, and the log names it, both ways.
- **A deformer's number set by more nodes than one record holds, or in a way no record says**, is keyed frame by frame, and comes home as those keys. The log names the mesh.
- **A deformer's number set by a node only Maya works out** (a noise) stands still. The log names the mesh and the node.
- **One that plays, over a weight a curve drives, or over in-betweens**: that weight is baked, or its in-betweens are scaled a little off (Maya scales what each step gives, never which step shows).
- **A weight two curves add up to, or an animation layer over a driven one**: baked.
- **A pose interpolator, a weight driver or another plug-in's node on a weight**: only Maya works it out. Baked.
- **A weight past 10** stops there in Blender. The log says so.
- **A driver on a shape key's *Mute*, on its slider's ends or on *Evaluation Time***: keyed.
- **Several targets that are live meshes, after something that bends the mesh**: near.
- **A point no face has, on a mesh a deformer other than a skin or shape keys moves**, stays in the mesh, and Maya warns of data loss as it opens; nothing is lost. Loose edges
  of a mesh a deformer moves, and the points of a mesh with no face at all, are left out.
- **A hole in a face** is filled, and the log says so.
- **A NURBS surface only Maya makes** (a loft, a revolve, a sphere whose history is live; not a plane): an empty object
  lands. Delete its history in Maya and save the file.
- **A NURBS surface with a trim** arrives whole.
- **Keys on the points of a NURBS surface that a cluster or a blend shape moves too**: one of the two is left out, and the
  log says which.
- **A NURBS surface with modifiers of its own after the *NURBS Surface* node group** goes to Maya as a mesh, and what rides
  it is keyed; the log names both. Before the group, a modifier Maya has no equal of does the same.
- **A cage whose vertices are no full rows of points** (one deleted, or *Points U* not set after a row was added) goes to
  Maya as the mesh it draws, and what rides it is keyed; the log names both. The knots a changed cage came with are left
  behind once it has other points than they are for, and the log names that too.
- **A Surface object that is shaded flat** is smooth in Maya.
- **Points of a curve moved by hand over a cluster or a skin that bends it**: the curve arrives without those moves, and
  the log names each point. Over a wire, a lattice or a bend it arrives with the moves and without that. Over
  blend shapes alone both are live.
- **Subdivision surfaces, particles, fluids, nHair, XGen, Arnold stand-ins and volumes;
  Blender's point clouds, volumes, Grease Pencil, light probes, speakers and reference images**: an empty object lands
  in their place.
- **A mesh being built by a *Build* modifier** arrives whole.
- **A helix, a platonic solid, a soccer ball, a disc, a gear or a super shape whose history is live, in a closed `.ma`**: an
  empty object lands. Sent from an open Maya, it arrives as it stands.
- **A mesh, or a curve, a number of its history plays by more than a straight line** (a count of faces, an angle, a number that scales what another does, a keyed
  *Node Behavior*, a size keyed to 0 or below, a played hard edge, UV or `transformGeometry`): that number stands still in Blender, the others go on, and what rides the
  mesh stays live. The log names the number, the mesh and what rides it.
- **A number of the history, or a point of a curve, that a hand moves** (a locator that drives a plane's height): it follows the hand up to an end each way, where a shape key's
  value ends or Maya's step does another thing; a point goes 100 m each way. The log names the number and both ends.
- **Keys on the points of a curve that is a strand of hair, or that a cluster or a skin moves too**: those points stand still.
- **UVs or hard edges that hang on how Maya rounds** (a round projection of a turned mesh with an edge right through its axis, *Normalize* of a shell centered on the border
  of two tiles): those from before that step.
- **A modeling history in a closed `.ma` that makes or removes points or faces** (an extrude, a bevel): the mesh arrives as it was before those steps.
  Sent from an open Maya, it arrives as it stands.
- **UVs laid out by Maya** by a step of its own (`polyAutoProj`, `polyLayoutUV`, *Move and Sew*), in a closed `.ma`: those from before that step. What
  *Unfold* and *Layout* of the UV editor leave arrives.
- **A Subdivision with *Limit Surface* on** shows in Maya as with it off: a cube stands up to a tenth of its size farther
  out at one level, a fortieth at two. It is on again at home.
- **A modifier after an Armature**: the skin bends the mesh as that shaped it at rest. A Mirror is exact in a symmetric pose; a Solidify or a
  Bevel plays near; an Array's copies swing about the first's bones. One that moves no point (Triangulate, Weighted Normal) is exact, and a Corrective Smooth
  is a live `deltaMush`, about a centimeter off on a meter's bend of 60 degrees.
- **What stands on a mesh shown smooth** stands on its cage in Maya. On one nothing bends, the file holds the smooth mesh
  instead, and the cage is lost.
- **A UV seam that is cut but not moved apart**, on a mesh shown smooth: move the two sides apart in Maya, for Blender's Subdivision welds it. The log names the mesh.
- **A UV set or a color set that holds nothing** does not arrive. A corner a set leaves out stands at 0, 0 in Blender, and is left out again at home while it does; one put
  at 0, 0 by hand is mapped.
- **Blender's modifiers but a Subdivision, Geometry Nodes, instancers, text, metaballs, a Surface object that something bends, and
  curves with a bevel or a fill**: a mesh of the result. One that moves as the scene plays is sampled, and so are shape keys under a modifier their sum does not
  pass through (Solidify, Displace, Bevel).
- **A rigged mesh in a collection that is only placed** (its armature in no scene, or moving): its shape is sampled in
  each place. Link the collection to the scene to keep its rig.
- **Keys on a lattice's points over a deformer that moves them (set after it), or under a blend shape**: the mesh arrives without that bend, which is lost at home too. Keys set before a cluster or a skin are live.
- **A Lattice whose points a driver, a hook with a falloff, or a modifier other than a Hook moves; one with keys on its points whose *Interpolation* is no *Linear*, or that bends what stands past it**: what it bends goes to Maya as a sampled shape.
- **A blend shape whose target is a lattice that something moves**: it goes to where that stood, in Blender and at home. The log says it is near.
- **Deformers with no equal, and weighted or stacked ones** (a wrap, a Simple Deform
  on a mesh with other modifiers; a cluster whose handle hangs on a joint, has a shear, a *Rotate Axis* or a scale
  below 0, or takes a share of a point and turns by half a turn or the longer way round): the shape is sampled, and the log names a cluster and why.
- **A `wire` with a *Dropoff Locator*, a *Tension* below 0, a setting other than its envelope that plays, a wire curve under a joint or instanced, or *Freeze Geometry* over a base that plays**: the mesh arrives without it.
- **A `wire` of the 1st degree whose knots are not whole numbers, one apart** (cut from another curve, say): a few points by its corners and its short pieces can stand off. Rebuild the curve first. *Unsaid.*
- **A point as near to two places of a `wire` of the 1st degree** (on the middle line of a ring): it can go with the other of the two, for Maya takes one by the last digits. Move the mesh or the curve by a hair. *Unsaid.*
- **A `softMod` whose *Falloff Mode* is *Surface*, whose center or falloff curve is keyed, whose curve has no key or passes 0 or 1, or whose handle hangs
  on a joint, turns by half a turn or the longer way round, is sheared or has a *Rotate Axis***: the mesh or the curve arrives without it, and the log names the setting. So does
  a curve with painted weights, or with a radius or an envelope that plays.
- **A cluster that takes a share of a point (painted, or by its envelope), or a `softMod`, whose handle's *Offset Parent Matrix* plays**: the shape arrives
  without it, and the log names the setting.
- **Objects of Blender's that share a mesh, each with modifiers of its own** (a Subdivision, a Lattice, a Simple Deform): each has a mesh of its own in Maya, and
  when it comes home, for a deformer of Maya's belongs to the mesh.
- **A hidden modifier Maya has no deformer for, or a hidden one beside a modifier that is sampled**: it is left behind.
- **A `deltaMush` with an *Inward* or *Outward Constraint*, a *Scale* or a *Distance Weight*, or on a part of the mesh**: the mesh arrives without it.
- **A NURBS curve above degree 5** arrives as an Empty, and what rides it is keyed; the log names both.
- **Normals of a mesh's own** (a weighted normal) turn with its skin in both apps. Where shape keys or another deformer
  reshape the mesh they stand still in Maya; the log says so.
- **Bone envelopes** bind no skin in Maya. **Per-point attributes** other than UVs, colors and creases stay behind.
- **A Displacement or a Volume of a material**: left behind.
- **A Normal Map's strength**, and what else of a map only Blender has, is drawn by Blender alone.
- **Hair** crosses in one material for each object, and stands still where modifiers move it as the scene plays.
- **A curve whose *Automatic* or *Vector* handles move with a hook, and what turns with a curve that bends**: keyed, a key a frame, on those handles and that turn alone. Exact at whole frames; between them within 2 mm on a curve 4 m long, and 3 degrees.
- **A hook that takes a curve's points in part while its object turns** (straight there, where a cluster follows the arc), **with a falloff, a driven strength or on a curve that moves; hooks or shape keys on a curve of several splines**: a mesh of the result, and the log says so. What rides a curve of several splines so is keyed.
- **A curve that was grouped or moved after its clusters were bound, where one takes a point in part, plays its envelope, or two take one point**: baked.

### Lights, cameras and materials

- **A setting that rides as a custom property** (a Blinn's roll off, a subsurface) stands still: its keys, or what drives
  it, stay behind.
- **A subsurface** is drawn by the app it was made in alone: Maya's has a color of its own, Blender's takes the base color.
- **Shaders mixed or added in Blender** (a Principled BSDF with an Emission added) arrive as one of them, and one no
  reading states (a Holdout, a node group) as the color of a solid viewport. The log names what is left out.
- **A light's own nodes** (Cycles), all but its Emission, are left out. The log names the light.
- **A material with an image on its color is gray in Blender's *Solid* view**: open the *Viewport Shading* menu and set *Color* to *Texture*. *Unsaid.*
- **A camera with a focus object and a size that is animated**: its focus goes to Maya as keys. Take the keys off its size, and it goes as a rig.
- **A panoramic lens** is a flat one.
- **An opacity whose three colors a rig drives apart** stands still: Blender holds one number for the three.
- **Mesh, ambient, volume and photometric lights, light portals, cylinder lights**: an empty object. One beside something else its transform draws is left out.
- **A spot whose node is sized unevenly**: Blender would squash its cone, as Maya does not, so it lands as large each way as along its Z, and returns so. One whose
  size a limit, a rig or an animation layer has a part in, or a rig reads, keeps it, and shows its cone squashed.
- **An *aiNormalize* that is keyed or driven** stands as at the scene's first frame: Blender keys no *Normalize*.
- **An area light whose own *Size* and whose object's scale are both keyed**: Maya has one place for the two. The scale plays, and the size stands as at the scene's first frame.
- **A *Limit Scale* made in Blender on an area light**: the light is as large in Maya as it shows, by keys, for Maya limits its *Size* with its scale.
- **A spot's soft edge** rides by name and is not matched.
- **A sky of anything but one image or color**: no world. Several lit domes: the first is the World.
  A dome brought into a scene that has a World of its own stays out.
- **A sequence whose *Image Number* and *Frame Offset* a rig both drives** plays the first alone. A **tile set (UDIM) that
  plays**, and a **movie**, stand still: the log names the first.
- **A light's color or color temperature, the size of an area light or of a light whose *Normalize* is off, an aperture
  whose film is moved aside, and a Phong's exponent**, where a rig drives them: keyed frame by frame.
- **Shader networks** beyond a map, its gain and its placement arrive as the nearest value, or are left out.
- **The picture behind a camera**, either way: left behind.
- **Light linking**, either way: a light lands on everything.

### Scenes and files

- **What comes home as another node, number or key, and plays the same**: look here for what you miss in the graph. Nothing moves or looks otherwise. *Unsaid.*
  - *Math*: a `quatProd`, a `quatSlerp`, a `eulerToQuat` and an `angleBetween` of a curve's tangent return as an expression; an expression of several outputs as one for each channel, one that
    works out a pole vector as math nodes; a wire of three numbers at once (a pole vector, the place a `nearestPointOnCurve` or a `pointOnCurveInfo` gives a node with a pivot) as three; a node's own *Parent Inverse Matrix* as its parent's *World Inverse Matrix*;
    a driver's *Transform Space* as *Local Space*; a *Mix* that multiplies as a Vector Math;
    a proximity pin of two outputs as two pins, a locator's own *Matrix* as a `multMatrix`, and the handles of each namespace have an IK solver of their own.
  - *Attributes*: one of angle, distance or time is a plain number; an array is an attribute for each element (`w[0]` as `w_0_`); a driven *Emit Diffuse* or *Emit Specular* is Arnold's *Diffuse* or *Specular*; an Emission's strength
    is in its color, that of a light's own nodes in the light's color and level; a base weight a rig drives is three parts of the color, each driven alike.
  - *Constraints*: weights of 0.5 and 0.5 are 1 and 1, and keyed ones made in Blender that do not add up to 1 are their shares; the keys of a pair blend's own `weight` are on the node (`blendPoint1` and its kin); two *Limit Rotation* of a bone are one; a scale constraint's rest size is 1; an aim by an axis between two of the node's own goes by the nearest, with an offset; a Track To that turned about
    its target's axis has a helper Empty, and a scale of -1 on X under one is 1.
  - *Keys*: *Synchronized Euler* and *Tangent Dependent* are the independent, slerp or squad curves that play the same; a quaternion is keyed on all four numbers at once, by its turn alone; a pivot has a few keys more, or its scale pivot keyed beside it; an
    image sequence that goes below 0 is keyed at each image; keys that hold a leaning bone still along an axis are left out.
  - *Shapes*: a curve or a surface may have another order or other *Cyclic* and *Endpoint* switches; a blend shape's *Envelope* or a target group's weight that stands still is part of the shape; a skeleton no skin binds has a bind pose.
- **Names that do not come home**: name these again in Maya where a script goes by them. An effector
  of Maya's own name (`effector1`) has the next number; the second of two sounds whose names differ by a capital or a mark alone has that of its track, in small letters with underscores. A sound placed in Maya has a switch of ours beside it (`audio_clip_<name>`). *Unsaid.*
- **Trax clips** stay behind, named: a clip starts its moves where the last one ended, which no NLA strip can say. A character set is left out, and
  what it holds plays by its own keys.
- **A Time Editor clip with layers of its own, a speed curve or a time warp, one that adds, one moved as a whole, a group, and one that lies within
  another on its track**: what they play stands still, their sources arrive as actions that wait. The log names each, and why.
- **Two Time Editor clips that turn a node about more than one axis, while both play**: Blender mixes the angles one by one, Maya the turns: about
  0.4 degrees apart for turns 20 degrees apart, 3.5 for turns 60 apart. The log says by how many.
- **A channel only some of an object's Time Editor clips have, weights keyed unevenly, a clip that starts part of the way through a pass, a layer or
  a constraint over a clip, a layer on any joint of the same armature too**: a key a frame where no strips play it so.
  The log names the objects.
- **A Time Editor clip whose weight shows only on channels that keys play over** returns as keys, and one keyed as
  quaternions as curves of angles, within a degree. The lock of a track that plays, and a composition that does not
  play, stay behind.
- **Camera Sequencer shots, assets and render layers of Maya's; other scenes, a scene's own properties, an action's pose
  markers, empty collections, groups of properties, vertex groups nothing reads and unused material slots of Blender's**:
  left behind.
- **A muted key on what an object draws or wears** (its data, its material) stays behind.
- **A muted key of an animation layer** stays behind where another layer plays its channel, or its layer adds, is weighed
  or is muted; the log names it.
- **A curve with a modifier on it, or an easing of Blender's own, and what physics moves**: a key a frame.
- **A Blender scene whose *Unit Scale* is not 1** returns at 1, that size on its objects; the log says so. A Maintain Volume, a Copy Scale with a power, a Limit Scale in World Space and
  a Stretch To of such a scene are baked on the way home; in Maya they play.
- **Render settings** stay with their app: Arnold's options, Cycles, view layers. *Unsaid.*
- **A Stingray PBS in a kept `.ma`** is a Standard Surface marked `sourceShader`; an import, and a bake for a reference,
  make it again.
- **A `.mb`** needs a Maya once, to save it as a `.ma`. A missing referenced file is named.
- **A scene with no object** is not converted, even where it has a World.
- **A muted sound** is left out.
- **What a tool of ours keeps for one scene alone** (light rigs, an export's baseline, what a light bake last saw) is held
  in the other app for the app it is of, read by nothing there, and is the scene's own again when it returns. It does not
  come into a scene that holds work already. What undoes a bake or an effect stays where that was done, and the log says so.
- **Keys parked from an animation layer, a shape, a material, a constraint's weight or a bone's switch** stay where they
  were parked. A clip is numbered anew in each file.
- **Some edits a Maya file makes to a file it references** are not made in Blender; the log says that not all of them are.
- **A file sent home says it is of an older version of Maya** when opened in a later update of 2025. Nothing is lost.
- **A letter outside the computer's code page** reads by its number in Maya (`&#21517;`), and is itself again in Blender.

## Links

- [How the converter is built](../../design/scene_conversion.md): its parts, and the decisions behind the mapping.
- [Its rules for a change](../../../pythontk/file_utils/ma_file/AGENTS.md): how a construct is added and proven.
- [The deliverable format](deliverable_format.md): what an export to Unity or the web carries, which is another thing.

# !/usr/bin/python
# coding=utf-8
"""glTF -> Maya's own scene text, with no Maya: :meth:`MeshConvert.gltf_to_ma`.

What the glTF says is :class:`~._gltf_scene.GltfScene`'s to read; this states it in a
:class:`~pythontk.MaText`, whose parts the hand-off's other writers share
(``MaParts``, ``MaShading``, ``MaLanding``): a mesh over welded points with its
normals, UV and color sets, an edge soft where its normals say so; one shape under each
object that shares it; joints, skins and their bind pose; morph targets as a blend shape;
materials as ``standardSurface`` networks over the images written beside; LOD groups,
cameras and lights.

The clips are read by the rule an FBX's takes are (:meth:`FbxFile.take_layout`): the
ones that agree play, joined on the time line; each other is written whole as
curves that drive nothing, with a ``network`` node that says what each would key
(:attr:`GltfToMa.CLIP`), for the receiver to park. A file is written in centimeters, in the
up axis asked for.
"""

import json
import logging
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_landing import MaLanding
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_shading import MaShading
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.mesh_convert._gltf_scene import (
    GltfClip,
    GltfDocument,
    GltfPlace,
    GltfScene,
    _Gltf,
)
from pythontk.file_utils.mesh_convert._lights import _Lights
from pythontk.file_utils.mesh_convert.fbx_file import FbxFile, _FbxCurve
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.vid_utils._vid_utils import VidUtils

logger = logging.getLogger(__name__)

#: ``(a node, its plug)``.
_Plug = Tuple[Any, str]


class _GltfToMaInternal:
    """What each part of a glTF is in Maya's terms."""

    #: The ``network`` node of a clip that does not play: its name there, who it keys and with what.
    CLIP, NODES, CURVES, KEYED = "gltfClip", "gltfNodes", "gltfCurves", "gltfKeyed"
    TYPES = {"LimbNode": "joint", "LodGroup": "lodGroup"}
    LIGHTS = {"point": "pointLight", "spot": "spotLight", "directional": "directionalLight"}
    #: A transform's channels: ``{path: its name}``.
    CHANNELS = {"translation": "translate", "rotation": "rotate", "scale": "scale"}
    #: The frame rates Maya has, of those a glTF's clock may name.
    RATES = (12, 15, 23.976, 24, 25, 29.97, 30, 48, 50, 59.94, 60, 90, 100, 120)
    #: What turns a camera or a light whose node looks down another axis (``GltfPlace.turned``).
    AXES = {"Camera": (0.0, -90.0, 0.0), "Light": (-90.0, 0.0, 0.0)}
    _CONSTANT, _LINEAR = FbxFile._CONSTANT, FbxFile._LINEAR

    def __init__(self, doc: GltfDocument, *, texture_dir: str, include_animation: bool = True, fps: Optional[float] = None, up_axis: str = "y"):
        self.scene = GltfScene(
            doc, texture_dir=texture_dir, include_animation=include_animation, fps=fps, turns=True, up_axis=up_axis, rates=self.RATES
        )
        self.up_axis = up_axis
        self.made: Dict[GltfPlace, Any] = {}
        self.shapes: Dict[Any, Any] = {}  # each mesh's shape
        self.blends: Dict[Any, Any] = {}  # each mesh's blend shape
        self.poses: Dict[int, Any] = {}  # each skin's bind pose
        self.groups: Dict[Optional[int], Any] = {}  # each material's shading group

    # ------------------------------------------------------------ places
    def _place(self, place: GltfPlace) -> None:
        ma, above = self.ma, self.made.get(place.parent)
        node = self.made[place] = ma.make(self.TYPES.get(place.kind, "transform"), place.name, above)
        for name, values, rest in zip(self.CHANNELS.values(), place.place, (0.0, 0.0, 1.0)):
            if any(abs(value - rest) > 1e-12 for value in values):
                ma.put(node, name, *map(float, values), kind="double3")
        if place.kind == "LimbNode":
            ma.put(node, "ssc", False)  # glTF's joints hand their scale on
            if above is not None and above.type == "joint":
                ma.wire(above, "s", node, "is")
        elif place.kind == "LodGroup":
            self._levels(place, node)
        elif not place.turned and place.kind in self.AXES:
            ma.put(node, "ra", *self.AXES[place.kind], kind="double3")
        if not place.visible:
            ma.put(node, "v", False)
        for name, value in (place.user or {}).items():
            name = UsdLayers.spelled(name)
            if ma.long(node, name):  # one Maya's node has already, or two names spelled alike
                self.unheld[name] = None
            else:
                ma.give(node, name, value)

    def _levels(self, place: GltfPlace, node: Any) -> None:
        """Switch the levels of the group *node* by how high it stands in the view."""
        ma, view = self.ma, self.ma.view()
        ma.put(node, "ush", True)
        for index, percent in enumerate(LodChain.to_fbx_thresholds(place.heights)):
            ma.put(node, f"pth[{index}]", percent)
        ma.wire(view, "wm", node, "cm")
        ma.wire(view, "fl", node, "fl")

    # ------------------------------------------------------------ what a place draws
    def _shape(self, node_type: str, node: Any, *said: str) -> Any:
        return self.ma.make(node_type, f"{node.name}Shape", node, 'setAttr -k off ".v"', *said)

    def _draw(self, place: GltfPlace) -> None:
        node = self.made[place]
        if place.mesh is not None:
            self._mesh(place, node)
        elif place.camera is not None:
            self._camera(node, self.scene.lens(place.camera))
        elif place.light is not None:
            self._light(node, place.light)

    def _mesh(self, place: GltfPlace, node: Any) -> None:
        ma, parts, mesh = self.ma, self.parts, self.scene.geometries[place.mesh]
        shape = self.shapes.get(place.mesh)
        if shape is not None:
            ma.hang(shape, node)
        else:
            shape = self.shapes[place.mesh] = self._shape("mesh", node, 'setAttr ".vir" yes', 'setAttr ".vif" yes')
            named = [_Gltf.uv_set(k) for k in range(len(mesh.uvs))], [f"colorSet{k + 1}" for k in range(len(mesh.colors))]
            parts.sets(shape, *named)
            held, deforms = shape, bool(mesh.targets) or mesh.skin is not None
            if deforms:  # what its deformers read, and no one sees
                held = ma.make("mesh", f"{shape.name}Orig", node, 'setAttr -k off ".v"', 'setAttr ".io" yes')
                parts.sets(held, *named)
            rows = lambda values, width, kind="f4": np.asarray(values, "f8").reshape(-1, width).astype(kind)  # noqa: E731
            totals = np.full(len(mesh.corners) // 3, 3)
            normals = rows(mesh.normals, 3)
            ends, soft, sides = parts.edges(mesh.corners, totals, normals)
            uvs = [(rows(values, 2), at) for values, at in mesh.uvs]
            colors = [(rows(values, 4), np.asarray(at)) for values, at in mesh.colors]
            # All zeros is how an export from Maya says a corner was never colored.
            colors = [(values, np.where(values[at].any(1), at, -1)) for values, at in colors]
            parts.mesh(held, rows(mesh.points, 3), ends, soft, sides, totals, uvs, colors, None if deforms else normals)
            last = held, "w"
            if mesh.targets:
                last = parts.targets(held, last, f"{node.name}_shapes", self._targets(mesh))
                self.blends[place.mesh] = last[0]
            if mesh.skin is not None:
                last = self._skin(place, node, held, last)
            if last[0] is not held:
                ma.wire(*last, shape, "i")
        drawn = set(mesh.faces)
        worn = [(self.groups[slot], number) for number, slot in enumerate(mesh.slots) if number in drawn]
        parts.wear(node, shape, worn or [(self.groups[None], 0)], mesh.faces)
        for group, _number in worn:
            self.shading.read_sets(group, shape)
        if mesh.skin is not None:
            parts.still(node)

    @staticmethod
    def _targets(mesh: Any) -> Iterable[Tuple[str, Any, Any, float, Any]]:
        for name, weight, moved in mesh.targets:
            points = sorted(moved) or [0]  # one that moves nothing is a target still
            moves = [moved[point][0] if moved else (0.0, 0.0, 0.0) for point in points]
            yield name, np.array(points), np.array(moves, "f8") * 100.0, weight, None

    def _skin(self, place: GltfPlace, node: Any, held: Any, last: _Plug) -> _Plug:
        """Bind it to the joints that weigh a point of it, where the file says they were."""
        mesh = self.scene.geometries[place.mesh]
        bound = [(slot, self.made[joint], np.reshape(ibm, (4, 4))) for slot, joint, ibm in self.scene.binds(mesh.skin)]
        weighing = [(slot, joint, inverse) for slot, joint, inverse in bound if mesh.influences.get(slot)]
        if not weighing:
            return last
        if mesh.skin not in self.poses:
            values, kept = MaEval(self.ma), {joint.id for joint in self.made.values() if "bindPose" in joint.values}
            stands = lambda above: np.reshape(values.world(above), (4, 4))  # noqa: E731
            rests = {joint.id: np.linalg.inv(inverse) for _slot, joint, inverse in bound if abs(np.linalg.det(inverse)) > 1e-12}
            self.poses[mesh.skin] = self.parts.pose(rests, stands, kept)
        rows: List[List[str]] = [[] for _ in range(len(mesh.points) // 3)]
        for index, (slot, _joint, _inverse) in enumerate(weighing):
            for point, weight in mesh.influences[slot].items():
                rows[point] += (str(index), f"{weight:.9g}")
        stood = np.reshape(self.scene.stands(), (4, 4))
        joints = [(joint, inverse) for _slot, joint, inverse in weighing]
        return self.parts.skin(held, last, f"{node.name}_skin", joints, rows, self.poses[mesh.skin], stood)

    def _camera(self, node: Any, lens: Any) -> None:
        shape = self._shape("camera", node)
        self.ma.put(shape, "cap", *lens.film, kind="double2")
        self.ma.put(shape, "fl", lens.focal)
        self.ma.put(shape, "ff", 1)
        self.ma.put(shape, "ncp", max(lens.near, 1e-3))
        self.ma.put(shape, "fcp", lens.far)
        if lens.ortho:
            self.ma.put(shape, "o", True)
            self.ma.put(shape, "ow", lens.width)

    def _light(self, node: Any, light: Dict[str, Any]) -> None:
        """The punctual *light* by the one rule for a centimeter file (``_Lights.fbx_values``,
        whose intensity is Maya's in percent)."""
        said = _Lights.fbx_values(light, 0.01)
        shape = self._shape(self.LIGHTS[light["type"]], node)
        self.ma.put(shape, "cl", *said["Color"], kind="float3")
        self.ma.put(shape, "in", said["Intensity"] / 100.0)
        if said["DecayType"]:
            self.ma.put(shape, "de", said["DecayType"])
        if "OuterAngle" in said:
            self.ma.put(shape, "ca", said["InnerAngle"])
            self.ma.put(shape, "pa", (said["OuterAngle"] - said["InnerAngle"]) / 2.0)

    # ------------------------------------------------------------ motion
    def _channels(self, clip: GltfClip) -> Dict[Tuple[int, str], Tuple[Any, str, _FbxCurve]]:
        """``{(node's id, plug): (the node, the curve's type, the curve)}`` of all *clip* keys."""
        ticks = FbxFile.TICKS_PER_SECOND
        found: Dict[Tuple[int, str], Tuple[Any, str, _FbxCurve]] = {}

        def add(node: Any, plug: str, kind: str, times: List[int], values: Sequence[float], steps: bool) -> None:
            run = [self._CONSTANT if steps else self._LINEAR]
            found[node.id, plug] = (node, kind, _FbxCurve(times, list(values), run, [(0.0,) * 4], [0], 0.0))

        for place, path, track in clip.places:
            seconds, rows, steps = self.scene.keys(path, track, place)
            times, name = [round(t * ticks) for t in seconds], self.CHANNELS[path]
            for axis, column in zip("XYZ", zip(*rows)):
                add(self.made[place], f"{name}{axis}", MaLanding.CURVES[name], times, column, steps)
        for key, track in clip.weights.items():
            seconds, rows, steps = self.scene.weights(key, track)
            times = [round(t * ticks) for t in seconds]
            for index, column in enumerate(zip(*rows)):
                add(self.blends[key], f"weight[{index}]", "animCurveTU", times, column, steps)
        for node, (seconds, flags, _held) in clip.shown.items():
            times = [round(t * ticks) for t in seconds]
            for place in dict.fromkeys((self.scene.place_of[node], self.scene.moves(node))):
                if place is not None:
                    add(self.made[place], "visibility", "animCurveTU", times, [1.0 if v[0] else 0.0 for v in flags], True)
        return found

    def _layout(self, clips: Dict[str, Dict[Any, Any]]) -> Dict[str, Any]:
        """Which clips play together and which are parked (``FbxFile.take_layout``)."""
        takes = [{"name": name, "channels": {key: {"curve": row[2]} for key, row in held.items()}} for name, held in clips.items()]
        labels = {key: f"{row[0].name}.{key[1]}" for held in clips.values() for key, row in held.items()}
        return FbxFile._layout({"takes": takes, "labels": labels}, next(iter(clips)), 1e-4, self.scene.fps)

    def _curve(self, node: Any, plug: str, kind: str, times: Sequence[int], values: Sequence[float], steps: Sequence[bool]) -> Any:
        """A curve of these keys, but those a held value has no use for."""
        name = "".join(c if c.isalnum() else "_" for c in plug.rstrip("]"))
        curve = self.ma.make(kind, f"{node.name}_{name}", None, 'setAttr ".tan" 2', 'setAttr ".wgt" no')
        last = len(times) - 1
        kept = [i for i in range(last + 1) if i in (0, last) or values[i - 1] != values[i] or values[i] != values[i + 1]]
        rate = _Gltf.exact_rate(self.scene.fps) / FbxFile.TICKS_PER_SECOND
        self.ma.run(curve, "ktv[]", [word for i in kept for word in (f"{times[i] * rate:.12g}", f"{values[i]:.9g}")], 2)
        if any(steps):
            self.ma.run(curve, "kot[]", ["5" if steps[i] else "2" for i in kept])
        self.keys += len(kept)
        return curve

    def _play(self, held: Sequence[Dict[Any, Any]]) -> None:
        """Key the scene by the clips that play, each channel's keys joined into one curve."""
        values_of = MaEval(self.ma)
        for key in dict.fromkeys(key for clip in held for key in clip):
            rows = [clip[key] for clip in held if key in clip]
            node, kind, curve = rows[0]
            times, values, flags, counts = curve.times, curve.values, curve.flags, [len(curve.times)]
            if len(rows) > 1:
                times, values, flags, _data, counts, _seams = FbxFile._union_curves([row[2] for row in rows])
            rest = float(values_of.number(node, key[1])) / values_of.unit(node, key[1])
            if all(abs(value - rest) <= 1e-6 * max(1.0, abs(rest)) for value in values):
                continue  # it stands there already
            steps = [bool(flag & self._CONSTANT) for flag, count in zip(flags, counts) for _ in range(count)]
            self.ma.wire(self._curve(node, key[1], kind, times, values, steps), "o", node, key[1])

    def _park(self, name: str, held: Dict[Any, Any]) -> None:
        """Write the clip *name* whole beside what plays: curves that drive nothing, each
        held by a node that says what it would key."""
        ma = self.ma
        clip = ma.make("network", self.CLIP, None, 'addAttr -ci true -sn "{0}" -ln "{0}" -dt "string"'.format(self.CLIP))
        ma.say(clip, *(f'addAttr -ci true -m -sn "{word}" -ln "{word}" -at "message"' for word in (self.NODES, self.CURVES)))
        ma.say(clip, 'addAttr -ci true -sn "{0}" -ln "{0}" -dt "string"'.format(self.KEYED))
        ma.put(clip, self.CLIP, name, kind="string")
        nodes: Dict[int, int] = {}
        keyed = []
        for index, ((uid, plug), (node, kind, curve)) in enumerate(held.items()):
            if uid not in nodes:
                nodes[uid] = len(nodes)
                ma.wire(node, "msg", clip, f"{self.NODES}[{nodes[uid]}]")
            steps = [bool(curve.flags[0] & self._CONSTANT)] * len(curve.times)
            ma.wire(self._curve(node, plug, kind, curve.times, curve.values, steps), "msg", clip, f"{self.CURVES}[{index}]")
            keyed.append([nodes[uid], plug])
        ma.put(clip, self.KEYED, json.dumps(keyed), kind="string")

    def _animate(self) -> None:
        clips = {clip.name: self._channels(clip) for clip in self.scene.clips}
        clips = {name: held for name, held in clips.items() if held}
        if not clips:
            return
        layout = self._layout(clips)
        self._play([clips[name] for name in layout["live"]])
        for name in layout["stash"]:
            self._park(name, clips[name])
            logger.info("%s: %s is written beside what plays: %s", os.path.basename(self.scene.doc.path), name, layout["conflicts"].get(name))
        self.scene.report.update(playing=layout["live"], parked=layout["stash"])


class GltfToMa(_GltfToMaInternal):
    """One conversion: a glTF's scene as the text of a ``.ma``."""

    def state(self) -> Any:
        """The file, as a scene of text (``MaText``)."""
        scene, self.keys = self.scene.read(), 0
        self.unheld: Dict[str, None] = {}  # each custom property an attribute of Maya's stands in the way of
        self.ma = MaText.new(linear="centimeter", angle="degree", time=VidUtils.get_frame_rate(scene.fps or 24.0))
        self.ma.file_info[MaEval.UP] = self.up_axis
        self.parts, self.shading = MaParts(self.ma), MaShading(self.ma)
        self.groups[None] = self.ma.find("initialShadingGroup")[0]
        for made in scene.materials:
            if made.index is not None:
                self.groups[made.index] = self.shading.material(made.name, made.entry)
        for place in scene.places:
            self._place(place)
        for place in scene.places:
            self._draw(place)
        levels: Dict[GltfPlace, int] = {}
        for place in scene.places:
            group = place.parent
            if group is not None and group.kind == "LodGroup":
                index = levels[group] = levels.get(group, -1) + 1
                self.ma.wire(self.made[group], f"o[{index}]", self.made[place], "lodv")
        self._animate()
        landing = MaLanding(self.ma, {place.name: [node] for place, node in self.made.items()}, logger)
        #: What the file does not state, or not whole: a receiver's to land.
        self.left = landing.land(self._renamed(scene.sections()))
        self.notices = self.shading.notices + landing.notices
        if self.unheld:
            scene.report["skipped"].setdefault("custom properties", []).extend(self.unheld)
            self.notices.append(f"Custom properties named as one the node has are not carried: {', '.join(self.unheld)}")
        for notice in self.notices:
            logger.warning(notice)
        scene.report["keys"] = self.keys
        return self.ma

    def _renamed(self, sections: Dict[str, Any]) -> Dict[str, Any]:
        """*sections* with each material by the name its shader has here: one named as a
        node of Maya's own is numbered."""
        shaders = {made.name: self.groups[made.index].sources["surfaceShader"][0] for made in self.scene.materials if made.index is not None}
        names = {name: self.ma.nodes[shader].name for name, shader in shaders.items()}
        told = [dict(entry, name=names[entry["name"]]) for entry in sections[HandoffManifest.MATERIALS]]
        every = [names.get(name, name) for name in sections[HandoffManifest.SCENE_MATERIALS]]
        return {**sections, HandoffManifest.MATERIALS: told, HandoffManifest.SCENE_MATERIALS: every}

    @classmethod
    def gltf_to_ma(
        cls,
        src: str,
        dst: Optional[str] = None,
        *,
        texture_dir: Optional[str] = None,
        include_animation: bool = True,
        fps: Optional[float] = None,
        up_axis: str = "y",
        overwrite: bool = False,
        report: Optional[Dict[str, Any]] = None,
    ) -> str:
        src, dst, texture_dir = GltfDocument.paths(src, dst, ".ma", texture_dir, overwrite)
        build = cls(
            GltfDocument(src), texture_dir=texture_dir, include_animation=include_animation, fps=fps, up_axis=up_axis
        )
        build.state().write(dst)
        HandoffManifest.build(**build.left).write(dst)
        said = build.scene.report
        logger.info(
            "gltf_to_ma: %s -> %s (%d node(s), %d mesh(es), %d material(s), %d texture(s), %d key(s)).",
            os.path.basename(src), os.path.basename(dst), said["nodes"], said["meshes"], said["materials"], said["textures"], said["keys"],
        )  # fmt: skip
        if report is not None:
            report.update(said)
        return dst

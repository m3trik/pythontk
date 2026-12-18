# !/usr/bin/python
# coding=utf-8
"""What a sender states of a scene beside its geometry and its places, made part of a
``.ma``: what each empty was, what shows, its lights, its hand-set keys, its clock."""

import math
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_transfer import RigTransfer
from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.math_utils.key_curve import KeyCurve


class _MaLandingInternal:
    """Each section's landing, and the curves several of them key."""

    INFINITY = {"constant": 0, "linear": 1, "cycle": 3, "cycle_offset": 4, "oscillate": 5}
    FIXED, LINEAR = 1, 2
    TANGENTS = {"linear": 2, "step": 5, "stepnext": 17}
    #: What keys each family of a transform's channels.
    CURVES = {"translate": "animCurveTL", "rotate": "animCurveTA", "scale": "animCurveTU"}
    #: The lights Maya has no node of its own for, and the nearest it has.
    NEAREST = {"aiAreaLight": "areaLight"}
    LIGHTS = {"SphereLight": "pointLight", "RectLight": "areaLight", "DiskLight": "areaLight", "DistantLight": "directionalLight"}
    #: The sender's world, which its rig and its keys are told in: its unit, and the axis it stands up on.
    SENDER_UNIT, SENDER_UP = "m", "z"

    def __init__(
        self,
        scene: MaText,
        nodes: Mapping[str, Sequence[MaNode]],
        logger: Any = None,
    ):
        """
        Parameters:
            scene: The file to land in.
            nodes: What each name the sender has for a node stands for. The ``keys``
                section names each node as the file does (``second|twin``), and so may
                a channel of the ``shots`` section, which leaves with the file.
            logger: Told how the rig landed, record by record where one did not.
        """
        self.scene, self.nodes, self.logger = scene, nodes, logger
        self.eval = MaEval(scene)
        self.notices: List[str] = []  #: What did not land, each a sentence.
        self._ids: Any = None  # the ids of the nodes the sender placed

    def _named(self, name: str) -> Sequence[MaNode]:
        """The nodes *name* stands for: the sender's name for them, else the file's own
        name, or path, of one the sender placed."""
        held = self.nodes.get(name)
        return self._in_file(name) if held is None else held

    def _in_file(self, name: str) -> List[MaNode]:
        """The nodes the sender placed that the file names *name*: their own name, or a
        path that tells one apart."""
        if self._ids is None:
            self._ids = {node.id for node in self._placed()}
        return [node for node in self.scene.find(name) if node.id in self._ids]

    def _path(self, path: Sequence[str]) -> List[str]:
        """*path*, a sender's name each step, as the file holds the node it ends at."""
        held = self.nodes.get(path[-1]) if path else None
        if not held:
            return list(path)
        return [self.scene.nodes[uid].name for uid in self.scene.chains(held[0].id)[0]]

    def _below(self, node: MaNode, kind: str = "transform") -> List[MaNode]:
        kids = (self.scene.nodes[uid] for uid in node.children)
        return [kid for kid in kids if self.scene.is_a(kid, kind)]

    def _placed(self) -> Iterable[MaNode]:
        return dict.fromkeys(node for held in self.nodes.values() for node in held)

    # ------------------------------------------------------------------ empties
    def _empties(self, entries: Iterable[Mapping[str, Any]]) -> None:
        """Draw a locator for each bare transform that marks a place, not a group: one a
        person marked so, or one that holds nothing."""
        marked: Dict[str, bool] = {}
        for entry in entries:
            said = str(entry.get(HandoffManifest.NODE_TYPE_KEY) or "").lower()
            if said:
                marked[entry["name"]] = said == "locator"
            elif (entry.get("display_type") or "PLAIN_AXES") != "PLAIN_AXES":
                marked[entry["name"]] = True
        marks = {node.id: keep for name, keep in marked.items() for node in self.nodes.get(name, ())}
        for node in self._placed():
            if node.type != "transform" or self._below(node, "shape"):
                continue
            if marks.get(node.id, not self._below(node)):
                self.scene.make("locator", f"{node.name}Shape", node, 'setAttr -k off ".v"')

    # ------------------------------------------------------------------ what shows
    def _visibility(self, shown: Mapping[str, Any]) -> None:
        states: Dict[MaNode, Any] = {}
        for name, state in shown.items():
            nodes = self.nodes.get(name, ())
            if not nodes:
                self.notices.append(f"{name}: its show or hide met no node.")
            states.update((node, state) for node in nodes)
        self.show(states)

    def show(self, states: Mapping[MaNode, Any]) -> None:
        """Key each node's show and hide, held between keys (``[[frame, 1 | 0], ...]``), and
        hide the ones that are never shown (``0``)."""
        hidden: List[MaNode] = []
        for node, keys in states.items():
            if isinstance(keys, (int, float)):
                hidden += [] if keys else [node]
                continue
            curve = self.scene.make("animCurveTU", f"{node.name}_visibility", None, 'setAttr ".tan" 18', 'setAttr ".wgt" no')
            self.scene.run(curve, "ktv[]", [word for at, on in keys for word in (repr(float(at)), str(int(on)))], 2)
            self.scene.run(curve, "kot[]", ["5"] * len(keys))
            self.scene.wire(curve, "o", node, "v")
        self._hide(hidden)

    def _hide(self, hidden: Iterable[MaNode]) -> None:
        """Hide each of *hidden*, and nothing that shows: Maya hides a transform with all
        it holds, so where something under one shows, only what it draws itself goes."""
        hidden = dict.fromkeys(hidden)

        def shows(node: MaNode) -> bool:
            own = node not in hidden and node.type != "joint"
            return own or any(shows(kid) for kid in self._below(node))

        def off(node: MaNode) -> None:
            if "visibility" not in node.sources and node.values.get("visibility") is not False:
                self.scene.put(node, "v", False)

        def switch_off(node: MaNode) -> None:
            if not shows(node):
                off(node)
                return
            for shape in self._below(node, "shape"):
                if not shape.values.get("intermediateObject"):
                    off(shape)
            for kid in self._below(node):
                if kid.type == "joint":
                    switch_off(kid)

        for node in hidden:
            switch_off(node)

    # ------------------------------------------------------------------ lights
    def _lights(self, entries: Iterable[Mapping[str, Any]]) -> None:
        """Make each light of Maya's own controls. What only a renderer's plug-in holds (a
        soft edge, a disk) is the receiver's to add: no file states a node's attribute
        that its Maya may not have."""
        for entry in entries:
            for node in self.nodes.get(entry["path"][-1], ()):
                try:
                    shape = self._light(node, entry["light"])
                except ValueError as error:
                    self.notices.append(f"{node.name}: its light was not built: {error}")
                    continue
                if entry.get("hidden"):
                    self.scene.put(shape, "v", False)

    def _light(self, node: MaNode, statement: Mapping[str, Any]) -> MaNode:
        import numpy as np

        from pythontk.core_utils.engines.lighting.light_factors import LightFactors
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.img_utils._img_utils import ImgUtils

        said = LightStatement.resolved(dict(statement))
        own = dict((statement.get("attrs") or {}).get("maya") or {})
        kind = own.pop("nodeType", None) or ("spotLight" if "shaping:cone:angle" in statement else self.LIGHTS.get(said["type"]))
        kind = self.NEAREST.get(kind, kind)
        if kind not in self.scene.types:
            raise ValueError(f"Maya has no light for a {said['type']}.")
        given = LightFactors.from_statement("maya", kind, float(said["intensity"]), normalize=bool(said["normalize"]))
        space = self.scene.find("defaultColorMgtGlobals")[0].values.get("workingSpaceName") or "scene-linear Rec.709-sRGB"
        color = np.asarray(said["color"], "f8")
        if said["enableColorTemperature"]:
            kelvin = float(said["colorTemperature"])
            if not np.allclose(color, LightFactors.kelvin_color(kelvin, space), rtol=1e-3, atol=1e-3):
                color = color * ImgUtils.blackbody_rgb(kelvin)
        color = np.maximum(ImgUtils.convert_scene_linear(color, "scene-linear Rec.709-sRGB", space)[:3], 0.0)
        shape = self.scene.make(kind, f"{node.name}Shape", node, 'setAttr -k off ".v"')
        self.scene.put(shape, "cl", *(float(f"{v:.9g}") for v in color), kind="float3")
        self.scene.put(shape, "in", LightStatement.level(given.intensity, said["exposure"]))
        if kind != "directionalLight":
            self.scene.put(shape, "de", 2)  # it fades by the square of the distance
        if kind == "spotLight":
            self.scene.put(shape, "ca", 2.0 * float(said["shaping:cone:angle"]))
        for attr, value in own.items():
            if self.scene.long(shape, attr) and isinstance(value, (int, float)):
                self.scene.put(shape, attr, value)
        if kind == "areaLight":
            sizes = (said["radius"],) * 2 if said["type"] == "DiskLight" else (said["width"] / 2.0, said["height"] / 2.0)
            self._size(node, [float(size) * 100.0 for size in sizes])
        return shape

    def _size(self, node: MaNode, sizes: Sequence[float]) -> None:
        """Scale *node* so its world X and Y reach *sizes* centimeters: a Maya area light
        is two units wide."""
        world = self.eval.world(node)
        scales = self.eval.three(node, "scale")
        if any(f"scale{axis}" in node.sources for axis in "XY"):
            self.notices.append(f"{node.name}: its scale is keyed, so its light keeps that size.")
            return
        for axis, size in enumerate(sizes):
            reach = math.sqrt(sum(v * v for v in world[axis * 4 : axis * 4 + 3]))
            scales[axis] = scales[axis] * size / reach if reach else size
        self.scene.put(node, "s", *scales, kind="double3")
        self.eval.forget()
        if self._below(node):
            self.notices.append(f"{node.name}: its scale sizes its light, and scales what hangs under it too.")

    # ------------------------------------------------------------------ attributes
    #: A key's interpolation (``ShotTransfer``) -> its tangents' kinds, in and out.
    INTERPOLATIONS = {"step": (2, 5), "linear": (2, 2), "smooth": (18, 18)}

    def _attributes(self, shots: Mapping[str, Any]) -> Dict[str, Any]:
        """Key what a person's attributes play (the channels of the ``shots`` section), where
        a node has one, and return the section without them: a channel with a way of its own
        to be made is left to a receiver that knows it."""
        left: Dict[str, Dict[str, Any]] = {}
        for name, records in (shots.get("channels") or {}).items():
            for attr, record in records.items():
                nodes = [node for node in self._named(name) if attr in node.added]
                for node in nodes if record.get("keys") else ():
                    self._played(node, attr, record["keys"])
                if not nodes:
                    left.setdefault(name, {})[attr] = record
        return dict(shots, channels=left)

    def _played(self, node: MaNode, attr: str, keys: Sequence[Sequence[Any]]) -> None:
        curve = self.scene.make("animCurveTU", f"{node.name}_{attr}", None, 'setAttr ".tan" 18', 'setAttr ".wgt" no')
        self.scene.run(curve, "ktv[]", [repr(float(v)) for key in keys for v in key[:2]], 2)
        kinds = [self.INTERPOLATIONS.get(key[2] if len(key) > 2 else "smooth", (18, 18)) for key in keys]
        for side, plug in enumerate(("kit", "kot")):
            if any(kind[side] != 18 for kind in kinds):
                self.scene.run(curve, f"{plug}[]", [str(kind[side]) for kind in kinds])
        self.scene.wire(curve, "o", node, attr)

    # ------------------------------------------------------------------ rig
    def _rig(self, section: Mapping[str, Any]) -> None:
        """Build the rig the sender read, each record that holds to its samples in the place
        of the keys it stands for."""
        self.eval.forget(wires=True)
        known = {node.id: name for name, held in self.nodes.items() for node in held}
        builder = MaRigBuilder(self.scene, self.eval, known)
        RigTransfer.apply(
            dict(section), builder, list(self._placed()), source_unit=self.SENDER_UNIT, source_up_axis=self.SENDER_UP, logger=self.logger
        )

    # ------------------------------------------------------------------ keys
    def _keys(self, section: Mapping[str, Mapping[str, Any]]) -> None:
        """Put each hand-set curve back where its samples are (``KeyCurve.land``) on the
        node the file names as the section does, on the axis the file plays it on. A sender keys in its own axes: what hangs under a node
        keeps them, and what stands in the world of a file that stands up on another axis
        has the two exchanged (``ShotTransfer.swap_up_axis``; a joint turns from its rest,
        about its own)."""
        turned = self.eval.up != self.SENDER_UP
        for name, channels in section.items():
            curves = {attr: KeyCurve.from_dict(data) for attr, data in (channels or {}).items() if HandoffManifest.key_channel(attr)}
            for node in self._in_file(name):
                spell = ShotTransfer.swap_up_axis if turned and not node.parents and node.type != "joint" else str
                families: Dict[str, List[Tuple[int, KeyCurve]]] = {}
                for attr, curve in curves.items():
                    family, axis = HandoffManifest.key_channel(spell(attr))
                    if curve.keys:
                        families.setdefault(family, []).append((axis, curve))
                for family, sources in families.items():
                    self._family(node, family, sources)

    def _family(self, node: MaNode, family: str, sources: List[Tuple[int, KeyCurve]]) -> None:
        import numpy as np

        curves: List[Any] = []  # each a curve of the file, or the plug of a channel that holds
        arrived = []
        times = [time for _axis, curve in sources for time in curve.times()]
        plugs = [f"{family}{letter}" for letter in "XYZ"]
        found = [node.sources.get(plug) or node.sources.get(family) for plug in plugs]
        wired = [self.scene.nodes[source[0]] if source else None for source in found]
        driven = [curve is not None and not self.scene.is_a(curve, "animCurve") for curve in wired]
        for axis, (plug, curve) in enumerate(zip(plugs, wired)):
            if driven[axis] or (curve is None and any(driven)):
                continue
            if curve is None:
                frames = np.arange(math.floor(min(times)), math.ceil(max(times)) + 2.0)
                played = np.full(len(frames), self.eval.number(node, plug) / self.eval.unit(node, plug))
            else:
                keys = np.array([pair for _i, pair in sorted(self.eval.run(curve, "keyTimeValue", 2).items())])
                frames = np.arange(math.ceil(keys[0, 0]), math.floor(keys[-1, 0]) + 1.0)
                played = np.interp(frames, keys[:, 0], keys[:, 1])
            curves.append(curve or plug)
            arrived.append((axis, True, frames.tolist(), played.tolist()))

        def write(index: int, stated: KeyCurve) -> bool:
            curve, plug = curves[index], curves[index]
            if isinstance(plug, str):
                curve = self.scene.make(self.CURVES[family], f"{node.name}_{plug}")
                self.scene.wire(curve, "o", node, plug)
            return self.key(curve, stated)

        if curves:
            KeyCurve.land(sources, arrived, write)

    def key(self, node: MaNode, curve: KeyCurve) -> bool:
        """Make *curve* (in the file's units) the whole of the ``animCurve`` *node*;
        False, with nothing changed, where Maya has no such curve: a span through samples."""
        keys = curve.keys
        if not keys or any(key.samples for key in keys[:-1]):
            return False
        own = self.eval.scales(node.units)
        second = own["time"] / MaEval.TICKS
        unit = own.get(MaEval.GIVES.get(node.type[10], ""), 1.0)
        weighted = curve.weighted and not self._at_thirds(keys)

        def tangent(handle: Sequence[float], way: float) -> Tuple[float, float]:
            x, y = max(handle[0] * way, 0.0) * second, handle[1] * way * unit
            if not x:
                return 1.0, 0.0
            reach = 1.0 / 3.0 if weighted else math.hypot(x, y)
            return x / reach, y / reach

        into = [tangent(key.in_handle, -1.0) for key in keys]
        out = [tangent(key.out_handle, 1.0) for key in keys]
        kinds_out = [self.TANGENTS.get(key.interpolation, self.FIXED) for key in keys]
        kinds_in = [self.FIXED] + [self.LINEAR if kind == self.LINEAR else self.FIXED for kind in kinds_out[:-1]]
        for held in (node.text, node.bulk, node.values):
            held.clear()
        self.scene.say(node, 'setAttr ".tan" 1', f'setAttr ".wgt" {"yes" if weighted else "no"}')
        self.scene.run(node, "ktv[]", [word for key in keys for word in (repr(float(key.time)), repr(float(key.value)))], 2)
        for plug, kinds in (("kit", kinds_in), ("kot", kinds_out)):
            if set(kinds) != {self.FIXED}:
                self.scene.run(node, f"{plug}[]", list(map(str, kinds)))
        if any(key.broken for key in keys):
            self.scene.run(node, "ktl[]", ["no" if key.broken else "yes" for key in keys])
        for plug, rows, part in (("kix", into, 0), ("kiy", into, 1), ("kox", out, 0), ("koy", out, 1)):
            self.scene.run(node, f"{plug}[]", [repr(row[part]) for row in rows])
        for plug, mode in (("pre", curve.pre_infinity), ("pst", curve.post_infinity)):
            if mode != "constant":
                self.scene.put(node, plug, self.INFINITY[mode])
        return True

    @staticmethod
    def _at_thirds(keys: Sequence[Any]) -> bool:
        """Whether every handle of a cubic span ends a third of it out, as an unweighted
        tangent does."""
        for key, after in zip(keys, keys[1:]):
            third = (after.time - key.time) / 3.0
            near = 1e-6 * max(1.0, third)
            if key.interpolation == "bezier" and max(abs(key.out_handle[0] - third), abs(after.in_handle[0] + third)) > near:
                return False
        return True


class MaLanding(_MaLandingInternal):
    """The sections of a hand-off (``HandoffManifest``) a ``.ma`` states itself.

    Example:
        >>> MaLanding(scene, {"lamp": [node]}).land({"visibility": {"lamp": 0}})
        {}
    """

    def land(self, sections: Mapping[str, Any]) -> Dict[str, Any]:
        """Land each of *sections* the file can state, and return the ones that are left
        to a receiver: what it finishes (a light's renderer settings, the clock of a
        scene it adds to), and every other. A light left is named by its path in the
        file, which a receiver meets it by."""
        sections = dict(sections)
        if sections.get(HandoffManifest.SHOTS):  # first: a driver may read one
            sections[HandoffManifest.SHOTS] = self._attributes(sections[HandoffManifest.SHOTS])
        steps = (
            (HandoffManifest.LIGHTS, self._lights),
            (HandoffManifest.EMPTIES, self._empties),
            (HandoffManifest.RIG, self._rig),
            (HandoffManifest.KEYS, self._keys),
            (HandoffManifest.VISIBILITY, self._visibility),
            (HandoffManifest.SCENE, self.clock),
        )
        for name, step in steps:
            if sections.get(name) or name == HandoffManifest.EMPTIES:
                step(sections.get(name) or ())
        if sections.get(HandoffManifest.LIGHTS):
            sections[HandoffManifest.LIGHTS] = [
                dict(entry, path=self._path(entry["path"])) for entry in sections[HandoffManifest.LIGHTS]
            ]
        done = {HandoffManifest.EMPTIES, HandoffManifest.RIG, HandoffManifest.KEYS, HandoffManifest.VISIBILITY}
        return {name: section for name, section in sections.items() if name not in done}

    def clock(self, settings: Mapping[str, Any]) -> None:
        """Set the file's time slider to *settings* (``EnvUtils.scene_settings``), as it
        opens with it."""
        held = {key: float(value) for key, value in settings.items() if value is not None}
        start, end = held.get("frame_start", 1.0), held.get("frame_end", 120.0)
        first, last = held.get("anim_start", start), held.get("anim_end", end)
        words = " ".join(f"{flag} {self.scene.word(value)}" for flag, value in (("-min", start), ("-max", end), ("-ast", first), ("-aet", last)))
        script = self.scene.make("script", "sceneConfigurationScriptNode")
        self.scene.put(script, "b", f"playbackOptions {words} ", kind="string")
        self.scene.put(script, "st", 6)
        now = held.get("frame_current", start)
        self.scene.put(self.scene.find("time1")[0], "o", now)
        self.scene.put(self.scene.find("time1")[0], "unw", now)

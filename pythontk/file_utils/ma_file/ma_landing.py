# !/usr/bin/python
# coding=utf-8
"""What a sender states of a scene beside its geometry and its places, made part of a
``.ma``: what each empty was, what shows, its rig, its hand-set keys, its lights, its clock,
its records."""

import math
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple, Type

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.rig_graph.rig_model import RigRecord
from pythontk.core_utils.engines.rig_graph.rig_transfer import RigTransfer
from pythontk.core_utils.engines.scene_export.scene_records import Scope
from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.handoff.scene_unit import SceneImage, SceneUnit
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_records import MaRecords
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.ma_file.ma_turns import TurnFit
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.math_utils.key_curve import KeyCurve


class _MaLandingInternal:
    """Each section's landing, and the curves several of them key."""

    LIGHTS = {"SphereLight": "pointLight", "RectLight": "areaLight", "DiskLight": "areaLight", "DistantLight": "directionalLight"}
    #: The sender's world, which its rig and its keys are told in: its unit, and the axis it stands up on.
    SENDER_UNIT, SENDER_UP = "m", "z"

    def __init__(
        self,
        scene: MaText,
        nodes: Mapping[str, Sequence[MaNode]],
        logger: Any = None,
        channels: Any = None,
        ends: Any = None,
        ids: Optional[Mapping[int, str]] = None,
        worlds: Iterable[int] = (),
        faults: Optional[Containment] = None,
    ):
        """
        Parameters:
            scene: The file to land in.
            nodes: What each name the sender has for a node stands for. The ``keys``
                section names each node as the file does (``second|twin``), and so may
                a channel of the ``shots`` section, which leaves with the file.
            logger: Told how the rig landed, record by record where one did not.
            channels: How the file holds each channel the rig names (``MaChannels``):
                the writer's, who placed each node; the graph's units by default.
            ends: Where the file holds a plug the rig names past its tree (a material
                map's gain): the writer's, who made what holds it (``MaRigBuilder``'s
                *ends*). None is held without it.
            ids: ``{a node's id: the one the rig's graph gives it}`` (``MaRigBuilder``'s *ids*).
            worlds: The ids of the nodes that stand for the sender's world: what hangs under
                one is told as what hangs under nothing is.
            faults: Holds a fault to the light or the part of what is said it is met at, of a
                writer that states its file again without it (``Containment.whole``).
        """
        self.faults = faults or Containment(logger, strict=True)
        self.scene, self.nodes, self.logger, self.channels = scene, nodes, logger, channels
        self._ends, self._called, self._worlds = ends, ids, set(worlds)
        self.eval = MaEval(scene)
        self._own = False  # :meth:`land`'s *own*
        self._at: Optional[float] = None  # :meth:`land`'s *at*
        self._bare: Dict[int, Tuple[List[float], List[float]]] = {}  # the scale each light's node has but for its plate, and that (:meth:`_resize`)
        #: The nodes whose scale plays, and whose light's own size would beside it: that stands still.
        self.still_plates: Set[str] = set()
        self.notices: List[str] = []  #: What did not land, each a sentence.
        #: ``{graph node id: the file's node}`` of every node the rig's records read or drive.
        self.rigged: Dict[str, MaNode] = {}
        #: The nodes of the rig no record of it stayed to set, by the ids its graph gives them:
        #: each is left to the keys the sender stated.
        self.baked: Set[str] = set()
        #: The ids of the records of the rig that were built, and stayed.
        self.built: Set[str] = set()
        #: ``{what a record took in, as its provenance words it: the nodes built of that
        #: record}``, the one that is the record first (``MaRigBuilder.nodes_of``). What
        #: a link to a constraint, a driver or a solver is wired to.
        self.stands: Dict[str, List[MaNode]] = {}
        #: What each of the sender's shots is numbered in the file.
        self.shots: Dict[int, int] = {}
        self._ids: Any = None  # the ids of the nodes the sender placed
        #: ``(its own node, none where it is on its seat's; the dome)`` of the sky made.
        self.sky: Optional[Tuple[Optional[MaNode], MaNode]] = None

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

    def _each(self, what: str, held: Mapping[str, Any], write: Callable[[str, Any], None]) -> None:
        """Have *write* put down what *held* says of each name, *what* it is: a fault in one's
        costs that one's alone (``Containment``)."""
        for name, said in held.items():
            self.faults.step((what, name), f"{what} of {name} could not be written: it is sent without", write, name, said)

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
        seen = [self.sky[1].parents[0]] if self.sky else []  # what the sky is seen from is its dome's
        for node in self._placed():
            if node.type != "transform" or self._below(node, "shape") or node.id in seen:
                continue
            if marks.get(node.id, not self._below(node)):
                self.scene.make("locator", self.scene.shape_of(node.name), node, 'setAttr -k off ".v"')

    # ------------------------------------------------------------------ what shows
    def _visibility(self, shown: Mapping[str, Any]) -> None:
        """Show and hide what *shown* names, each by the sender's name for it or as the
        file holds it (:meth:`_named`: a bone, which no sender's name tells apart)."""
        states: Dict[MaNode, Any] = {}
        for name, state in shown.items():
            nodes = self._named(name)
            if not nodes:
                self.notices.append(f"{name}: its show or hide met no node.")
            states.update((node, state) for node in nodes)
        self.show(states)

    def show(self, states: Mapping[MaNode, Any]) -> None:
        """Key each node's show and hide, held between keys (``[[frame, 1 | 0], ...]``), and
        hide the ones that are never shown (``0``), and nothing that shows: Maya hides a
        transform with all it holds, so where something under one shows, only what it draws
        itself goes, and what hangs under one switched off whole is hidden by it and says
        nothing. A mapping says more than one thing of a node, each by its keys: ``own``, its
        own switch; ``drawn``, that of what it draws alone (``0``: that is never shown, and what
        hangs under it may be); ``above``, its own (none: it has none) where it never shows
        without what holds it."""
        aside = [node for node, state in states.items() if isinstance(state, Mapping) and state.get("drawn") == 0]
        hidden = dict.fromkeys(node for node, state in states.items() if state == 0)
        held = {node for node, state in states.items() if isinstance(state, Mapping) and "above" in state}
        shows: Set[int] = set()  # what shows, and what holds it
        own = (node for node in self.scene.nodes.values() if self.scene.is_a(node, "transform") and node.type != "joint")
        going = [node for node in own if node not in hidden and node not in aside and node not in held] if states else []
        while going:
            node = going.pop()
            if node.id not in shows and node.type != "ikEffector" and not self.scene.is_a(node, "constraint"):  # which draw nothing, hung under what they drive
                shows.add(node.id)
                going += [self.scene.nodes[uid] for uid in node.parents]

        def drawing(node: MaNode, whole: bool = False) -> Iterator[MaNode]:
            """What it draws: its shapes; of none, the joints under it, each *whole* where nothing under it shows."""
            going = [(node, whole)]
            while going:
                one, whole = going.pop()
                shapes = [one] if whole else [shape for shape in self._below(one, "shape") if not shape.values.get("intermediateObject")]
                yield from shapes
                if not shapes:
                    going += [(kid, kid.id not in shows) for kid in reversed(self._below(one)) if kid.type == "joint"]

        def hide(parts: Iterable[MaNode]) -> None:
            for part in parts:
                if "visibility" not in part.sources and part.values.get("visibility") is not False:
                    self.scene.put(part, "v", False)

        def key(node: MaNode, state: Any) -> None:
            said = state if isinstance(state, Mapping) else {"own": state}
            for keys, parts in ((said.get("own") or said.get("above"), (node,)), (said.get("drawn"), drawing(node))):
                # One played by its own keys, or by a rig, has them: Maya takes one wire a plug.
                parts = [part for part in parts if "visibility" not in part.sources] if keys else ()
                if not parts:
                    continue
                curve = self.scene.make("animCurveTU", f"{node.name}_visibility", None, 'setAttr ".tan" 18', 'setAttr ".wgt" no')
                self.scene.run(curve, "ktv[]", [word for at, on in keys for word in (repr(float(at)), str(int(on)))], 2)
                self.scene.run(curve, "kot[]", ["5"] * len(keys))
                for part in parts:
                    self.scene.wire(curve, "o", part, "v")

        for node, state in states.items():
            if not isinstance(state, (int, float)):
                self.faults.step(("shown", node.id), f"What shows and hides {node.name} could not be written: it is sent without", key, node, state)
        whole = {node.id for node in hidden if node.id not in shows}
        for node in hidden:
            if not any(uid in whole for chain in self.scene.chains(node.id) for uid in chain[:-1]):
                hide(drawing(node, node.id in whole))  # what hides it and nothing under it that shows
        for node in aside:
            hide(drawing(node))

    # ------------------------------------------------------------------ lights
    def _lights(self, entries: Iterable[Mapping[str, Any]]) -> None:
        """Make each light, whole: the file is the one place a light is stated
        (:meth:`say_light`)."""

        def make(node: MaNode, entry: Mapping[str, Any]) -> None:
            try:
                shape = self._light(node, entry["light"])
            except ValueError as error:
                self.notices.append(f"{node.name}: its light was not built: {error}")
                return
            if entry.get("hidden"):
                self.scene.put(shape, "v", False)

        for entry in entries:
            for node in self.nodes.get(entry["path"][-1], ()):
                self.faults.step(("light", node.name), f"The light {node.name} could not be written: it arrives as a group", make, node, entry)

    def _light(self, node: MaNode, statement: Mapping[str, Any]) -> MaNode:
        from pythontk.core_utils.engines.lighting.light_factors import LightFactors
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.file_utils.ma_file.ma_lights import MaLights

        said = LightStatement.resolved(dict(statement))
        kind = ((statement.get("attrs") or {}).get(MaLights.HOST) or {}).get(MaLights.NODE_TYPE)
        if said["type"] not in LightFactors.lights(MaLights.HOST).get(kind, {}).get("states", ()):  # it was made another since
            kind = "spotLight" if "shaping:cone:angle" in statement else self.LIGHTS.get(said["type"])
        if kind is None:
            raise ValueError(f"Maya has no light for a {said['type']}.")
        shape = self.scene.make(kind, self.scene.shape_of(node.name), node, 'setAttr -k off ".v"')
        self.say_light(node, shape, statement)
        return shape

    def say_light(self, node: MaNode, shape: MaNode, statement: Mapping[str, Any]) -> None:
        """Set what *statement* says of the light *shape* of *node*, the size its node has
        included (``MaParts.replay`` hears it say what plays). What Maya's lights leave to
        Arnold is said by Arnold's own attributes (``MaLights.CONTROLS``), added where they are
        off what Arnold takes them for: a scene without Arnold holds them, and one with it
        renders them. What another application alone has rides the shape by its own name."""
        import numpy as np

        from pythontk.core_utils.engines.lighting.light_factors import LightFactors
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.file_utils.ma_file.ma_lights import MaLights
        from pythontk.img_utils._img_utils import ImgUtils

        said, kind = LightStatement.resolved(dict(statement)), shape.type
        plate = kind in ("areaLight", "aiAreaLight")
        attrs = statement.get("attrs") or {}
        own = {name: value for name, value in (attrs.get("maya") or {}).items() if name != MaLights.NODE_TYPE}
        others = {name: value for host, held in attrs.items() if host != "maya" for name, value in held.items()}
        color = np.asarray(said["color"], "f8")
        kelvin = float(said["colorTemperature"]) if said["enableColorTemperature"] else None
        unused = kelvin is not None and np.allclose(color, LightFactors.kelvin_color(kelvin, self._space() or MaLights.REC709), rtol=1e-3, atol=1e-3)
        if kelvin is not None and not unused:
            # Arnold's temperature takes a color's place: one that has both is their product,
            # and the temperature rides beside it.
            color = color * ImgUtils.blackbody_rgb(kelvin)
            said["enableColorTemperature"], said["colorTemperature"] = False, 6500.0
            others.update(zip(MaLights.TINTED, (True, kelvin)))
            kelvin = None
        given = LightFactors.from_statement("maya", kind, float(said["intensity"]), normalize=bool(said["normalize"]), kelvin=kelvin)
        self.scene.put(shape, "color", *((1.0, 1.0, 1.0) if unused else self._rendered(color)), kind="float3")
        self.scene.put(shape, "intensity", given.intensity)
        own = {**MaLights.written(kind), **own}
        if kind == "aiAreaLight":
            own["aiTranslator"] = MaLights.AI_AREA_SHAPES[said["type"]]
        elif said["type"] == "DiskLight":
            others[MaLights.OUTLINE] = "DISK"
        if kind == "spotLight":
            self.scene.put(shape, "ca", 2.0 * float(said["shaping:cone:angle"]))
        if said.get("treatAsPoint"):
            said["radius"] = 0.0
        for attr, (key, unsaid, by) in MaLights.CONTROLS.items():
            if key in said and not (key == "radius" and plate) and own.get(MaLights.SWITCHES.get(attr), True):  # a share a switch says is off
                value = said[key] if isinstance(unsaid, bool) else float(said[key]) * by
                if value != unsaid or self.scene.trying:
                    own.setdefault(attr, value)
        for attr, value in {**own, **others}.items():
            try:
                self.scene.give(shape, attr, value)
            except ValueError as error:
                self.notices.append(f"{node.name}.{attr}: {error}")
        if plate:
            sizes = (said["radius"],) if said["type"] == "DiskLight" else (said["width"] / 2.0, said["height"] / 2.0)
            self._size(node, [float(size) * 100.0 for size in sizes])

    # ------------------------------------------------------------------ the sky
    def _sky(self, said: Mapping[str, Any]) -> None:
        """Make the sky dome *said* tells of (``MaSky.said``, by the ``seat`` it is seen
        from), and keep it (:attr:`sky`): on the seat itself where that has its name and it is
        not turned in it, else on a node of its own, under the seat if any."""
        from pythontk.file_utils.ma_file.ma_lights import MaLights
        from pythontk.file_utils.ma_file.ma_shading import MaShading
        from pythontk.file_utils.ma_file.ma_sky import MaSky

        seat = next(iter(self._named(said["seat"])), None) if said.get("seat") else None
        node = seat if seat is not None and MaText.given(seat) == said["name"] and MaSky.is_still(said) else None
        if node is None:
            node = self.scene.make("transform", MaText.spelled(said["name"]), seat)
            if node.name != said["name"]:
                self.scene.give(node, MaText.GIVEN_NAME, said["name"])  # a name Maya folds, read back as given
        shape = self.scene.make(MaLights.DOME, f"{node.name}Shape", node, 'setAttr -k off ".v"')
        self.sky = node if node is not seat else None, shape
        if said.get("hdri"):
            image, _placed = MaShading(self.scene).image(said["hdri"], data=bool(said.get("raw")))
            self.scene.wire(image, "outColor", shape, "color")
        self.say_sky(said)
        for name, value in (said.get("attrs") or {}).items():
            try:
                self.scene.give(shape, name, value)
            except ValueError as error:
                self.notices.append(f"{said['name']}.{name}: {error}")

    def say_sky(self, said: Mapping[str, Any]) -> None:
        """Set what *said* tells of the dome made (:attr:`sky`): its level, its color, its
        turn (``MaParts.replay`` hears it say what plays)."""
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.file_utils.ma_file.ma_sky import MaSky

        node, shape = self.sky
        exposure = float(said.get("exposure") or 0.0)
        self.scene.put(shape, "intensity", float(said["strength"]) / LightStatement.level(1.0, exposure))
        if exposure:
            self.scene.put(shape, "aiExposure", exposure)
        if said.get("color") is not None:
            self.scene.put(shape, "color", *self._rendered(said["color"]), kind="float3")
        if node is not None:
            MaSky.place(self.scene, node, said)

    def _space(self) -> Optional[str]:
        """The space the file's colors are in (``MaTextScene.colors``)."""
        return MaTextScene(self.scene, self.eval).colors

    def _rendered(self, color: Sequence[float]) -> List[float]:
        """The linear Rec.709 *color* in the file's own rendering space, none of it under 0."""
        from pythontk.file_utils.ma_file.ma_lights import MaLights

        held = MaLights.convert(color, None, self._space())
        return [float(f"{max(v, 0.0):.9g}") for v in held]

    #: How far off 1, a share of it, a size may be and be the one its node has: what single precision leaves.
    AS_LARGE = 1e-5

    def _size(self, node: MaNode, sizes: Sequence[float]) -> None:
        """Scale *node* so its X and Y reach *sizes* centimeters of the world, or its X the one of them and its
        Y with it: a Maya area light is two units wide. One that does already keeps its scale. Where
        the sender measures them in the node's own space (:meth:`land`'s *own*), :meth:`_resize`."""
        if self._own:
            return self._resize(node, sizes)
        world = self.eval.world(node)
        reaches = [math.sqrt(sum(v * v for v in world[axis * 4 : axis * 4 + 3])) for axis in range(len(sizes))]
        times = [size / reach if reach else size for size, reach in zip(sizes, reaches)]
        if not self.scene.trying and all(abs(by - 1.0) <= self.AS_LARGE for by in times):
            return
        if any(f"scale{axis}" in node.sources for axis in "XY"):
            self.notices.append(f"{node.name}: its scale is keyed, so its light keeps that size.")
            return
        scales = self.eval.three(node, "scale")
        for axis, by in enumerate(times * (2 // len(times))):
            scales[axis] = scales[axis] * by if reaches[axis % len(reaches)] else by
        self._scaled(node, scales)

    def _resize(self, node: MaNode, sizes: Sequence[float]) -> None:
        """Take the X and the Y of *node*'s scale *sizes* times, or both the one of them, over what they
        are without: the keys one plays by, where such play it."""
        (bare, plate), (across, along) = self._bare.setdefault(node.id, (self.eval.three(node, "scale"), list(sizes))), (*sizes, *sizes)[:2]
        scales = [MaText.typed(bare[0] * across), MaText.typed(bare[1] * along), bare[2]]
        plays = [f"scale{axis}" for axis in "XY" if f"scale{axis}" in node.sources]
        if self.scene.trying:  # what plays its size: a node that plays its scale has no place for both
            if not plays:
                self.scene.put(node, "s", *scales, kind="double3")
            elif any(abs(now - stands) > self.AS_LARGE * stands for now, stands in zip(sizes, plate)):
                self.still_plates.add(node.name)
            return None
        if all(abs(by - 1.0) <= self.AS_LARGE for by in sizes):
            return None
        curves = {plug: self.scene.nodes[node.sources[plug][0]] for plug in plays}
        alone = all([end for ends in curve.outs.values() for end in ends] == [(node.id, plug)] for plug, curve in curves.items())
        if not alone or not all(self.eval.in_time(curve) and not self.eval.warped(curve) for curve in curves.values()):
            self.notices.append(f"{node.name}: its scale plays by more than keys of its own, so its light keeps that size.")
            return None
        for plug, by in (("scaleX", across), ("scaleY", along)):
            if plug in curves:
                MaParts(self.scene).key(curves[plug], self.eval.key_curve(curves[plug], self.eval.fps, by))
        self._scaled(node, scales)

    def _scaled(self, node: MaNode, scales: Sequence[float]) -> None:
        self.scene.put(node, "s", *scales, kind="double3")
        self.eval.forget()
        if self._below(node):
            self.notices.append(f"{node.name}: its scale sizes its light, and scales what hangs under it too.")

    # ------------------------------------------------------------------ attributes
    def _attributes(self, shots: Mapping[str, Any]) -> None:
        """Key what a person's attributes play (the channels of the ``shots`` section); a node
        that has not the attribute yet is given it."""

        def key(name: str, records: Mapping[str, Any]) -> None:
            for attr, record in records.items():
                plug, nodes = UsdLayers.spelled(attr), self._named(name)
                for node in nodes:
                    if self.scene.lacks(node, plug) and not self.eval.is_setting(node, plug[:-1]):  # a part of one says so by its own name
                        self.scene.give(node, plug, float(record.get("value") or 0.0))
                nodes = [node for node in nodes if plug in node.added]
                for node in [node for node in nodes if plug not in node.sources] if record.get("keys") else ():
                    MaParts(self.scene).play_record(node, plug, record["keys"])

        self._each("What the shots' attributes play", shots.get("channels") or {}, key)

    def _records(self, store: Type[MaRecords], sections: Mapping[str, Any]) -> None:
        """State the scene's records, as Maya's own scene holds them (``MaRecords``)."""
        ctx = store.receive_sections({name: held for name, held in sections.items() if held}, place=True)
        self.notices += ctx.notes
        self.shots = dict(ctx.remaps.get("shot_id") or {})

    def _numbers(self, section: Mapping[str, Mapping[str, Any]]) -> None:
        """Key each attribute a node has as it was keyed, one a person gave it or one of its
        type's own (an effector's ``reachTranslation``): the channels of the
        ``keys`` statement that are no transform's, by the attribute's name, a part of a
        vector or a row by its place in it (``tint[1]``; ``MaText.give_row``). First, before a rig that reads it is held to how it plays."""
        import numpy as np

        still: Dict[Tuple[str, str], None] = {}

        def key(name: str, channels: Optional[Mapping[str, Any]]) -> None:
            for channel, data in (channels or {}).items():
                if MaLanding.key_channel(channel):
                    continue
                attr, _, at = channel.partition("[")
                stated, frames = KeyCurve.from_dict(data), []
                for node in self._in_file(name) if stated.keys else ():
                    plug = self.scene.part_of(node, channel)
                    row = self.scene.row(node, plug) if plug else None
                    if at and not plug and self.scene.row(node, attr) is not None:
                        still[node.name, attr] = None
                    if row is None or plug in node.sources:
                        continue
                    times = stated.times()
                    # One frame past the last key: a curve is found by two.
                    frames = frames or np.arange(math.floor(times[0]), math.ceil(times[-1]) + 2.0).tolist()

                    def write(_at: int, held: KeyCurve, node: MaNode = node, plug: str = plug) -> bool:
                        if not MaParts.can_key(held):
                            return False  # before its attribute is wired to a curve
                        curve = self.scene.make(MaParts(self.scene).curves_as(node, plug), f"{node.name}_{plug}")
                        self.scene.wire(curve, "o", node, plug)
                        return MaParts(self.scene).key(curve, held)

                    KeyCurve.land([(0, stated)], [(0, True, frames, stated.values_at(frames))], write)

        self._each("What the attributes play", section, key)
        self.notices += [f"{name}: the keys of {attr!r} stay behind; the node has another attribute by the name of one of its parts." for name, attr in still]

    # ------------------------------------------------------------------ rig
    def _rig(self, section: Mapping[str, Any]) -> None:
        """Build the rig the sender read, each record that holds to its samples in the place
        of the keys it stands for."""
        self.eval.forget(wires=True)
        known = {node.id: name for name, held in self.nodes.items() for node in held}
        builder = MaRigBuilder(self.scene, self.eval, known, self.channels, ends=self._ends, ids=self._called)
        result = RigTransfer.apply(
            dict(section), builder, list(self._placed()), source_unit=self.SENDER_UNIT, source_up_axis=self.SENDER_UP, logger=self.logger
        )
        records = (dict(section).get("graph") or {}).get("records") or ()
        named = {node_id: builder.node(node_id) for record in records for node_id in RigRecord.from_dict(record).node_ids()}
        self.rigged = {node_id: node for node_id, node in named.items() if node is not None}
        self.baked = set(named) if result is None else set(result["baked"])
        self.built = set(result["built"] if result else ())
        for record in records:
            made = builder.nodes_of(str(record.get("id")))
            for word in (record.get("provenance") or ()) if made else ():
                self.stands.setdefault(str(word), made)

    # ------------------------------------------------------------------ units
    #: The settings that say a unit the scene is worked in.
    UNITS = ("linear_unit", "angular_unit")
    #: Each unit's whole name, as Maya states one: an inch's short one, ``in``, is a word of
    #: MEL's own, and a file that says it does not open (measured in 2025).
    WHOLE = {
        "deg": "degree", "rad": "radian",
        **{unit: next(name for name, held in MaEval.LENGTHS.items() if held == MaEval.LENGTHS[unit] and len(name) > 2) for unit in MaTextScene.LINEAR.has},
    }  # fmt: skip

    def _units(self, settings: Mapping[str, Any]) -> None:
        """Have the file open in the units *settings* say (``SceneUnit``), where they say of
        them at all. No number of it changes: Maya holds each in centimeters or radians."""
        ma = self.scene
        rows = zip(self.UNITS, ("linear", "angle"), (MaTextScene.LINEAR, MaTextScene.ANGULAR), MaTextScene.worked(ma))
        for key, kind, unit, now in rows:
            if key in settings and unit.given(settings[key]) != now:
                ma.shown[kind] = self.WHOLE[unit.given(settings[key])]
        if self.UNITS[0] in settings:
            self._keep(SceneUnit.KEPT, MaTextScene.LINEAR.rides(settings[self.UNITS[0]]))
        if settings.get("fps"):  # the file's own unit was set as it was made: the nearest there is
            word, near = MaEval.rate(settings["fps"])
            self._keep(SceneUnit.KEPT_RATE, f"{settings['fps']:.9g}" if word == ma.units["time"] and abs(near - settings["fps"]) > 1e-3 else None)

    def _keep(self, name: str, word: Optional[str]) -> None:
        """Have the file say *word* by *name*; nothing of it for None."""
        self.scene.file_info.pop(name, None)
        if word:
            self.scene.file_info[name] = word

    #: What says the size of the image, and how colors are managed, which are no units.
    IMAGE, COLORS = "image_size", "color_management"

    def _manage(self, said: Optional[Mapping[str, Any]]) -> None:
        """Have the file manage its colors as *said* (``SceneColors``), a setting Maya has none of left
        out: before any color of it is written, each being a number of the space and the view it says."""
        new = MaTextScene.managed().default
        node = self.scene.find(MaTextScene.MANAGES[0])[0]
        for name, value in (said or {}).items():
            if name in new:
                self.scene.put(node, name, value, kind="string" if isinstance(value, str) else "")

    def _image(self, said: Optional[str]) -> None:
        """Have the file render an image of the size *said* (``SceneImage``): its shape is said
        too, which Maya works out of its size only as a person sets that."""
        wide, high, pixel = SceneImage.sizes(MaTextScene.IMAGE.given(said))
        held = self.scene.find("defaultResolution")[0]
        for name, value in (("width", wide), ("height", high), ("deviceAspectRatio", wide * pixel / high)):
            if abs(self.eval.number(held, name) - value) > 1e-6:
                self.scene.put(held, name, value)
        self._keep(SceneImage.KEPT, MaTextScene.IMAGE.rides(said))

    # ------------------------------------------------------------------ keys
    def _keys(self, section: Mapping[str, Mapping[str, Any]]) -> None:
        """Put each hand-set curve back where its samples are (``KeyCurve.land``) on the
        node the file names as the section does, on the axis the file plays it on. A sender
        keys in its own axes: what hangs under a node keeps them, and what stands in its
        world (*worlds* too), in a file that stands up on another axis has the two exchanged
        (``ShotTransfer.swap_up_axis``; a joint turns from its rest, about its own)."""
        turned = self.eval.up != self.SENDER_UP

        def key(name: str, channels: Optional[Mapping[str, Any]]) -> None:
            curves = {attr: KeyCurve.from_dict(data) for attr, data in (channels or {}).items() if MaLanding.key_channel(attr)}
            for node in self._in_file(name):
                spell = ShotTransfer.swap_up_axis if turned and self._worlds.issuperset(node.parents) and node.type != "joint" else str
                families: Dict[str, List[Tuple[int, KeyCurve]]] = {}
                for attr, curve in curves.items():
                    family, axis = MaLanding.key_channel(spell(attr))
                    if curve.keys:
                        families.setdefault(family, []).append((axis, curve))
                for family, sources in families.items():
                    self._family(node, family, sources)

        self._each("The keys set by hand", section, key)

    def _family(self, node: MaNode, family: str, sources: List[Tuple[int, KeyCurve]]) -> None:
        import numpy as np

        curves: List[Any] = []  # each a curve of the file, or the plug of a channel that holds
        arrived, hand = [], {axis for axis, _curve in sources}
        times = [time for _axis, curve in sources for time in curve.times()]
        plugs = [(node, f"{family}{letter}") for letter in "XYZ"]
        # One a constraint takes only in part holds its own beneath the mix.
        plugs = [self.eval.mixed(*plug) or plug for plug in plugs]
        found = [held.sources.get(plug) or held.sources.get(family) for held, plug in plugs]
        wired = [self.scene.nodes[source[0]] if source else None for source in found]
        driven = [curve is not None and not curve.is_time_curve for curve in wired]
        # The one key a rig holds a channel by, that nothing had set, gives way to a person's.
        idle = [curve is not None and self.eval.holds(*plug) for plug, curve in zip(plugs, wired)]
        # A sampled channel is keyed from where it moves. It is read over all of them, so that where
        # it holds counts too: from there on it may move just as another of the family does.
        sampled = [axis for axis, curve in enumerate(wired) if curve is not None and not driven[axis] and not idle[axis]]
        keys = {axis: np.array([pair for _i, pair in sorted(self.eval.run(wired[axis], "keyTimeValue", 2).items())]) for axis in sampled}
        reach = [end for own in keys.values() for end in (own[0, 0], own[-1, 0])]
        for axis, (plug, curve) in enumerate(zip(plugs, wired)):
            if driven[axis] or (curve is None and any(driven) and axis not in hand):
                continue
            if curve is None or idle[axis]:
                frames = np.arange(math.floor(min(times)), math.ceil(max(times)) + 2.0)
                held = self.eval.own(*plug)  # its own number, not where a surface lays it
                played = np.full(len(frames), float(held or 0.0) / self.eval.unit(*plug))
            else:
                frames = np.arange(math.ceil(min(reach)), math.floor(max(reach)) + 1.0)
                played = np.interp(frames, *keys[axis].T)
            curves.append(curve or plug)
            arrived.append((axis, True, frames.tolist(), played.tolist()))

        landed: Dict[int, KeyCurve] = {}

        def take(index: int, stated: KeyCurve) -> bool:
            if MaParts.can_key(stated):
                landed[index] = stated
            return index in landed

        turn = self._turn(node, sources, arrived) if family == "rotate" and len(curves) == 3 else None
        if turn is None and curves:
            KeyCurve.land(sources, arrived, take)
            turn = self._told(node, landed) if family == "rotate" and len(landed) == 3 else None
        landed = landed if turn is None else {index: curve for index, curve in enumerate(turn[1]) if curve is not None}
        for index, stated in landed.items():
            curve = plug = curves[index]
            if isinstance(plug, tuple):
                curve = self.scene.make(MaParts(self.scene).curves_as(*plug), f"{node.name}_{family}{'XYZ'[arrived[index][0]]}")
                self.scene.wire(curve, "o", *plug)
            else:
                self.scene.forget(curve, MaEval.HOLDS)
            MaParts(self.scene).key(curve, stated)
            if turn is not None and turn[0]:
                self.scene.put(curve, "roti", turn[0])
            if family == "rotate" and len(sources) < 3 and self.eval.whole(node) is not None:  # told of the axes it bends about
                self.scene.give(curve, MaEval.KEYED_AXES, "".join("XYZ"[axis] for axis, _curve in sorted(sources, key=lambda source: source[0])))

    def _told(self, node: MaNode, landed: Mapping[int, KeyCurve]) -> Optional[Tuple[int, List[KeyCurve]]]:
        """:meth:`_turn` of the three angles *landed* on *node*: Maya's own quaternion curves,
        where they tell those angles on a person's keys alone (``TurnFit.told``)."""
        by = math.radians(1.0) / self.eval.unit(node, "rotateX")
        told = TurnFit.told([landed[axis].with_values_mapped(1.0 / by) for axis in range(3)], alone=self.eval.spells(node))
        return told and (told[0], [curve.with_values_mapped(by) for curve in told[1]])

    def _turn(self, node: MaNode, sources: List[Tuple[int, KeyCurve]], arrived: Sequence[Tuple[int, bool, List[float], List[float]]]) -> Optional[Tuple[int, List[KeyCurve]]]:
        """``(rotationInterpolation, the three curves)`` that turn *node* as *sources* do, the
        four numbers of a quaternion or of an axis and its angle together (:meth:`key_channel`):
        at a person's own keys, and at as few more as that takes, each marked as such. Maya's own quaternion curves
        where they play it (0: none, each angle by its own curve) and nothing sets, reads or limits one angle alone.
        Where one angle alone turns, and a number that so stays is not keyed with the rest, that one's curve (``None`` of
        the others). ``None`` where no four do, or the node as the file has it (*arrived*) does not turn with them."""
        import numpy as np

        held = dict(sources)
        said = next(([held[axis] for axis in range(first, first + 4)] for first in (3, 7) if all(first + axis in held for axis in range(4))), None)
        angled = said is None and MaEval.WHOLE in node.added  # its angles are no others' one by one
        if angled:
            said = [held[axis] for axis in range(3) if axis in held]
        if not said:
            return None
        ends = {(curve.pre_infinity, curve.post_infinity) for curve in said if len(curve.keys) > 1} or {("constant", "constant")}
        spans = {(curve.keys[0].time, curve.keys[-1].time) for curve in said if len(curve.keys) > 1}
        pre, post = next(iter(ends))
        if len(ends) > 1 or not {pre, post} <= {"constant", "cycle", "oscillate"} or pre + post != "constant" * 2 and len(spans) > 1:
            return None  # what goes on past the keys is no turn's of these
        moving = [frames for _axis, _mappable, frames, played in arrived if max(played) > min(played)] or [arrived[0][2]]
        times = [time for curve in said for time in curve.times()]
        first, last = max(min(row[0] for row in moving), math.floor(min(times))), min(max(row[-1] for row in moving), math.ceil(max(times)))
        frames = np.arange(first, last + 1.0) if last >= first else np.array(moving[0][:1])
        played = np.stack([np.interp(frames, at, values) for _axis, _mappable, at, values in arrived], -1)
        order, unit = int(self.eval.number(node, "rotateOrder")), self.eval.unit(node, "rotateX")
        ways = [self._angled(held, one) for one in range(len(MaMatrix.ORDERS))] if angled else [TurnFit.reads(said, axis_angle=7 in held)]
        theirs = TurnFit.of_angles(played * unit, order)
        turns, pair = next(((turns, pair) for turns in ways for pair in [TurnFit.between(turns(frames), theirs)] if pair is not None), (None, None))
        if pair is None:
            return None
        fit = TurnFit(turns, TurnFit.keys_of(said), order=order).past(pair)
        moves = np.ptp(played, axis=0) > 0.0
        alone = not angled and np.count_nonzero(moves) == 1 and any(len(curve.keys) == 1 for curve in said)
        way, curves = (None if self.eval.spells(node) or alone else fit.own()) or (0, fit.angles(near=np.degrees(played[0] * unit)))
        by = math.radians(1.0) / unit
        return way, [curve.with_infinity(pre, post).with_values_mapped(by) if moved or not alone else None for curve, moved in zip(curves, moves)]

    @staticmethod
    def _angled(held: Mapping[int, KeyCurve], order: int) -> Callable[[Any], Any]:
        """The turn at any frame by the angles (radians) *held* keys, by axis, in *order*, one
        it does not key at none."""
        import numpy as np

        return lambda at: TurnFit.of_angles(np.stack([held[axis].values_at(at) if axis in held else np.zeros(len(at)) for axis in range(3)], -1), order)



class MaLanding(_MaLandingInternal):
    """What a sender states beside its nodes, made part of the ``.ma`` it writes: its own
    statements (:attr:`STATEMENTS`) and what of the transfer's document the file can hold.

    Example:
        >>> MaLanding(scene, {"lamp": [node]}).land(shown={"lamp": 0})
    """

    #: What a sender states of its nodes, each a keyword of :meth:`land`: what each bare
    #: transform was, its rig, its keys set by hand, what its screen shows. The file holds
    #: each whole, so none rides the transfer's document.
    STATEMENTS = ("empties", "rig", "keys", "shown", "sky")
    #: The owner a fault in the rig as a whole is held to (``Containment.left``).
    RIG = "The rig"
    #: A ``keys`` channel is a family and one of its axes: a transform's ``translate``,
    #: ``rotate`` or ``scale`` on ``X``, ``Y`` or ``Z``, or a turn the sender keys as a
    #: ``quaternion``, or as an angle (``W``, radians) about an axis (``axisAngle``): no Maya
    #: turn has their parts, which are its own curves at their keys (:meth:`_turn`). Any other
    #: is an attribute of the node's own, by its name (``mix``, ``tint[1]``).
    KEY_FAMILIES = {"translate": "XYZ", "rotate": "XYZ", "scale": "XYZ", "quaternion": "WXYZ", "axisAngle": "WXYZ"}
    #: Where the channels of a family that turns a node count from, after the angles themselves.
    TURNS = {"rotate": 0, "quaternion": 3, "axisAngle": 7}

    @classmethod
    def key_channel(cls, channel: str) -> Optional[Tuple[str, int]]:
        """``(family, axis)`` of a ``keys`` channel, a quaternion's under ``rotate`` after a
        turn's three axes (``quaternionW`` is ``("rotate", 3)``: :attr:`TURNS`); None outside
        :attr:`KEY_FAMILIES`."""
        for family, axes in cls.KEY_FAMILIES.items():
            if channel.startswith(family) and len(channel) == len(family) + 1 and channel[-1] in axes:
                first = cls.TURNS.get(family)
                return (family, axes.index(channel[-1])) if first is None else ("rotate", first + axes.index(channel[-1]))
        return None

    def land(
        self,
        sections: Mapping[str, Any] = (),
        *,
        empties: Iterable[Mapping[str, Any]] = (),
        rig: Optional[Mapping[str, Any]] = None,
        keys: Optional[Mapping[str, Mapping[str, Any]]] = None,
        shown: Optional[Mapping[str, Any]] = None,
        sky: Optional[Mapping[str, Any]] = None,
        lit: Optional[Callable[[], None]] = None,
        own: bool = False,
        at: Optional[float] = None,
    ) -> None:
        """State what the sender says of its nodes beside them, and of its scene: all of it is
        in the file, on Maya's own nodes, with nothing left for a receiver to be told.

        Parameters:
            sections: What is said of the scene beside its nodes, in the sections' own shape
                (``HandoffManifest``): its lights, its clock and its records (its shots, its
                sounds, its emissive groups: ``MaRecords``), on the nodes Maya keeps them on.
                Its materials are the writer's, who makes each a shader.
            empties: Each bare transform's entry (``name``, the type mark it carries, how
                it is drawn): a group or a locator.
            rig: The rig (``ptk.RigTransfer``'s section), built as Maya's nodes.
            keys: The keys set by hand, ``{node: {channel: what KeyCurve.to_dict gives}}``.
            shown: ``{name: 0 or 1}``, what the sender's screen shows and hides.
            sky: The world that lights the sender's scene (``MaSky.said``), and the
                ``seat``, by its name, it is seen from.
            lit: What gives each light the rest its sender holds of it, called once they are
                made and before a rig reads them.
            own: Whether the plate of an area light is stated in its node's own space, which
                has centimeters as every node's here has, and not the world's: whatever sizes the node
                sizes it, now or as the scene plays.
            at: The frame each node was stated as it stands at, where that is not the one the file opens at.
        """
        self._own, self._at = own, at
        said, sections = HandoffManifest, dict(sections)
        lights, clock, shots, records = (sections.get(name) for name in (said.LIGHTS, said.SCENE, said.SHOTS, said.RECORDS))
        rows = (
            ("The time setup", clock, self.clock),  # first: what is worked out of the nodes is worked out where they stand
            ("What a person's attributes play", keys, self._numbers),  # a driver may read one
            ("What the shots' attributes play", shots, self._attributes),
            ("The lights", lights, self._lights),
            ("What else the lights hold", lights and lit, lambda give: give()),
            ("The sky", sky, self._sky),
            ("What each Empty is", True, lambda _always: self._empties(empties or ())),  # with none said, each by what it holds
            (self.RIG, rig, self._rig),
            ("The keys set by hand", keys, self._keys),
            ("What the screen hides", shown, self._visibility),
        )
        for what, held, write in rows:
            if held:
                self.faults.step(what, f"{what} could not be written: sent without", write, held)
        store = MaRecords.of(MaTextScene(self.scene, self.eval), self.scene.path)
        store.keep(Scope.DELIVERABLE)  # one the sender keeps as an object of its scene
        if shots or records:  # last: a shot's claim is on a curve, which is made by now
            self._records(store, {said.SHOTS: shots, said.RECORDS: records})

    def clock(self, settings: Mapping[str, Any]) -> None:
        """Set the file's time slider, the units it opens in, the size of its image and how its
        colors are managed to *settings* (``EnvUtils.scene_settings``)."""
        self._units(settings)
        if self.IMAGE in settings:
            self._image(settings[self.IMAGE])
        self._manage(settings.get(self.COLORS))
        held = {key: float(value) for key, value in settings.items() if value is not None and key not in (*self.UNITS, self.IMAGE, self.COLORS)}
        start, end = held.get("frame_start", 1.0), held.get("frame_end", 120.0)
        first, last = held.get("anim_start", start), held.get("anim_end", end)
        words = " ".join(f"{flag} {self.scene.word(value)}" for flag, value in (("-min", start), ("-max", end), ("-ast", first), ("-aet", last)))
        script = self.scene.make("script", "sceneConfigurationScriptNode")
        self.scene.put(script, "b", f"playbackOptions {words} ", kind="string")
        self.scene.put(script, "st", 6)
        now = held.get("frame_current", start)
        self.scene.put(self.scene.find("time1")[0], "o", now)
        self.scene.put(self.scene.find("time1")[0], "unw", now)
        self.eval.saved_frame = now
        self.eval.stand(now if self._at is None else self._at)

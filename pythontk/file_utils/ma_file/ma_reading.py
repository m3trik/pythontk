# !/usr/bin/python
# coding=utf-8
"""A ``.ma`` read for another application, with no Maya and nothing written in between.

:class:`MaReading` opens the file and says what an importer lands: its nodes
(``ptk.MaNodes``: places, meshes, skins, motion) and, as the transfer's document
(``ptk.HandoffManifest``), what is told of them by name: materials, lights and the sky dome's
world, rigs and shots.

The file alone says what its scene holds. A document its writer put on it (``HandoffManifest``, in
comment lines at its top) says only what no scene says of itself: where the file was taken from,
and what came along to be read and was not sent (:attr:`HandoffManifest.SOURCE`).
"""

import functools
import json
import os
from typing import Any, Callable, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Set, Tuple, Union

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph, RigNode, RigRecord
from pythontk.core_utils.engines.rig_graph.rig_verify import RigVerify
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.logging_mixin._logging_mixin import LoggingMixin
from pythontk.file_utils.ma_file.ma_bendy_bones import MaBendyBone
from pythontk.file_utils.ma_file.ma_bookmarks import MaBookmarks
from pythontk.file_utils.ma_file.ma_cameras import MaCameras
from pythontk.file_utils.ma_file.ma_clips import MaClip, MaClips
from pythontk.file_utils.ma_file.ma_deform_numbers import MaDeformNumbers
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_humanik import MaHumanIk
from pythontk.file_utils.ma_file.ma_lights import MaLights
from pythontk.file_utils.ma_file.ma_key_stash import MaKeyStash
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_many_shapes import MaManyShapes
from pythontk.file_utils.ma_file.ma_mutes import MaMutes
from pythontk.file_utils.ma_file.ma_materials import MaMaterials
from pythontk.file_utils.ma_file.ma_nodes import MaNodes, MaReplay
from pythontk.file_utils.ma_file.ma_played_steps import MaPlayedSteps
from pythontk.file_utils.ma_file.ma_records import MaRecords
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_several_curves import MaSeveralCurves
from pythontk.file_utils.ma_file.ma_shading import MaShading
from pythontk.file_utils.ma_file.ma_shape_weights import MaShapeWeights
from pythontk.file_utils.ma_file.ma_sky import MaSky
from pythontk.file_utils.ma_file.ma_still import MaStill
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread
from pythontk.file_utils.placed_nodes import AnimationLayer
from pythontk.file_utils.usd.layers import UsdLayers

Way = Tuple[int, ...]


class MaReading(LoggingMixin):
    """The scene of one ``.ma``, as an importer lands it.

    Two nodes of one name get names apart, for what is told by name finds one node, and the
    application it lands in holds each name once; :attr:`MaNodes.nodes` has the new ones.

    Example:
        >>> scene = MaReading("O:/rig.ma")
        >>> scene.nodes, scene.manifest()
    """

    #: The node types a rig's math is read from: a network of them crosses as the math it
    #: computes, and returns as nodes named after what they drive (RIG_GRAPH_SCHEMA 15.21).
    MATH: Tuple[str, ...] = (*MaRigReading.MATH, *MaRigReading.MATRICES)


    def __init__(self, path: str, *, animation: bool = True, fps: Optional[float] = None):
        """
        Parameters:
            path: The scene.
            animation: Read its motion; a scene nothing animates has none to read.
            fps: The frames a second all of it is told in, of a scene it is brought into
                that keeps its own; by default the file's (:class:`MaEval`).
        """
        self.path = os.path.abspath(str(path))
        #: What its writer says beside it.
        self.said = HandoffManifest.read(self.path)
        why = self.said.refused or ("It is damaged." if self.said.unreadable else "")
        if why:  # the scene is the file's own, which any release reads
            self.logger.warning(f"What the file's writer says beside it is left unread. {why}")
        source = {} if self.said.refused else self.said.get(HandoffManifest.SOURCE) or {}
        #: The scene it was taken from, which what it keeps relative is relative to.
        self.home = source.get("path") or self.path
        self.text = MaText.load(self.path)
        self.values = MaEval(self.text, fps)
        self.scene = MaTextScene(self.text, self.values)
        self.faults = Containment(self.logger)
        muted = MaMutes.lift(self.text, self.values)
        MaBendyBone.fold(self.text, self.values)
        still = MaStill(self.scene, self.faults)
        still.fold()
        self._dials, self._passed = still.dials, still.passed
        if animation and self._is_animated():  # before what plays is folded: a mesh rests, and what is held stands, as at that frame
            self.values.stand(self.scene.sized_at())
        steps = MaPlayedSteps(self.scene, self.faults)
        steps.fold()
        self._stood, self._followed = steps.stood, steps.follows
        many = MaManyShapes(self.scene, self.faults)
        many.part()
        several = MaSeveralCurves(self.text, self.values)
        several.fold()
        self._switched = several.switched
        #: The ways down to what came along only to be read: none of it, nor what is below, is told.
        self.unsent: Set[Way] = {self._way(path) for path in source.get("unsent") or ()} - {()}
        self.roots = [node for node in (self.text.nodes[uid] for uid in self.text.roots) if self._is_sent(node)]
        #: Each transform that was sent, by the way down to it, in order.
        self.ways: List[Way] = [way for root in self.roots for way in self._under((root.id,))]
        self.animated = animation and self._is_animated()
        self.nodes = MaNodes(
            self.values, self.roots, self.scene.span() if self.animated else None, self.unsent, MaRigReading.apparatus_types(), self.faults, many.parted
        )
        self.nodes.muted = muted if animation else []
        self._graph: Optional[Dict[str, Any]] = None
        self._rig_reader: Optional[MaRigReading] = None
        #: What the read of its lights and its world could not carry, a sentence each, as
        #: each was logged: for a reader that sends them on.
        self.notices: List[str] = []

    # ------------------------------------------------------------------ what there is
    def _is_sent(self, root: MaNode) -> bool:
        """Every node at the top but Maya's own view cameras, and what was not sent."""
        own = root.shared and any(self.text.nodes[kid].type == "camera" for kid in root.children)
        return self.text.is_a(root, "transform") and not own and (root.id,) not in self.unsent

    def _way(self, path: str) -> Way:
        """The way down to the node at *path* (its whole path, or one that tells it apart),
        as the file names it; none where it names no one node."""
        ways = self.text.ways(path)
        return tuple(ways[0]) if len(ways) == 1 else ()

    def _under(self, way: Way) -> Iterable[Way]:
        held = [way]  # no recursion: a chain may be thousands deep
        while held:
            way = held.pop()
            yield way
            kids = ((*way, kid) for kid in self.text.nodes[way[-1]].children if self.text.is_a(self.text.nodes[kid], "transform"))
            held += reversed([kid for kid in kids if kid not in self.unsent])

    def _is_animated(self) -> bool:
        """Whether anything reads the time: a clip that only waits does not."""
        waits = {node.id for node in self.text.nodes.values() if node.type == MaClips.NODE}
        if any(node.is_time_curve and any(uid not in waits for ends in node.outs.values() for uid, _plug in ends) for node in self.text.nodes.values()):
            return True
        clocks = self.scene.every("time")
        return any((self.text.row(clock, plug) or ("", ""))[1] != "message" and ends for clock in clocks for plug, ends in clock.outs.items())

    def _node(self, way: Way) -> MaNode:
        return self.text.nodes[way[-1]]

    def _path(self, way: Way) -> str:
        return "".join(f"|{self.text.nodes[uid].name}" for uid in way)

    def _name(self, way: Way) -> str:
        """What the document calls the node at *way*: its name, or where another node has
        that name too, the shortest path that tells it apart (``other|mark``), as its own
        scene names it. No node is renamed to be told."""
        return self.scene.name(self._node(way))

    def spell(self, path: Any) -> str:
        """What the document calls the node the file has at *path* (:meth:`_name`); the
        path's last name for one the file does not have."""
        way = self._way(str(path))
        return self._name(way) if way else str(path).rsplit("|", 1)[-1]

    def name_of(self, node: MaNode) -> str:
        """What the file tells *node*, any node of it, from every other by: the name a rig
        record that took the node in names it with (:meth:`taken_in`)."""
        return self.scene.name(node)

    @staticmethod
    def taken_in(record: Mapping[str, Any]) -> List[str]:
        """The nodes *record*, a record of the document's rig, took in, each as
        :meth:`name_of` names it: what the record stands for, so what a link to one of
        them follows (RIG_GRAPH_SCHEMA 15.32)."""
        return [MaRigReading.named_in(str(word)) for word in record.get("provenance") or ()]

    def unread(self) -> List[str]:
        """What only Maya can work out, and what of a material stands still where Maya moves
        it: a sentence for each way the file falls short. What only its motion says of that
        (animation layers told as one) once :meth:`nodes`' curves are read."""
        parts = (MaUnread(self.text, self.values).sentences, self._steps_stood, self._put_aside, self._held_still, self._merged, self._mutes_left, self._steps_scaled, self._dials_left, self._shown_apart, self._leaning, self._rolled, self._half_keyed)
        said = "What falls short could not all be told: the log says less than there is"
        return [line for part in parts for line in self.faults.step(("told", part.__name__), said, part) or ()]

    def _put_aside(self) -> List[str]:
        held = self.nodes.put_aside()
        return [MaUnread.told(held, "curve arrives", "curves arrive", "without the points moved by hand over what bends a curve")] if held else []

    def _steps_stood(self) -> List[str]:
        """The meshes that numbers of their history play, by more than a blend shape does."""
        unread = MaUnread(self.text, self.values)
        return [*unread.stood(self._stood), *unread.followed(self._followed)]

    def _shown_apart(self) -> List[str]:
        """The nodes whose curves switches of their own show one by one (``MaSeveralCurves.switched``)."""
        what = "all its curves at all times" if len(self._switched) == 1 else "all their curves at all times"
        return [MaUnread.told(self._switched, "object shows", "objects show", f"{what}: what shows each alone is a property of theirs here, and plays in Maya")] if self._switched else []

    def _leaning(self) -> List[str]:
        """The joints whose own keys play no bone, and those that stand otherwise: a still matrix between them
        and what they hang under does more with them than a bone's rest holds (``MaNodes.leans``)."""
        leans, name = self.nodes.leans(), lambda uid: self.nodes.nodes[uid].name
        why = "a bone rests by a move and a turn alone, where the offset parent matrix does more"
        said = (
            ({name(uid): how for uid, how in leans.items() if self.nodes.moved_by_keys(uid)}, "joint plays", "joints play", "as a key a frame"),
            ({name(uid): "skews" for uid, how in leans.items() if "skews" in how}, "joint stands", "joints stand", "unskewed"),
        )
        return [MaUnread.told(held, one, many, f"{what}: {why}") for held, one, many, what in said if held]

    def _rolled(self) -> List[str]:
        """The joints that rest at their orient alone, where they say they rest at their rotate axis with it
        (``MaEval.whole``), and what of their turn has them do so."""
        held = {node.name: why for node in self.text.nodes.values() if MaEval.WHOLE in node.added for why in [self.values.unlike(node)] if why}
        ways = "rolled by the rotate axis, and plays as in Maya: what turns it is of the axes it has there", "rolled by their rotate axes, and play as in Maya: what turns them is of the axes they have there"
        return [MaUnread.told(held, "joint lands", "joints land", ways[len(held) > 1])] if held else []

    def _half_keyed(self) -> List[str]:
        """The joints split to bend about one of their axes (``MaEval.WHOLE``) whose keys leave that one to an
        IK taken in part: Maya leaves it as that last stood it, whatever pose that was."""
        held, values = {}, self.values
        for node in (node for node in self.text.nodes.values() if MaEval.WHOLE in node.added):
            fed = {axis: values.source(node, f"rotate{axis}") for axis in "XYZ"}
            solve = values.ik_of(node) if any(fed.values()) and not all(fed.values()) else None
            if solve is not None and (values.source(solve.handle, "ikBlend") or values.number(solve.handle, "ikBlend") < 1.0):
                left = [axis for axis in solve.turns_about(node) if not fed[axis]]
                held.update({node.name: left} if left else {})
        what = "it was saved with where an IK lets go of its other axes: Maya leaves them as that last stood them"
        return [MaUnread.told(held, "joint holds the turn", "joints hold the turn", what)] if held else []

    def _mutes_left(self) -> List[str]:
        """The muted channels whose keys no node that lands has a channel for: a material's, a light's."""
        mine = {held.node.id for held in self.nodes.nodes.values()}
        left = {f"{said['node'].name}.{said['plug']}": said["curve"].name for said in self.nodes.muted if said["node"].id not in mine or self.nodes._channel_of(said["node"], said["plug"]) is None}
        return [MaUnread.told(left, "channel lands", "channels land", "without its muted keys")] if left else []

    def _dials_left(self) -> List[str]:
        """The settings a person turns on a node no other app has, which what they move stands by; and
        those that only passed on what feeds them, which what they move goes by itself."""
        out, dials = [], dict(self._dials)
        for node in self.text.nodes.values():  # a character's solver is made again by the numbers it held
            if node.type in MaHumanIk.OWN_BY_RECORD:
                dials.update((f"{node.name}.{plug}", "keyed") for plug in node.sources for curve in (self.values.keyed(node, plug),) if curve is not None and any(self.values.moves(curve)))
        if dials:
            out.append(MaUnread.told(dials, "setting stays", "settings stay", "at its number: the node it is on is Maya's alone" if len(dials) == 1 else "at their numbers: the nodes they are on are Maya's alone"))
        if self._passed:
            out.append(MaUnread.told(self._passed, "setting is", "settings are", "passed by, for what drives it: the node it is on is Maya's alone" if len(self._passed) == 1 else "passed by, for what drives them: the nodes they are on are Maya's alone"))
        return out

    def _merged(self) -> List[str]:
        """What plays as one, a key a frame, where Maya has it in animation layers: a channel they mix as no
        other app does, and each of what has none here, a light, a camera and a material; and the layers
        that so play nothing here, but one that holds another that does."""
        layers = self.nodes.anim_layers.held
        if not layers or not self.animated:
            return []
        held, blends = dict(self.nodes.merged), MaLayers.NODES
        for shape, node in self._unlayered():
            plugs = [plug for plug, (uid, _out) in node.sources.items() if self.text.nodes[uid].type in blends]
            if plugs:
                held.setdefault(shape, []).extend(plugs)
        out = [MaUnread.told(held, "object plays", "objects play", "as one what several animation layers give a channel")] if held else []
        left, played = {}, self.nodes.layers_played
        holds = {self.nodes.anim_layers.holder(self.text.nodes[uid]) for uid, layer in layers.items() if layer is not None and layer.name in played}
        for layer in (self.text.nodes[uid] for uid in layers):
            if MaText.given(layer) not in played and layer not in holds:
                ends = [end for plug, end in layer.sources.items() if plug.startswith("dagSetMembers")]
                left[MaText.given(layer)] = [f"{self.text.nodes[uid].name}.{plug}" for uid, plug in ends] or "nothing"
        if left:
            what = f"behind: what is in {'it' if len(left) == 1 else 'them'} plays here with no animation layer"
            out.append(MaUnread.told(left, "layer stays", "layers stay", what))
        return out

    def _unlayered(self) -> Iterator[Tuple[str, MaNode]]:
        """``(what a person calls it, a node of it)`` of each light, camera and material of the scene."""
        shading = MaMaterials(self.scene, self.home)
        for node in self.text.nodes.values():
            if node.parents and (node.type in ("camera", *MaLights.ARNOLD) or self.text.is_a(node, "light")):
                yield MaText.given(self.text.nodes[node.parents[0]]), node
        for uid in dict.fromkeys(uid for held in self.nodes.nodes.values() for uid in held.material_ids):
            yield from ((MaText.given(self.text.nodes[uid]), node) for node in shading.network(self.text.nodes[uid]))

    def _steps_scaled(self) -> List[str]:
        """The blend shapes whose envelope or group plays over a target with in-betweens: their
        weight is told times it, and a shape on the way stands at its own place along that."""
        held = {
            blend.name: plug
            for at, (blend, _weight) in self.nodes.targets.items()
            for plug in self.nodes.scaled_by.get(at, ())
            if len(self.nodes.steps_at(at)) > 1
        }
        return [MaUnread.told(held, "deformer plays", "deformers play", "near Maya's from one in-between to the next")] if held else []

    def _held_still(self) -> List[str]:
        shading = MaMaterials(self.scene, self.home)
        shaders = dict.fromkeys(uid for held in self.nodes.nodes.values() for uid in held.material_ids) if self.animated else ()
        held = {shader.name: plugs for shader in map(self.text.nodes.get, shaders) for plugs in [shading.held_still(shader)] if plugs}
        return [MaUnread.told(held, "material holds", "materials hold", "still what Maya moves of the maps")] if held else []

    # ------------------------------------------------------------------ the document
    def manifest(self, *, lights: bool = True, materials: bool = True, records: bool = True) -> Any:
        """What a receiver lands beside the nodes it makes of the file, in the sections of the
        transfer's document (a ``ptk.HandoffManifest``'s), each read of the file whoever wrote
        it. What the file states of each node (``ptk.MaNodes``), its rig and its apparatus
        (:meth:`apparatus`) and its sky dome (:meth:`world`) are read where they are needed.

        Parameters:
            lights: Its lights.
            materials: Its materials.
            records: Its shots, emissive groups and sounds.

        A material is called by its shader's own name, which no other node of the file has: the
        name it was given (``MaText.given``) two may share.
        """
        said = HandoffManifest
        rows = [
            ((said.SCENE,), True, "The time setup", self.clock),
            ((said.LIGHTS,), lights, "Lights", self.lights),
            ((said.SHOTS, said.RECORDS), records, "Scene records", self.records),
            ((said.MATERIALS, said.SCENE_MATERIALS), materials, "Materials", self.materials),
        ]
        sections: Dict[str, Any] = {}
        for names, wanted, what, read in rows:
            if wanted:
                found = self._read(what, read)
                sections.update(found if len(names) > 1 else {names[0]: found})
        return said.build(**{said.VERSION_KEY: said.VERSION}, **{name: held for name, held in sections.items() if held})

    def _read(self, what: str, section: Any) -> Any:
        """What *section* finds; nothing, and a warning, where it fails (``Containment``)."""
        return self.faults.step(what, f"{what} could not be read: it arrives without", section) or {}

    def clock(self) -> Dict[str, float]:
        """The time setup (``MaTextScene.time_setup``; ``MaFile.clock`` reads the same of a
        file's lines alone)."""
        return self.scene.time_setup()

    def parked(self) -> Dict[str, Any]:
        """The keys a person parked beside what plays (``MaKeyStash``), each clip by the take
        it lands as (``MaNodes.parked``). One's keys that are no transform's stay behind,
        said."""
        told: List[str] = []
        clips = MaKeyStash.read(self.scene, self.home, told)
        mine, left = {held.node.id for held in self.nodes.nodes.values()}, {}
        for clip in clips:
            kept = [said for said in clip.curves if said["node"].id in mine and self.nodes._channel_of(said["node"], said["plug"]) is not None]
            left.update((f"{said['node'].name}.{said['plug']}", None) for said in clip.curves if said not in kept)
            clip.curves = kept
        if left:
            told.append(f"Key Stash: parked keys of what is no transform's own stay behind: {', '.join(left)}.")
        self._said(told)
        return {f"{MaKeyStash.CURVES}{clip.clip_id}": clip for clip in clips if clip.curves}

    def slots(self) -> Dict[str, str]:
        """``{a node by its :meth:`name_of`: the slot another app gave it plays}`` (``MaClips.SLOT``)."""
        held = {self.name_of(placed.node): placed.node.values.get(MaClips.SLOT) for placed in self.nodes.nodes.values() if MaClips.SLOT in placed.node.added}
        return {name: slot for name, slot in held.items() if isinstance(slot, str) and len(slot) > 2}

    def tracks(self) -> Dict[Tuple[str, bool], List[Dict[str, Any]]]:
        """``{(a node by its :meth:`name_of`, whether it is the shapes of its mesh): the NLA
        tracks another app gave it}`` (``MaClips.TRACKS``)."""
        out: Dict[Tuple[str, bool], List[Dict[str, Any]]] = {}
        for node in [node for node in self.text.nodes.values() if MaClips.TRACKS in node.added]:
            mesh = self._shapes_of.get(node.id)
            try:
                rows = json.loads(node.values.get(MaClips.TRACKS) or "[]")
                out[self.name_of(mesh or node), mesh is not None] = [{**row, "strips": [dict(strip) for strip in row.get("strips", ())]} for row in rows]
            except (AttributeError, TypeError, ValueError):  # edited by hand since
                self._said([f"{node.name}: its {MaClips.TRACKS} is no list of tracks, and is left out."])
        return out

    def played(self) -> Dict[Tuple[str, bool], Tuple[Union[float, str], Dict[int, bool]]]:
        """``{(a node by its :meth:`name_of`, whether it is the shapes of its mesh): (how far, in
        degrees, it turns at most from where a mean of its clips' angles would, which clips give it
        that)}`` of each the Time Editor moves (``MaTimeEditor.gives``). Of one tracks of clips alone
        do not play, why in place of how far: nothing where :meth:`unread` says it."""
        editor, nodes, out = self.values.editor, self.nodes, {}
        moved = {uid for clip in editor.plays for uid, _plug in clip.gives}

        def told(node: MaNode, apart: bool, mode: str = "") -> Tuple[Union[float, str], Dict[int, bool]]:
            far: Union[float, str] = "more than clips moves it"
            if any(editor.why(editor.among((uid, plug))) for clip in editor.plays for uid, plug in clip.gives if uid == node.id):
                far = ""
            elif not apart and editor.alone(node):
                far = editor.bends(node, mode == "QUATERNION")
            return far, editor.gives(node)

        for uid, held in nodes.nodes.items():
            if held.node.id in moved:
                out[self.name_of(held.node), False] = told(held.node, held.composed or uid in nodes.solved, nodes.turn_mode(uid) or "")
        for uid in moved & self._shapes_of.keys() if moved else ():
            out[self.name_of(self._shapes_of[uid]), True] = told(self.text.nodes[uid], False)
        return out

    @functools.cached_property
    def _shapes_of(self) -> Dict[int, MaNode]:
        """``{the id of a ``blendShape``: the mesh, or the lattice, it shapes}``."""
        if not any(node.type == "blendShape" for node in self.text.nodes.values()):
            return {}
        drawn = [(uid, held.node) for uid, held in self.nodes.nodes.items() if held.shaped]
        return {step.id: node for uid, node in drawn for step in self.nodes.mesh(uid).deforms if step.type == "blendShape"}

    def clips(self) -> Dict[str, Tuple[MaClip, Dict[Tuple[str, bool, Optional[AnimationLayer]], int]]]:
        """The clips the scene keeps by name (``MaClips``), each by the take that what waits of
        it is beside what plays (``MaNodes.clips``), with how many curves of it play what:
        ``(a node by its :meth:`name_of`, whether it is the shapes of its mesh, the layer)``.
        Keys of what no other app keys here stay behind, said."""
        told: List[str] = []
        nodes, out, left = self.nodes, {}, {}
        clips = MaClips.read(self.values, {row["curve"].id for row in nodes.muted}, told)
        mine = {held.node.id for held in nodes.nodes.values()}
        meshes = self._shapes_of if any(row["node"].type == "blendShape" for clip in clips for row in clip.curves) else {}
        layers = {None: None, **{uid: layer for uid, layer in nodes.anim_layers.held.items() if layer is not None}}
        nodes.clips = {}
        for at, clip in enumerate(clips):
            plays, waits = {}, []
            for row in clip.curves:
                node, keyed = row["node"], isinstance(row["curve"], MaNode)
                lands = node.id in meshes or node.id in mine
                if "plays" in row:
                    if lands and row["plays"] in layers:
                        channel = self.name_of(meshes.get(node.id, node)), node.id in meshes, layers[row["plays"]]
                        plays[channel] = plays.get(channel, 0) + 1
                elif lands and (node.id in meshes or nodes._channel_of(node, row["plug"]) is not None):
                    waits.append(row)
                elif keyed:
                    left[f"{node.name}.{row['plug']}"] = clip.name
            take = f"{MaClips.NODE}{at}"
            if plays or waits:
                out[take] = clip, plays
            if waits:
                nodes.clips[take] = MaClip(clip.name, waits, clip.span, clip.placed, clip.source)
        if left:
            told.append(MaUnread.told(left, "channel stays", "channels stay", "behind, of a clip that does not play"))
        self._said(told)
        return out

    def lights(self) -> List[Dict[str, Any]]:
        """Each light, stated in UsdLux's terms, with the way it looks."""
        reads = MaLights(self.scene, self.scene.colors, whole=True)
        way_of = {way[-1]: way for way in reversed(self.ways)}
        pairs, notices = reads.read(self._sent_nodes())
        self._said(notices)
        shape_of = {node.id: shape for node, shape in reads.shapes([node for node, _held in pairs])}
        out = []
        for node, statement in pairs:
            path = [self.text.nodes[uid].name for uid in way_of[node.id]]
            shape = shape_of.get(node.id, node)
            out.append(LightTransfer.entry(path, self._added(shape, statement), hidden=not reads.contributes(shape)))
        return out

    def _added(self, shape: MaNode, statement: Dict[str, Any]) -> Dict[str, Any]:
        """A light's *statement*, with what its *shape* was given beyond Maya's and Arnold's
        attributes: another application's own settings by their names, and a person's
        (``attrs["blender"]``). A temperature among them is in its color, and is taken out
        (``MaLights.TINTED``)."""
        mayas = {*self.text.types.rows(shape.type), *MaLights.CONTROLS}
        given = ((name, value) for name, value in self.nodes.noted(shape, shape.added).items() if name not in mayas)
        own = {MaNodes.own_label(name, self.text.about(shape, name).get("label") or "", "light"): value for name, value in given}
        on, kelvin = (own.pop(name, None) for name in MaLights.TINTED)
        if on and kelvin:
            from pythontk.img_utils._img_utils import ImgUtils

            tint = ImgUtils.blackbody_rgb(float(kelvin))
            statement["color"] = [float(c / t) if t else 1.0 for c, t in zip(statement["color"], tint)]
            statement.update(enableColorTemperature=True, colorTemperature=float(kelvin))
        if statement["type"] == "DiskLight":  # its outline is its type
            own.pop(MaLights.OUTLINE, None)
        if own:
            statement.setdefault("attrs", {})["blender"] = own
        return statement

    def replays(self, lights: bool = True, materials: bool = True) -> Dict[str, Dict[Any, MaReplay]]:
        """What :meth:`lights` and :meth:`materials` state otherwise as the scene plays,
        by the section and what it calls each: a light by the way to it (its entry's
        ``path``), a material by its shader's name (``MaterialReading.playing``)."""
        if not self.animated:
            return {}
        rules: Dict[Any, Any] = {}
        reads = MaLights(self.scene, self.scene.colors, whole=True)
        way_of = {way[-1]: way for way in reversed(self.ways)}
        for node, shape in reads.shapes(self._sent_nodes()) if lights else ():
            reads.settle(shape)

            def light(node: MaNode = node, shape: MaNode = shape) -> Any:
                return next((self._added(shape, statement) for _node, statement in reads.read([node])[0]), None)

            path = tuple(self.text.nodes[uid].name for uid in way_of[node.id])
            rules[HandoffManifest.LIGHTS, path] = ([shape], light)
        shading = MaMaterials(self.scene, self.home)
        for uid in dict.fromkeys(uid for held in self.nodes.nodes.values() for uid in held.material_ids) if materials else ():
            shader = self.text.nodes[uid]
            rules[HandoffManifest.MATERIALS, shader.name] = (shading.players(shader), lambda shader=shader: MaterialReading.playing(shading.reading(shader)))
        out: Dict[str, Dict[Any, MaReplay]] = {}
        for (section, what), replay in self.nodes.replays(rules).items():
            out.setdefault(section, {})[what] = replay
        return out

    def world(self) -> Dict[str, Any]:
        """The sky dome, as the world it lights (``MaLights.dome``), its image found as a
        material's is; nothing where none is, or none can be stated (said), or it cannot be
        read (a warning)."""
        return self._read("The sky dome", self._world)

    def _world(self) -> Dict[str, Any]:
        reads = MaLights(self.scene, self.scene.colors)
        world, image = reads.dome(self._sent_nodes())
        notices = list(reads.notices)
        if world is not None and image is not None:
            path = MaMaterials(self.scene, self.home).file(image)
            if path and os.path.isfile(path):
                world["hdri"] = path
                if str(self.scene.get(image, "colorSpace")) == "Raw":
                    world["raw"] = True  # its numbers are taken as they are, not as a color
            else:
                notices.append(f"The sky dome {world['name']} reads {path or 'no image'}, which is not there; it lights no world.")
                world = None
        self._said(notices)
        return world or {}

    def cameras(self) -> List[MaNode]:
        """The camera objects the file renders (*Renderable*), but Maya's own views."""
        shapes = {shape.id: shape for node in self._sent_nodes() for shape in self.scene.below(node, "camera")}
        return [self.text.nodes[shape.parents[0]] for shape in shapes.values() if self.values.number(shape, "renderable", 1.0)]

    def bookmarks(self) -> List[Dict[str, Any]]:
        """The Time Slider bookmarks of the file (``MaBookmarks.read``)."""
        return MaBookmarks.read(self.text, self.values)

    def sky(self) -> Optional[MaSky]:
        """The sky dome that lights the scene, as the world a receiver lights its own with
        (:class:`MaSky`), and what plays it; ``None`` where none does, or none can be stated
        (said: its node lands as a bare one). A dome that is alone is no node of
        :attr:`nodes` from here on: it is that world."""
        return self._read("The sky dome", self._sky) or None

    def _sky(self) -> Optional[MaSky]:
        world = self._world()
        if not world:
            return None
        if world.pop("hidden", False):
            self._said([f"The sky dome {world['name']} lights nothing: its node lands, and no world."])
            return None
        reads = MaLights(self.scene, self.scene.colors, whole=True)
        node, shape = next(pair for pair in reads.shapes(self._sent_nodes()) if pair[1].type == MaLights.DOME and reads.contributes(pair[1]))
        world["name"] = MaText.given(node)
        sky = MaSky.read(self.nodes, node, shape, world)
        still = "angle" not in sky.said

        def now() -> Dict[str, Any]:
            said = {name: value for name, value in reads.dome([node])[0].items() if name in ("strength", "exposure", "color")}
            return said if still else {**said, **sky.turn_of(self.values, node, True)}

        if self.animated:
            sky = sky._replace(replay=self.nodes.replays({"sky": ([shape, node] if sky.alone else [shape], now)}).get("sky"))
        if sky.alone:
            self.nodes.leave(node)
        return sky

    def _sent_nodes(self) -> List[MaNode]:
        return [self.text.nodes[uid] for uid in dict.fromkeys(way[-1] for way in self.ways)]

    def _said(self, notices: Iterable[str]) -> None:
        """Say each of *notices* not said yet: a read asked for again says nothing again."""
        for notice in notices:
            if notice not in self.notices:
                self.logger.warning(notice)
                self.notices.append(notice)

    def materials(self) -> Dict[str, Any]:
        """The materials the nodes wear, and the names of them all.
        Maya's default shader as Maya makes it is none (``MaShading.as_maya_makes``): the
        other app's own default."""
        own = {uid: not MaShading.as_maya_makes(self.text, self.text.nodes[uid]) for held in self.nodes.nodes.values() for uid in held.material_ids}
        worn = {
            self.spell(held.path): [self.text.nodes[uid] for uid in held.material_ids if own[uid]]
            for held in self.nodes.nodes.values()
            if any(own[uid] for uid in held.material_ids)
        }
        entries, names = MaMaterials(self.scene, self.home).sections(worn, self.faults)
        return {HandoffManifest.MATERIALS: entries, HandoffManifest.SCENE_MATERIALS: names} if entries else {}

    def records(self) -> Dict[str, Any]:
        """The scene's shots, emissive groups and sounds."""
        worn = {held.path: {self.text.nodes[uid].name for uid in held.material_ids} for held in self.nodes.nodes.values() if held.material_ids}
        store = MaRecords.of(self.scene, self.home, worn)
        return store.transfer_sections(self.spell, [self._path(way) for way in self.ways])

    # ------------------------------------------------------------------ rigs
    def graph(self) -> Dict[str, Any]:
        """The scene's rig (``ptk.RigGraph``'s document)."""
        if self._graph is None:
            self._graph = self._rig_reading().graph()
        return self._graph

    def _rig_reading(self) -> MaRigReading:
        """The reader of the scene's rig, told what of the scene lies past its tree: the
        one reader, made once, of the graph, the section to build and the apparatus."""
        if self._rig_reader is None:
            ends = self._past_the_tree()
            self._rig_reader = MaRigReading(self.scene, ends, self._bound, self.nodes.crosses, self._origin, self._scaled(), self.logger)
        return self._rig_reader

    def _origin(self, node: Any) -> Optional[List[float]]:
        """The point of *node*, in its own frame, that the landing stands it by
        (``MaNodes.origin``); ``None`` for one it stands where its matrix does."""
        uid = self.nodes.of_node.get(node.id)
        found = self.nodes.origin(uid) if uid is not None else None
        return None if found is None else [float(v) for v in found[0]]

    def _bound(self, node: Any) -> Optional[List[float]]:
        """Where *node* stood when it was bound (``MaNodes.binds``: a skin's bind pose, a
        character's stance), as ``scene.world`` gives a world; ``None`` where nothing bound
        it: the rest the landing stands a joint at, which the rig counts its moves from."""
        held = self.nodes.binds.get(self.nodes.of_node.get(node.id, -1))
        return None if held is None else [float(v) for v in held.T.reshape(16)]

    def _past_the_tree(self) -> Dict[Tuple[str, str], List[Tuple[Any, str, float, float]]]:
        """The plugs past the scene's tree a rig may set (``MaRigReading``'s ``ends``):
        the gain of each map of each material worn (``MaMaterials.gains``), and each number
        that lays one and each of its shader's own a rig works out (``MaMaterials.driven``),
        as the plugs ``<channel>.gain``, ``<channel>.uv.offset.x`` and ``<value>.value`` of a
        node of kind ``material``, which stands nowhere. A material's id is ``/<its name>``,
        numbered where that is a node's of the graph (a node at the top, an expression) or
        another material's: a name is spelled for an id (``ns:a`` and ``ns_a`` alike). And
        each number of a light's or a camera's own (``MaLights.stated``, ``MaCameras``), as
        the plug ``stated.<word>`` of the transform that draws it, and each weight of a mesh's
        blend shapes (:meth:`_weights`) as one of the transform that draws the mesh: by the
        weight, or where that stands still by what plays how much of it is given; so is each
        number of what else deforms it (``MaNodes.numbers``)."""
        materials = MaMaterials(self.scene, self.home)
        shaders = {uid: self.text.nodes[uid] for held in self.nodes.nodes.values() for uid in held.material_ids}
        tops = (self.text.nodes[uid] for uid in self.text.roots)
        taken = {UsdLayers.spelled(node.name) for node in (*tops, *self.scene.every("expression"))}
        ends: Dict[Tuple[str, str], List[Tuple[Any, str, float, float]]] = {
            (self.scene.name(shape), attr): [(None, f"{RigNode.STATED}.{word}", scale, 0.0)]
            for shape, held in self._own_numbers()
            for attr, (word, scale) in held.items()
        }
        for (blend, attr), drawn in self._weights().items():
            ends[self.scene.name(blend), attr] = [(node, channel, 1.0, 0.0) for node, channel in drawn]
            plays, weight = self._scales(blend, attr), self.values.number(blend, attr)
            if plays and weight and self.values.source(blend, attr) is None:
                ends.setdefault((self.scene.name(blend), plays[0]), []).extend((node, channel, weight, 0.0) for node, channel in drawn)
        for uid, held in self.nodes.nodes.items():
            for channel, (step, attr) in (self._told(held.node, "bends", self.nodes.numbers, uid) if held.shaped or self.nodes.bent(uid) else {}).items():
                ends.setdefault((self.scene.name(step), attr), []).append((held.node, channel, 1.0, 0.0))
        ids: Set[str] = set()
        for shader in shaders.values():
            gains = self._told(shader, "gains", materials.gains, shader)
            plugs = {f"{channel}.{RigNode.GAIN}": (*held, 1.0, 0.0) for channel, held in gains.items()}
            plugs.update(self._told(shader, "driven", materials.driven, shader))
            if not plugs:
                continue
            base = node_id = UsdLayers.spelled(shader.name)
            count = 0
            while node_id in taken or node_id in ids:
                count += 1
                node_id = f"{base}_{count}"
            ids.add(node_id)
            said = f"The material {shader.name} could not be read: it arrives plain"
            rest = self.faults.step(("material", shader.id), said, self._weighed, materials, shader, plugs) or {}
            entry = {"id": f"/{node_id}", "path": shader.name, "kind": RigNode.MATERIAL, **rest}
            for channel, (name, attr, *unit) in plugs.items():
                ends.setdefault((name, attr), []).append((entry, channel, *unit))
        return ends

    def _told(self, node: MaNode, what: str, read: Callable[..., Dict[Any, Any]], *given: Any) -> Dict[Any, Any]:
        """*what* of *node* a rig may drive, as *read* tells it of *given*: a fault in it costs
        that alone (``Containment``), and never the rig."""
        return self.faults.step((what, node.id), f"What a rig drives of {node.name} could not be read: it stands still", read, *given) or {}

    def _own_numbers(self) -> Iterator[Tuple[MaNode, Dict[str, Tuple[str, float]]]]:
        """``(its shape, {an attribute: (its word, what its number is times there)})`` of each
        light and camera of the scene something is wired into."""
        lights, nodes = MaLights(self.scene, self.scene.colors, whole=True), self._sent_nodes()
        for node, shape in lights.shapes(nodes):
            if shape.sources and shape.type != MaLights.DOME:
                yield shape, self._told(shape, "stated", lights.stated, node, shape)
        for shape in (shape for node in nodes for shape in self.scene.below(node, "camera") if shape.sources):
            yield shape, self._told(shape, "stated", MaCameras.stated, self.scene, shape)

    def _scales(self, blend: MaNode, attr: str) -> List[str]:
        """Each plug of *blend* that plays how much its weight *attr* gives (``MaNodes.scaled_by``)."""
        return next((self.nodes.scaled_by.get(at) or [] for at, held in self.nodes.targets.items() if held == (blend, attr)), [])

    def _scaled(self) -> Dict[Tuple[str, str], List[str]]:
        """``{(a blend shape's name, a weight's channel): each plug of it whose number is one of
        the weight's factors}``, of the weights that have any."""
        weights = ((self.scene.name(blend), self._scales(blend, attr), drawn) for (blend, attr), drawn in self._weights().items())
        return {(name, channel): plays for name, plays, drawn in weights if plays for _node, channel in drawn}

    def _weights(self) -> Dict[Tuple[MaNode, str], List[Tuple[MaNode, str]]]:
        """``{(a blend shape, the plug of a weight of its): [(the transform that draws the mesh
        it moves, its channel there)]}`` (``MaShapeWeights.plug``): one mesh's of a mesh placed
        twice, each mesh's of a blend shape that moves two."""
        out: Dict[Tuple[MaNode, str], List[Tuple[MaNode, str]]] = {}
        drawn = {(held.shape or held.curves[0]).id: uid for uid, held in reversed(self.nodes.nodes.items()) if held.shaped or self.nodes.bent(uid)} if self.scene.every("blendShape") else {}
        for uid in sorted(drawn.values()):
            for word, at in self._told(self.nodes.nodes[uid].node, "weights", self.nodes.weights, uid).items():
                out.setdefault(self.nodes.targets[at], []).append((self.nodes.nodes[uid].node, MaShapeWeights.plug(word)))
        return out

    @staticmethod
    def _weighed(materials: MaMaterials, shader: MaNode, plugs: Iterable[str]) -> Dict[str, Any]:
        """What the graph's node of the material *shader* rests at (``rest``): the color of each
        weight a rig sets of it (*plugs*), by which a shader with no input for the weight
        shows it (``MaterialWalk.WEIGHED``). Nothing where it sets none."""
        colors = [color for weight, color in MaterialWalk.WEIGHED.items() if f"{weight}.{RigNode.VALUE}" in plugs]
        props = (materials.reading(shader).get("props") or {}) if colors else {}
        rest = {color: props[color] for color in colors if color in props}
        return {"rest": rest} if rest else {}

    def rigs(self, carried: bool = False) -> List[FrozenSet[str]]:
        """Each rig apart: the paths of the nodes its records read or drive
        (``RigRecord.node_ids``), records that share a node one rig, whatever travels of
        it. A node any record reads for its shape (``RigRecord.shape_ids``, a spline's
        path) is geometry, and no part.

        Parameters:
            carried: Only the rigs that read a node's own channel while they move what
                it hangs under (``RigGraph.carried_reads``): the ones an app that places
                an object whole can hold only as one rig's parts (an armature's bones,
                and what the armature stands for: the node that holds them all). Every
                other rig's nodes land as the kind each is.
        """
        graph = self.graph()
        paths = {node["id"]: node.get("path", "") for node in graph.get("nodes", [])}
        records = [RigRecord.from_dict(record) for record in graph.get("records", [])]
        shaped = {node_id for record in records for node_id in record.shape_ids()}
        found: List[Set[str]] = []
        for record in records:
            parts = {paths[node_id] for node_id in record.node_ids() if paths.get(node_id) and node_id not in shaped}
            met = [rig for rig in found if rig & parts]
            for rig in met:
                parts |= rig
                found.remove(rig)
            if parts:
                found.append(parts)
        if carried:
            held = {paths.get(node_id) for node_id in RigGraph.from_dict(graph).carried_reads()}
            found = [rig for rig in found if rig & held]
        return [frozenset(rig) for rig in found]

    def rigged(self) -> Set[str]:
        """The paths of the nodes every rig's records read or drive (:meth:`rigs`)."""
        return set().union(*self.rigs())

    def apparatus(self, rig_mode: str = "rig") -> Tuple[Dict[str, Any], Dict[str, str]]:
        """The rig to build (:meth:`rig`) and the apparatus to remove (:meth:`machinery`), as
        *rig_mode* asks (``ptk.RIG_MODES``): the rig where it is rebuilt, the apparatus
        wherever the rig does not travel raw. Each is nothing, and a warning, where it
        cannot be read: the rest still arrives. A node of its own under what no record of the
        rig builds (a joint with keys under a solve, that solve's handle, a node its offset
        parent matrix moves) is told by what that plays (``MaNodes.play_solves``), but for a
        handle that goes with the apparatus. What a record does play stands there, unworked
        (``MaNodes.standing``), for whoever builds the rig to ask for where it does not."""
        rig = self._read("The rig", self.rig) if rig_mode == "rig" else {}
        self.nodes.alone = rig_mode != "rig"
        graph = RigGraph.from_dict(rig.get("graph") or {})
        paths = {node.id: node.path for node in graph.nodes}
        rebuilt = [record for record in graph.records if record.op != "opaque"]
        led = {paths.get(node_id) for record in rebuilt for node_id in record.target_ids()}
        stacked = {paths.get(record.target["id"]) for record in rebuilt if record.op in ("matrix", "stack") and record.target.get("channels") == ["offset_parent"]}
        read = {paths.get(node_id) for record in graph.records if record.op in ("ik", "spline_ik") for node_id in record.source_ids()}
        machinery = (
            self._read("The rig's apparatus", lambda: self.machinery(rebuilt=rig_mode == "rig")) if rig_mode != "raw" else {}
        )
        self.nodes.rigged = self._rig_reading().plays(rig["graph"]) if rig else None  # what stands until its record falls
        self.nodes.curves()
        alone = [
            held.uid
            for held in map(self.nodes.nodes.get, self.nodes.solved)
            if held.path not in (stacked if held.stacked else led)
            and not (held.node.type == "ikHandle" and (held.path in read or held.path in machinery))  # one that goes needs no keys
        ]
        self.nodes.play_solves(alone)
        return rig, machinery

    def rig(self) -> Dict[str, Any]:
        """The rig to build, with where it stands along the range, and along what is keyed, to
        hold it against (``RigVerify.frames``)."""
        graph = self.graph()
        if not graph["records"]:
            return {}
        self._said(self._numbers_keyed(graph))
        held, keyed = self.scene.playback(), self.values.keyed_range
        frames = RigVerify.frames(held["ast"], held["aet"], *([keyed] if keyed else ())) if self.animated else [self.values.stands_at]
        self._said(self._rig_reading().notices)
        return self._rig_reading().section(frames, graph)

    def _numbers_keyed(self, graph: Mapping[str, Any]) -> List[str]:
        """The meshes a number of whose deformer is worked out here by what no record of *graph*
        says: it plays by a key on each frame."""
        paths, still = {node["id"]: node.get("path", "") for node in graph["nodes"]}, MaUnread(self.text, self.values).numbers()
        held: Dict[str, List[str]] = {}
        for record in graph["records"] if self.animated else ():
            node_id, channel = RigGraph.split_plug(record["target"]) if record["op"] == "opaque" and isinstance(record["target"], str) else ("", "")
            name = paths.get(node_id, "").rpartition("|")[2]
            if MaDeformNumbers.said(channel) and name not in still:
                held.setdefault(name, []).append(MaDeformNumbers.said(channel).replace(":", "."))
        return [MaUnread.told(held, "mesh plays", "meshes play", "a number of what deforms it by a key on each frame, for its rig sets it as none here can")] if held else []

    def machinery(self, rebuilt: bool = False) -> Dict[str, str]:
        """``{path: kind}`` of what a rig is worked with and its baked motion leaves idle;
        with *rebuilt*, where the rig is rebuilt, only Maya's own constraint and IK nodes
        (``MaRigReading.machinery``)."""
        return self._rig_reading().machinery(self.roots, self.graph(), rebuilt=rebuilt)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

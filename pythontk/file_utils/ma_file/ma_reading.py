# !/usr/bin/python
# coding=utf-8
"""A ``.ma`` read for another application, with no Maya and nothing written in between.

:class:`MaReading` opens the file and says what an importer lands: its nodes
(``ptk.MaNodes``: places, meshes, skins, motion) and, as the transfer's document
(``ptk.HandoffManifest``), what is told of them by name: materials, lights, rigs and shots.

A file its writer put a document on (``HandoffManifest``, in comment lines at its top) is read by
it: a section there stands in place of what the text says, and :attr:`HandoffManifest.SOURCE`
says where the file was taken from and what of it was not sent.
"""

import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.logging_mixin._logging_mixin import LoggingMixin
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_lights import MaLights
from pythontk.file_utils.ma_file.ma_materials import MaMaterials
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_records import MaRecords
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

Way = Tuple[int, ...]


class MaReading(LoggingMixin):
    """The scene of one ``.ma``, as an importer lands it.

    Two nodes of one name get names apart, for what is told by name finds one node, and the
    application it lands in holds each name once; :attr:`MaNodes.nodes` has the new ones.

    Example:
        >>> scene = MaReading("O:/rig.ma")
        >>> scene.nodes, scene.manifest()
    """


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
        if self.said.refused:
            raise RuntimeError(self.said.refused)
        source = self.said.get(HandoffManifest.SOURCE) or {}
        #: The scene it was taken from, which what it keeps relative is relative to.
        self.home = source.get("path") or self.path
        self.text = MaText.load(self.path)
        self.values = MaEval(self.text, fps)
        self.scene = MaTextScene(self.text, self.values)
        #: The ways down to what came along only to be read: none of it, nor what is below, is told.
        self.unsent: Set[Way] = {self._way(path) for path in source.get("unsent") or ()} - {()}
        self.roots = [node for node in (self.text.nodes[uid] for uid in self.text.roots) if self._is_sent(node)]
        #: Each transform that was sent, by the way down to it, in order.
        self.ways: List[Way] = [way for root in self.roots for way in self._under((root.id,))]
        self.animated = animation and self._is_animated()
        self.nodes = MaNodes(self.values, self.roots, self.scene.span() if self.animated else None, self.unsent)
        self._graph: Optional[Dict[str, Any]] = None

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
        yield way
        for kid in self.text.nodes[way[-1]].children:
            if self.text.is_a(self.text.nodes[kid], "transform") and (*way, kid) not in self.unsent:
                yield from self._under((*way, kid))

    def _is_animated(self) -> bool:
        """Whether anything reads the time."""
        if any(node.type.startswith("animCurveT") and node.outs for node in self.text.nodes.values()):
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

    def unread(self) -> List[str]:
        """What only Maya can work out: a sentence for each way the file falls short."""
        return MaUnread(self.text, self.values).sentences()

    # ------------------------------------------------------------------ the document
    def manifest(
        self, *, rig_mode: str = "auto", lights: bool = True, materials: bool = True, records: bool = True
    ) -> Any:
        """The transfer's document of the scene (a ``ptk.HandoffManifest``'s).

        Parameters:
            rig_mode: How its rigs travel (``ptk.RIG_MODES``).
            lights: Its lights.
            materials: Its materials.
            records: Its shots, emissive groups and sounds.
        """
        said = HandoffManifest
        rows = [
            ((said.TRANSFORMS,), True, "Groups and locators", self.kinds),
            ((said.CURVES,), True, "Curve controls", self.curves),
            ((said.VISIBILITY,), True, "What the screen hides", self.undrawn),
            ((said.SCENE,), True, "The time setup", self.clock),
            ((said.LIGHTS,), lights, "Lights", self.lights),
            ((said.SHOTS, said.RECORDS), records, "Scene records", self.records),
            ((said.RIG,), rig_mode == "rig", "The rig", self.rig),
            ((said.MACHINERY,), rig_mode != "raw", "The rig's apparatus", self.machinery),
            ((said.MATERIALS, said.SCENE_MATERIALS), materials, "Materials", self.materials),
        ]
        sections: Dict[str, Any] = {}
        for names, wanted, what, read in rows:
            if wanted:
                held = {name: self.said[name] for name in names if self.said.carries(name)}
                found = held or self._read(what, read)
                sections.update(found if held or len(names) > 1 else {names[0]: found})
        return said.build(**{said.VERSION_KEY: said.VERSION}, **{name: held for name, held in sections.items() if held})

    def _read(self, what: str, section: Any) -> Any:
        """What *section* finds; nothing, and a warning, where it fails."""
        try:
            return section() or {}
        except Exception:  # noqa: BLE001 -- the rest still arrives
            self.logger.warning(f"{what} could not be read: it arrives without.", exc_info=True)
            return {}

    def clock(self) -> Dict[str, float]:
        """The time setup."""
        played = self.scene.playback()
        return {
            "fps": float(self.values.fps),
            "frame_start": played["min"],
            "frame_end": played["max"],
            "anim_start": played["ast"],
            "anim_end": played["aet"],
            "frame_current": float(self.values.saved_frame),
        }

    def _shapes(self, node: MaNode, all_of: bool = False) -> List[MaNode]:
        shapes = (self.text.nodes[kid] for kid in node.children)
        return [s for s in shapes if self.text.is_a(s, "shape") and (all_of or not self.values.get(s, "intermediateObject"))]

    @staticmethod
    def _told(rows: Iterable[Tuple[str, Any]]) -> Dict[str, Any]:
        """``{name: what is told of it}``, less the names two nodes are told apart by."""
        out: Dict[str, Any] = {}
        mixed = set()
        for name, held in rows:
            if out.setdefault(name, held) != held:
                mixed.add(name)
        return {name: held for name, held in out.items() if name not in mixed}

    def kinds(self) -> Dict[str, str]:
        """``{name: "group" or "locator"}`` of what draws nothing else."""
        rows = []
        for way in self.ways:
            if self._node(way).type == "transform":
                drawn = {shape.type for shape in self._shapes(self._node(way), True)}
                if drawn <= {"locator"}:
                    rows.append((self._name(way), "locator" if drawn else "group"))
        return self._told(rows)

    def curves(self) -> Dict[str, Dict[str, Any]]:
        """``{name: {"size", "look"}}`` of each rig control: how far the curves it draws about
        its origin reach, in the scene's units, and whether they are a cube (half its edge)
        or a circle about Y."""
        out: Dict[str, Dict[str, Any]] = {}
        twice = set()
        for way in self.ways:
            shapes = self._shapes(self._node(way))
            if not shapes or any(shape.type != "nurbsCurve" for shape in shapes):
                continue
            points: List[Tuple[float, ...]] = []
            for shape in shapes:
                held = MaCurveShape.of(self.values, shape)
                if held is not None:
                    start, end = held.domain
                    count = max(8, held.spans * 8)
                    points += [tuple(held.at(min(end, start + (end - start) * i / count))[:3]) for i in range(count + 1)]
            long = [sum(v * v for v in p) ** 0.5 for p in points]
            reach = max(long, default=0.0)
            low, high = ([end(p[k] for p in points) for k in range(3)] for end in (min, max)) if points else ([0.0] * 3, [0.0] * 3)
            if not reach or sum(((a + b) / 2) ** 2 for a, b in zip(low, high)) ** 0.5 > reach / 4:
                continue  # a path or a guide, not a control about its own origin
            name, unit = self._name(way), 1.0 / self.values.length
            if name in out:
                twice.add(name)
            half, near = [(b - a) / 2 for a, b in zip(low, high)], reach * 0.02
            out[name] = {"size": round(reach * unit, 6)}
            if max(half) - min(half) < near and all(sum(min(p[k] - low[k], high[k] - p[k]) < near for k in range(3)) > 1 for p in points):
                out[name] = {"size": round(max(half) * unit, 6), "look": "cube"}
            elif half[1] < near and all(reach - v < near for v in long):
                out[name]["look"] = "circle"
        return {name: held for name, held in out.items() if name not in twice}

    def undrawn(self) -> Dict[str, int]:
        """``{name: 0}`` of what the screen does not show for a reason no node's own
        visibility tells: a drawing override on it or above it, or its shapes switched off."""
        over: Dict[Way, bool] = {(): False}

        def off(node: MaNode) -> bool:
            return bool(self.values.get(node, "overrideEnabled")) and not self.values.get(node, "overrideVisibility")

        rows = []
        for way in self.ways:
            node = self._node(way)
            over[way] = over[way[:-1]] or off(node)
            hidden = over[way]
            if not hidden:
                shapes = self._shapes(node)
                hidden = bool(shapes) and all(
                    off(s) or not (self.values.get(s, "visibility") or self.values.source(s, "visibility")) for s in shapes
                )
            rows.append((self._name(way), hidden and self.values.source(node, "visibility") is None))
        told = self._told(rows)
        mixed = sorted({name for name, _held in rows}.difference(told))
        if mixed:
            self.logger.warning(f"Names shared by a node the screen shows and one it does not, each arriving shown: {', '.join(mixed[:8])}.")
        return {name: 0 for name, hidden in told.items() if hidden}

    def lights(self) -> List[Dict[str, Any]]:
        """Each light, stated in UsdLux's terms, with the way it looks."""
        reads = MaLights(self.scene, self.scene.colors)
        way_of = {way[-1]: way for way in reversed(self.ways)}
        pairs, notices = reads.read([self.text.nodes[uid] for uid in dict.fromkeys(way[-1] for way in self.ways)])
        for notice in notices:
            self.logger.warning(notice)
        shape_of = {node.id: shape for node, shape in reads.shapes([node for node, _held in pairs])}
        out = []
        for node, statement in pairs:
            path = [self.text.nodes[uid].name for uid in way_of[node.id]]
            out.append(LightTransfer.entry(path, statement, hidden=not reads.contributes(shape_of.get(node.id, node))))
        return out

    def materials(self) -> Dict[str, Any]:
        """The materials the nodes wear, and the names of them all."""
        worn = {self.spell(held.path): [self.text.nodes[uid] for uid in held.material_ids] for held in self.nodes.nodes.values() if held.material_ids}
        entries, names = MaMaterials(self.scene, self.home).sections(worn)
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
            self._graph = MaRigReading(self.scene).graph()
        return self._graph

    def rig(self) -> Dict[str, Any]:
        """The rig to build, with where it stands at the ends of the range to hold it against."""
        if not self.graph()["records"]:
            return {}
        return MaRigReading(self.scene).section(list(self.scene.span()) if self.animated else [float(self.values.saved_frame)])

    def machinery(self) -> Dict[str, str]:
        """``{path: kind}`` of what a rig is worked with and its baked motion leaves idle."""
        kinds, kept = MaRigReading(self.scene).machinery(self.roots, self.graph())
        if kept:
            self.logger.info(f"{len(kept)} node(s) of rig apparatus share a name with one that stays: they arrive.")
        return kinds


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

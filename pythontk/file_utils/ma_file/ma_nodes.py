# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s transforms: where each stands, how it moves, what it draws and wears.

:class:`MaNodes` is :class:`pythontk.PlacedNodes` read from the scene's text, with no Maya. A
channel a key curve drives keeps its keys; one a rig drives is sampled, on the frames where
something that drives it moves.
"""

import math
import re
import struct
from typing import Any, Callable, Collection, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_shapes import MaMesh, MaSkin
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.placed_nodes import NodeChannel, PlacedNodes
from pythontk.math_utils.key_curve import CurveKey, KeyCurve

Place = Tuple[List[float], List[float], List[float]]


class MaPlaced:
    """One transform, on one of its paths."""

    def __init__(self, uid: int, node: MaNode, path: str, which: int):
        self.uid, self.node, self.path, self.which = uid, node, path, which
        self.name = node.name
        self.kind = "Null"
        self.parent: Optional[int] = None
        self.children: List[int] = []
        #: The mesh or camera it draws, and the mesh's node.
        self.shape: Optional[MaNode] = None
        self.geometry_id: Optional[int] = None
        #: The materials it wears and, where it wears several, the one of each face.
        self.material_ids: List[int] = []
        self.faces: Dict[int, int] = {}
        #: Its place is told whole, off its world, for it stands by more than its channels.
        self.composed = False
        self.keeps_size = False
        self.last: Optional[List[float]] = None  # the angles it was last told at

    @property
    def is_joint(self) -> bool:
        return self.kind == "Joint"


class MaNodes(PlacedNodes):
    """The transforms under *roots* of the scene *values* works out.

    Parameters:
        values: The scene, at the frame it was saved on.
        roots: The transforms to take, with what hangs under them.
        span: The frames whose motion to read; ``None`` for a still.
        unsent: The ways down to what is not taken, nor anything below it.

    Example:
        >>> nodes = MaNodes(MaEval(MaText.load("O:/rig.ma")), roots, (1, 120))
        >>> nodes.world(uid)                       # where it rests, in centimeters
        >>> nodes.curves(nodes.TAKE).get(uid, {})  # {setting: {component: its curve}}
    """

    TAKE = "Take 001"
    AXES = "XYZ"
    SHOWN, WEIGHT = "visibility", "weight"
    ORDERS = tuple(order.upper() for order in MaMatrix.ORDERS)
    #: The attribute types one key curve can drive.
    NUMBERS = frozenset(("Boolean", "Int", "Long", "Short", "Byte", "enum", "Double", "Float", "angle", "distance", "time"))
    #: The attributes of a DAG node that follow what is above it.
    STANDS = re.compile(r"world|parent(?:Inverse)?Matrix")
    #: Maya's infinity modes.
    INFINITY = {0: "constant", 1: "linear", 3: "cycle", 4: "cycle_offset", 5: "oscillate"}

    def __init__(
        self, values: MaEval, roots: Sequence[MaNode], span: Optional[Tuple[float, float]] = None, unsent: Collection[Tuple[int, ...]] = ()
    ):
        super().__init__()
        self._unsent = unsent
        self.values, self.scene, self.span = values, values.scene, span
        self.fps = self.ticks = float(values.fps)
        self.own_fps = self.fps / values.pace
        if values.up != "z":
            self.upright[:3, :3] = [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]]
        self.upright[:3, :3] *= 0.01  # worked out in centimeters
        #: The first of each node's places (an instanced node has several).
        self.of_node: Dict[int, int] = {}
        #: The mesh worked out of each mesh node, and its skin.
        self.meshes: Dict[int, MaMesh] = {}
        self._shaped: Dict[int, List[Any]] = {}  # what `shapes` worked out, by the shape's id
        self.skinned: Dict[int, MaSkin] = {}
        #: ``{blend shape target: (its blendShape, the plug of its weight)}``, by the id
        #: :meth:`curves` names it with.
        self.targets: Dict[int, Tuple[MaNode, str]] = {}
        self._by_path: Dict[str, int] = {}
        self._settings: Dict[int, Dict[str, Any]] = {}
        self._chains = MaIk.chains(values)
        self._spans: Dict[int, Set[int]] = {}
        self._stood: Tuple[Optional[float], Dict[int, Place]] = (None, {})
        self._played: Optional[Dict[int, Dict[str, Dict[int, NodeChannel]]]] = None
        #: Called with ``(how many, of how many)`` at each frame :meth:`curves` works out.
        self.tick: Optional[Callable[[int, int], Any]] = None
        for node in roots:
            for chain in self.scene.chains(node.id)[:1]:
                self._hang(node, "".join(f"|{self.scene.nodes[uid].name}" for uid in chain), chain)
        self._set_aside()
        self._bind()

    # ------------------------------------------------------------------ the tree
    def _hang(self, node: MaNode, path: str, chain: List[int]) -> Optional[int]:
        """Take *node*, its parents first, and all below it."""
        if path in self._by_path:
            return self._by_path[path]
        scene = self.scene
        if not scene.is_a(node, "transform") or scene.is_a(node, "constraint") or node.type == "ikEffector" or tuple(chain) in self._unsent:
            return None
        above = path.rpartition("|")[0]
        parent = self._hang(scene.nodes[chain[-2]], above, chain[:-1]) if above else None
        if path in self._by_path:  # taken with its parent
            return self._by_path[path]
        uid = len(self.nodes) + 1
        held = self.nodes[uid] = MaPlaced(uid, node, path, scene.chains(node.id).index(chain))
        self._by_path[path], held.parent = uid, parent
        if parent is not None:
            self.nodes[parent].children.append(uid)
        self.of_node.setdefault(node.id, uid)
        held.shape = next((s for s in MaMesh.under(self.values, node) if s.type in ("mesh", "camera")), None)
        if node.type == "joint":
            held.kind = "Joint"
        elif held.shape is not None:
            held.kind = held.shape.type.capitalize()
        if held.kind == "Mesh":
            held.geometry_id = held.shape.id
            materials, held.faces = self.worn(held.shape, [*chain, held.shape.id])
            held.material_ids = [material.id for material in materials]
        held.composed = self._is_composed(node)
        held.keeps_size = parent is not None and self._keeps_scale(node)
        for kid_id in node.children:
            kid = scene.nodes[kid_id]
            self._hang(kid, f"{path}|{kid.name}", [*chain, kid_id])
        return uid

    def _is_composed(self, node: MaNode) -> bool:
        """Whether *node* stands by more than its own channels."""
        values = self.values
        if values.source(node, "offsetParentMatrix") is not None or any(values.three(node, "shear")):
            return True
        still = zip(values.matrix(node, "offsetParentMatrix"), MaMatrix.IDENTITY)
        return any(abs(a - b) > 1e-9 for a, b in still) or bool(node.parents and not values.get(node, "inheritsTransform"))

    def _keeps_scale(self, node: MaNode) -> bool:
        """Whether a joint takes none of its parent's own scale."""
        wired = "inverseScale" in node.sources or any(f"inverseScale{a}" in node.sources for a in self.AXES)
        return node.type == "joint" and wired and bool(self.values.get(node, "segmentScaleCompensate"))

    def _set_aside(self) -> None:
        """Find the joints that only stand straight with their parent's own scale set aside.

        A stretched joint scales the one below it, which the turn between them skews, and
        neither a bone nor a key holds a skew: a chain whose joints are placed whole (by a
        matrix) is told with each parent's scale aside."""
        nodes = self.nodes
        rows = [h for h in nodes.values() if h.composed and not h.keeps_size and h.is_joint and h.parent and nodes[h.parent].is_joint]
        if not rows:
            return
        values, chain = self.values, {}
        for row in rows:
            at: Optional[MaPlaced] = row
            while at is not None and at.uid not in chain:
                chain[at.uid], at = at, nodes.get(at.parent)
        moves = sorted({f for row in rows for f in self._frames(row.node, True)})
        worlds: List[Dict[int, Matrix]] = []
        scales: List[Dict[int, List[float]]] = []
        for frame in (values.saved_frame, *moves[:: max(1, len(moves) // 8)]):
            values.go(float(frame))
            worlds.append({uid: values.world(h.node, h.which) for uid, h in chain.items()})
            scales.append({uid: values.three(h.node, "scale") for uid, h in chain.items() if not h.composed})
        values.go(values.saved_frame)

        def parted(held: MaPlaced, i: int, aside: bool) -> Tuple[List[float], List[float]]:
            """The scale and the skew *held* is told with."""
            place = worlds[i][held.uid]
            if held.parent is not None:
                place = MaMatrix.mul(place, MaMatrix.inverse(worlds[i][held.parent]))
                if aside:
                    place = MaMatrix.mul(place, MaMatrix.scaling(scale_of(nodes[held.parent], i)))
            return MaMatrix.parts(place)[:2]

        def scale_of(held: MaPlaced, i: int) -> List[float]:
            size = scales[i].get(held.uid)
            if size is None:
                size = scales[i][held.uid] = [abs(v) for v in parted(held, i, held.keeps_size)[0]]
            return size

        for row in rows:  # from the top down: a joint's scale follows from how it is told itself
            plain, aside = (max(max(map(abs, parted(row, i, held)[1])) for i in range(len(worlds))) for held in (False, True))
            row.keeps_size = plain > 1e-5 and aside < plain / 10

    # ------------------------------------------------------------------ what it wears
    def worn(self, shape: MaNode, way: Sequence[int]) -> Tuple[List[MaNode], Dict[int, int]]:
        """``([material], {face: which of them})`` of the mesh *shape* where *way* goes down to
        it: each instance of it wears its own."""
        found: List[MaNode] = []
        faces: Dict[int, int] = {}
        for wire in self.scene.wires_of(shape):
            if tuple(wire.source) not in (tuple(way), (shape.id,)):
                continue  # another instance's (a wire made here may name the shape alone)
            hit = re.match(r"instObjGroups(?:\[\d+\])?(?:\.objectGroups\[(\d+)\])?$", self.scene.canon(shape, wire.out) or "")
            group = self.scene.nodes[wire.target[-1]]
            source = self.values.source(group, "surfaceShader") if hit and self.scene.is_a(group, "shadingEngine") else None
            if source is None:
                continue
            if source[0] not in found:
                found.append(source[0])
            if hit.group(1) is not None:
                faces.update(dict.fromkeys(self._grouped(shape, int(hit.group(1)), way), found.index(source[0])))
        return found, faces

    def _grouped(self, shape: MaNode, group: int, way: Sequence[int]) -> List[int]:
        """The faces of one of a shape's groups: stated on it, or by the history that made it."""
        # Maya counts the instances in its own order, which the file does not keep: the one that
        # states faces is the one this is wired as.
        ways = self.scene.chains(shape.id)
        mine = ways.index(list(way)) if list(way) in ways else 0
        out: List[int] = []
        for which in sorted(self.values.indices(shape, "instObjGroups") or [0], key=lambda i: i != mine):
            said = self.values.stored(shape, f"instObjGroups[{which}].objectGroups[{group}].objectGrpCompList")
            if isinstance(said, tuple):
                out = MaMesh.group_faces(said[1])
                break
        if out:
            return out
        into = f".objectGroups[{group}].objectGroupId"
        for wire in self.scene.wires_of(shape):
            if tuple(wire.target) not in (tuple(way), (shape.id,)) or not (self.scene.canon(shape, wire.into) or "").endswith(into):
                continue
            for uid, _plug in [end for ends in self.scene.nodes[wire.source[-1]].outs.values() for end in ends]:
                part = self.scene.nodes[uid]
                said = self.values.stored(part, "inputComponents") if part.type == "groupParts" else None
                out += MaMesh.group_faces(said[1]) if isinstance(said, tuple) else []
        return out

    def mesh(self, uid: int) -> MaMesh:
        """The mesh node *uid* draws, worked out once for all that share it."""
        shape = self.nodes[uid].shape
        if shape.id not in self.meshes:
            self.meshes[shape.id] = MaMesh.of(self.values, shape) or MaMesh()
        return self.meshes[shape.id]

    def shapes(self, uid: int) -> List[Tuple[int, str, float, List[Tuple[float, Dict[int, Tuple[float, ...]]]]]]:
        """The blend shape targets on node *uid*'s mesh, in order: ``(its id, its name, its
        weight now, [(how far on, {point: how far it is moved})])``."""
        shape = self.nodes[uid].shape.id
        if shape not in self._shaped:
            self._shaped[shape] = self._targets_of(self.mesh(uid))
        return self._shaped[shape]

    def _targets_of(self, mesh: MaMesh) -> List[Tuple[int, str, float, List[Tuple[float, Dict[int, Tuple[float, ...]]]]]]:
        out, values = [], self.values
        for blend in (step for step in mesh.deforms if step.type == "blendShape"):
            names = values.stored(blend, "attributeAliasList")
            words = list(names[1]) if isinstance(names, tuple) else []
            words = words[1:] if words and words[0].isdigit() else words
            alias = {words[i + 1]: words[i] for i in range(0, len(words) - 1, 2)}
            for target in values.indices(blend, "inputTarget[0].inputTargetGroup"):
                stem, plug = f"inputTarget[0].inputTargetGroup[{target}].inputTargetItem", f"weight[{target}]"
                steps = [((item - 5000) / 1000.0, self._moved(blend, f"{stem}[{item}].", mesh)) for item in values.indices(blend, stem)]
                steps = [(full, moved) for full, moved in steps if moved]
                if steps:
                    at = next((i for i, held in self.targets.items() if held == (blend, plug)), -1 - len(self.targets))
                    self.targets[at] = blend, plug
                    out.append((at, alias.get(plug, f"{blend.name}_{target}"), values.number(blend, plug), steps))
        return out

    def _moved(self, blend: MaNode, stem: str, mesh: MaMesh) -> Dict[int, Tuple[float, ...]]:
        """``{point: how far the target moves it}``."""
        live = self.values.source(blend, f"{stem}inputGeomTarget")
        made = MaMesh.of(self.values, live[0]) if live else None
        if made is not None and len(made.points) == len(mesh.points):
            off = {i: tuple(a - b for a, b in zip(p, q)) for i, (p, q) in enumerate(zip(made.points, mesh.points))}
            return {i: d for i, d in off.items() if any(abs(v) > 1e-9 for v in d)}
        points, parts = (self.values.stored(blend, f"{stem}{what}Target") for what in ("inputPoints", "inputComponents"))
        if not isinstance(points, tuple) or not isinstance(parts, tuple):
            return {}
        numbers = [float(word) for word in points[1][1:]]
        which: List[int] = []
        for word in parts[1]:
            hit = re.match(r"vtx\[(\d+)(?::(\d+))?\]$", str(word))
            if hit:
                which += range(int(hit.group(1)), int(hit.group(2) or hit.group(1)) + 1)
        return {point: tuple(numbers[i * 4 : i * 4 + 3]) for i, point in enumerate(which) if i * 4 + 3 <= len(numbers)}

    def _bind(self) -> None:
        """Where each joint, and what it hangs under, stood when a skin was bound to it."""
        column = lambda held: np.asarray(held, dtype=np.float64).reshape(4, 4).T  # noqa: E731
        for uid, held in self.nodes.items():
            if held.kind != "Mesh":
                continue
            mesh = self.mesh(uid)
            if mesh.skin is None:
                continue
            if held.geometry_id not in self.skinned:
                self.skinned[held.geometry_id] = MaSkin(self.values, mesh.skin)
            skin = self.skinned[held.geometry_id]
            self.skins[uid] = self.binds[uid] = column(skin.geometry)
            weighing = {index for row in skin.weights.values() for index, weight in row.items() if weight}
            for index, joint in sorted(skin.joints.items()):
                at = self.of_node.get(joint.id)
                if at is None:
                    continue
                bound = column(MaMatrix.inverse(skin.binds[index]))
                self.binds.setdefault(at, bound)
                if index in weighing:
                    self.binds[at] = bound
                    self.linked.add(at)
            pose = self.values.source(skin.node, "bindPose")
            for i in self.values.indices(pose[0], "members") if pose else ():  # the groups above the joints too
                at = self.of_node.get(pose[0].sources.get(f"members[{i}]", (None,))[0])
                bound = self.values.get(pose[0], f"worldMatrix[{i}]")
                if at is not None and isinstance(bound, list):
                    self.binds.setdefault(at, column(bound))

    # ------------------------------------------------------------------ places
    def _stand(self, held: MaPlaced) -> Place:
        """``(translation, rotation in degrees, scale)`` at this frame."""
        if self._stood[0] != self.values.frame:
            self._stood = (self.values.frame, {})
        place = self._stood[1].get(held.uid)
        if place is None:
            place = self._stood[1][held.uid] = self._place(held)
        return place

    def _place(self, held: MaPlaced) -> Place:
        values, node = self.values, held.node
        if not held.composed:
            turn = [math.degrees(v) for v in values.three(node, "rotate")]
            return list(values.three(node, "translate")), turn, list(values.three(node, "scale"))
        parent = self.nodes.get(held.parent)
        above = values.world(parent.node, parent.which) if parent else MaMatrix.IDENTITY
        place = MaMatrix.mul(values.world(node, held.which), MaMatrix.inverse(above))
        move = list(place[12:15])
        if held.keeps_size:
            place = MaMatrix.mul(place, MaMatrix.scaling(self._stand(parent)[2]))
        scale, _shear, turn, _move = MaMatrix.parts(place)
        if scale[2] < 0:  # mirrored: Maya's matrices turn all three axes over, a scale the last
            scale, turn = [-scale[0], -scale[1], scale[2]], [-v for v in turn[:8]] + list(turn[8:])
        angles = MaMatrix.euler(turn)
        if held.last:
            angles = MaMatrix.nearest(angles, held.last)
        held.last = angles
        return move, [math.degrees(v) for v in angles], scale

    def _held(self, uid: int) -> Dict[str, Any]:
        """What node *uid* rests at: its moves, its pivots and the fixed turns about its own."""
        found = self._settings.get(uid)
        if found is not None:
            return found
        held, values = self.nodes[uid], self.values
        node, three = held.node, lambda attr: np.asarray(values.three(held.node, attr), dtype=np.float64)
        found = self._settings[uid] = dict(zip(self.MOVES, (np.asarray(v, dtype=np.float64) for v in self._stand(held))))
        found["pivots"], found["axes"] = super().pivots(uid), (None, None)
        if not held.composed:
            if node.type == "joint":
                after = np.degrees(three("jointOrient"))
            else:
                found["pivots"] = tuple(map(three, ("rotatePivot", "rotatePivotTranslate", "scalePivot", "scalePivotTranslate")))
                after = np.zeros(3)
            found["axes"] = tuple(self.turned(turn)[0] if turn.any() else None for turn in (after, np.degrees(three("rotateAxis"))))
        return found

    def setting(self, uid: int, name: str) -> Any:
        return self._held(uid)[name]

    def pivots(self, uid: int) -> Tuple[Any, Any, Any, Any]:
        return self._held(uid)["pivots"]

    def axes(self, uid: int) -> Tuple[Optional[Any], Optional[Any]]:
        return self._held(uid)["axes"]

    def order(self, uid: int) -> str:
        held = self.nodes[uid]
        return "XYZ" if held.composed else self.ORDERS[int(self.values.number(held.node, "rotateOrder"))]

    def shown(self, uid: int) -> bool:
        return bool(self.values.get(self.nodes[uid].node, self.SHOWN))

    def girth(self, uid: int) -> Optional[float]:
        return 2.0 * self.values.number(self.nodes[uid].node, "radius", 1.0)

    # ------------------------------------------------------------------ what a person gave it
    def notes(self, uid: int) -> Dict[str, Any]:
        """``{name: value}`` of what was added to node *uid* by hand or by a tool: a number,
        a text, a choice by its word, a vector as a list."""
        node, out = self.nodes[uid].node, {}
        vectors = ("3Double", "3Float")
        for name, row in node.added.items():
            above = node.added.get(row[3]) if row[3] else None
            if row[1] in ("message", "compound", "matrix") or {"a", "n"} & set(row[2]) or (above and above[1] in vectors):
                continue
            value = self.told(node, name)
            if row[1] == "t:String":
                out[name] = value if isinstance(value, str) else ""
            elif row[1] == "enum":
                fields = row[5] if len(row) > 5 and row[5] else {}
                words = [fields[key] for key in sorted(fields, key=int)]
                out[name] = words[int(value or 0)] if 0 <= int(value or 0) < len(words) else int(value or 0)
            elif row[1] in vectors and value is not None:
                out[name] = [float(v) for v in value]
            elif isinstance(value, (bool, int, float)) and not row[1].startswith("t:"):
                out[name] = bool(value) if row[1] == "Boolean" else int(value) if row[1] in ("Int", "Long", "Short", "Byte") else float(value)
        return out

    def told(self, node: MaNode, plug: str) -> Any:
        """What *plug* holds now, in the scene's own units."""
        return self._in_units(node, plug, self.values.get(node, plug))

    def _in_units(self, node: MaNode, plug: str, value: Any) -> Any:
        if isinstance(value, tuple) and not (value and isinstance(value[0], str)):
            kids = self.scene.children_of(node, MaText.leaf(plug))
            return tuple(self._in_units(node, kid, v) for kid, v in zip(kids, value)) if len(kids) == len(value) else tuple(value)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return value
        row = self.scene.row(node, MaText.leaf(plug))
        if row and row[1] == "Boolean":
            return bool(value)
        value = value / self.values.unit(node, MaText.leaf(plug))
        return struct.unpack("f", struct.pack("f", value))[0] if row and row[1] == "Float" else value

    # ------------------------------------------------------------------ motion
    def takes(self) -> List[str]:
        return [self.TAKE] if self.span else []

    def curves(self, take: str = TAKE) -> Dict[int, Dict[str, Dict[int, NodeChannel]]]:
        """What the scene keys: each node's :attr:`MOVES`, its :attr:`SHOWN` and the numbers
        a person gave it, a camera's ``focalLength`` and ``focusDistance``, each blend shape
        target's :attr:`WEIGHT`."""
        if self._played is None:
            self._played = self._play() if self.span else {}
        return self._played if take == self.TAKE else {}

    def lens(self, uid: int, curves: Any) -> Dict[str, Tuple[Any, float]]:
        moves = curves.get(uid) or {}
        found = {"focal": moves.get("focalLength"), "focus": moves.get("focusDistance")}
        return {name: (channel[0], 1.0) for name, channel in found.items() if channel}

    def _play(self) -> Dict[int, Dict[str, Dict[int, NodeChannel]]]:
        found: Dict[int, Dict[str, Dict[int, NodeChannel]]] = {}
        due: Dict[int, List[Tuple[List[Any], Any]]] = {}  # {frame: [(where it is put, what reads it)]}
        landed: List[Tuple[int, str, int, List[int], List[Any], Optional[int], bool]] = []

        def channel(uid: int, prop: str, axis: int, curve: KeyCurve) -> None:
            found.setdefault(uid, {}).setdefault(prop, {})[axis] = NodeChannel(curve)

        def number(uid: int, prop: str, node: MaNode, plug: str, steps: bool = False) -> None:
            curve = self._keyed(node, plug)
            if curve is not None:
                channel(uid, prop, 0, self._curve_of(curve, 1.0 / self.values.unit(node, MaText.leaf(plug))))
            elif self._drives(node, plug):
                frames, taken = self._frames(node), []
                for frame in frames:
                    due.setdefault(frame, []).append((taken, lambda: float(self.told(node, plug) or 0.0)))
                landed.append((uid, prop, 0, frames, taken, None, steps))

        for uid, held in self.nodes.items():
            node, sampled = held.node, []
            for part, prop in enumerate(self.MOVES):
                for axis, letter in enumerate(self.AXES):
                    plug = f"{prop}{letter}"
                    curve = None if held.composed else self._keyed(node, plug)
                    if curve is not None:
                        channel(uid, prop, axis, self._curve_of(curve))
                    elif held.composed or self._drives(node, plug):
                        sampled.append((part, prop, axis))
            if sampled:
                frames, taken = self._frames(node, held.composed), []
                for frame in frames:
                    due.setdefault(frame, []).append((taken, lambda held=held: self._stand(held)))
                landed += [(uid, prop, axis, frames, taken, part, False) for part, prop, axis in sampled]
            number(uid, self.SHOWN, node, self.SHOWN, True)
            for name, row in node.added.items():
                if row[1] in self.NUMBERS and not row[3] and "a" not in row[2]:
                    number(uid, name, node, name)
            for name in ("focalLength", "focusDistance") if held.kind == "Camera" else ():
                number(uid, name, held.shape, name)
            if held.kind == "Mesh":
                self.shapes(uid)
        for at, (blend, plug) in self.targets.items():
            number(at, self.WEIGHT, blend, plug)
        for done, frame in enumerate(sorted(due)):
            if self.tick is not None:
                self.tick(done, len(due))
            self.values.go(float(frame))
            for taken, read in due[frame]:
                taken.append(read())
        self.values.go(self.values.saved_frame)
        for uid, prop, axis, frames, taken, part, steps in landed:
            if frames:
                values = [row if part is None else row[part][axis] for row in taken]
                kind = "step" if steps else "linear"
                channel(uid, prop, axis, KeyCurve([CurveKey(float(f), v, interpolation=kind) for f, v in zip(frames, values)]))
        return found

    def _keyed(self, node: MaNode, plug: str) -> Optional[MaNode]:
        """The key curve that alone sets *plug*, with keys on it."""
        source = self.values.source(node, plug)
        while source is not None and source[0].type == "unitConversion" and self.values.number(source[0], "conversionFactor", 1.0) == 1.0:
            source = self.values.source(source[0], "input")
        alone = source is not None and source[0].type.startswith("animCurveT") and bool(self.values.curve(source[0]).xs)
        return source[0] if alone else None

    def _drives(self, node: MaNode, plug: str) -> bool:
        """Whether anything sets *plug*."""
        solve = self._chains.get(node.id)
        return self.values.source(node, plug) is not None or (solve is not None and plug[:-1] in ("rotate", "translate"))

    def _curve_of(self, node: MaNode, by: Optional[float] = None) -> KeyCurve:
        """A key curve on frames, its values as Maya holds them times *by*; with none, an
        angle in degrees."""
        held, keys, rate = self.values.curve(node), [], self.fps
        if by is None:
            by = math.degrees(1.0) if node.type[10] == "A" else 1.0
        into, out = held.tangents()
        last = len(held.xs) - 1

        def handle(i: int, vector: Tuple[float, float], other: int, side: int) -> Tuple[float, float]:
            span = abs(held.xs[other] - held.xs[i]) if 0 <= other <= last else 1.0
            reach = min(abs(vector[0]) / 3, span) if held.weighted and abs(vector[0]) > 1e-9 else span / 3
            return side * reach * rate, side * reach * held.slope_of(vector) * by

        for i, (x, y) in enumerate(zip(held.xs, held.ys)):
            leaves, enters = held.kinds_out[i], held.kinds_in[i + 1] if i < last else held.LINEAR
            kind = "step" if leaves == held.STEP else "stepnext" if leaves == held.STEP_NEXT else "linear" if leaves == enters == held.LINEAR else "bezier"
            before, after = handle(i, into[i], i - 1, -1), handle(i, out[i], i + 1, 1)
            broken = abs(held.slope_of(into[i]) - held.slope_of(out[i])) > 1e-6
            keys.append(CurveKey(x * rate, y * by, before, after, kind, broken=broken))
        ends = [self.INFINITY.get(int(mode), "constant") for mode in held.infinity]
        return KeyCurve(keys, weighted=bool(held.weighted), pre_infinity=ends[0], post_infinity=ends[1])

    def _frames(self, node: MaNode, whole: bool = False) -> List[int]:
        """The frames of :attr:`span` at which something that sets *node*'s channels moves,
        each run with the frame on either side of it; empty where nothing does.

        *whole*: its place is read against its parent's, not off its channels."""
        if not self.span:
            return []
        start, stop = (int(end) for end in self.span)
        found: Set[int] = set()
        going: List[Tuple[MaNode, bool]] = [(node, False)]  # (node, whether where it stands counts)
        parents = [self.scene.nodes[p] for p in node.parents]
        if whole and (not self.values.get(node, "inheritsTransform") or self._keeps_scale(node)):
            going += [(p, True) for p in parents]
        seen: Set[Tuple[int, bool]] = set()
        while going:
            at, stands = going.pop()
            if (at.id, stands) in seen:
                continue
            seen.add((at.id, stands))
            if at.type.startswith("animCurveT"):
                found.update(self._when(at, start, stop))
                continue
            if at.type == "time" and not at.sources:
                found.update(range(start, stop + 1))
            for own, (uid, there) in at.sources.items():
                row = self.scene.row(at, MaText.leaf(own))
                if row is None or row[1] != "message":
                    other = self.scene.nodes[uid]
                    going.append((other, self.scene.is_a(other, "dagNode") and bool(self.STANDS.match(MaText.leaf(there)))))
            if stands:
                going += [(self.scene.nodes[p], True) for p in at.parents]
            solve = self._chains.get(at.id)
            if solve is not None:
                going += [(joint, False) for joint in solve.joints] + [(solve.handle, True)]
                going += [(self.scene.nodes[p], True) for p in solve.joints[0].parents]
                if solve.end is not None:
                    going.append((solve.end, False))
        inside = sorted(f for f in found if start <= f <= stop)
        return inside or ([start] if found else [])

    def _when(self, node: MaNode, start: int, stop: int) -> Set[int]:
        """The frames at which a key curve's value changes."""
        found = self._spans.get(node.id)
        if found is None:
            frames, endless = self.values.curve(node).moves(self.values.fps)
            found = self._spans[node.id] = frames | {frame + 1 for frame in frames}
            if endless:
                found.update(range(start, stop + 1))
        return found


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

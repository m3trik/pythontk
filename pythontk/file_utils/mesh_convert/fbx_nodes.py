# !/usr/bin/python
# coding=utf-8
"""Where an FBX's nodes stand and how each moves, as the file composes them.

FBX places a node by a chain of terms (offsets, pivots, rotations before and
after its own, a geometric transform no child inherits, a rule for the scale
above it), binds its joints by matrices of their own, and keys curves with
tangents. Importers each read a part of that. :class:`FbxNodes` reads those terms, and
:class:`pythontk.file_utils.placed_nodes.PlacedNodes` answers from them, so a host can
stand what any importer made where the file says.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
from pythontk.file_utils.placed_nodes import PlacedNodes
from pythontk.math_utils.key_curve import KeyCurve


class FbxChannel:
    """One curve of the file: a property's component, keyed in one take."""

    layers: Tuple[Any, ...] = ()  #: What layers play it, as ``ptk.NodeChannel`` says them: a take is one curve.

    def __init__(self, arrays: Mapping[str, Any], prop: str, ticks: float):
        self._arrays, self.prop, self._ticks = arrays, prop, float(ticks)
        self.times = np.asarray(arrays.get("KeyTime") or (), dtype=np.int64)
        self.values = np.asarray(arrays.get("KeyValueFloat") or (), dtype=np.float64)
        if len(self.times) != len(self.values):
            raise ValueError(f"FBX curve has {len(self.times)} key times and {len(self.values)} values")
        flags = np.asarray(arrays.get("KeyAttrFlags") or (), dtype=np.int64)
        counts = np.asarray(arrays.get("KeyAttrRefCount") or (), dtype=np.int64)
        runs = len(flags) == len(counts) and counts.sum() == len(self.times) and (counts >= 0).all()
        self._flags = (
            np.repeat(flags, counts) if runs else np.full(len(self.times), FbxFile._LINEAR, dtype=np.int64)
        )
        self.repeats = FbxFile.infinities(arrays) != ("constant", "constant")
        self._curve = None

    def holds(self) -> bool:
        """Whether every key has one value, as near as 32 bits keep it."""
        values = self.values
        return len(values) < 2 or float(np.ptp(values)) <= 1e-6 * max(1.0, float(np.abs(values).max()))

    def bends(self, i: int) -> bool:
        """Whether the span after key *i* eases."""
        return bool(self._flags[i] & FbxFile._INTERPOLATION == FbxFile._CUBIC)

    def baked(self, fps: float) -> bool:
        """Whether straight lines between its keys are the curve itself: a key on
        every frame, as a bake leaves it, or nothing but straight spans."""
        if self.repeats or len(self.times) < 2:
            return not self.repeats
        mode = self._flags[:-1] & FbxFile._INTERPOLATION
        wide = np.diff(self.times) > self._ticks / fps * 1.001
        return not (wide & (mode != FbxFile._LINEAR)).any()

    def key_curve(self, fps: float, offset: float = 0.0) -> KeyCurve:
        """The curve with its tangents and steps, on a reader's frames
        (:meth:`FbxFile.key_curve`)."""
        return FbxFile.key_curve(self._arrays, self.prop, fps, self._ticks, offset)

    def sample(self, at: Any) -> Any:
        """Its value at each of the ticks *at*, between its keys as the file
        shapes them and past them as it repeats them."""
        at = np.asarray(at, dtype=np.int64)
        times, values = self.times, self.values
        if not len(times):
            return np.zeros(len(at))
        if self.repeats:
            curve = self.key_curve(1.0)
            return np.array([curve.evaluate(t / self._ticks) for t in at])
        key = np.clip(np.searchsorted(times, at, side="right") - 1, 0, len(times) - 1)
        after = np.minimum(key + 1, len(times) - 1)
        span = np.maximum(times[after] - times[key], 1)
        along = np.clip((at - times[key]) / span, 0.0, 1.0)
        mode = self._flags[key] & FbxFile._INTERPOLATION
        inside = (at > times[key]) & (after > key)
        played = values[key] + (values[after] - values[key]) * np.where(inside, along, 0.0)
        steps = inside & (mode == FbxFile._CONSTANT)
        ahead = (self._flags[key] & FbxFile._CONSTANT_NEXT) != 0
        played[steps] = np.where(ahead, values[after], values[key])[steps]
        eased = np.flatnonzero(inside & (mode == FbxFile._CUBIC))
        if len(eased):
            if self._curve is None:
                curve = FbxFile._key_curve(self._arrays, FbxFile._clamp_threshold(self.prop))
                scale = FbxFile.TICKS_PER_SECOND / self._ticks
                self._scale = scale
                self._curve = curve._replace(times=[round(t * scale) for t in curve.times])
            for i in eased:
                played[i] = FbxFile._evaluate_curve(self._curve, round(int(at[i]) * self._scale))
        return played


@dataclass
class FbxModel:
    """One node of the file."""

    uid: int
    name: str
    #: What it is, the file's word: ``Null``, ``LimbNode``, ``Mesh``, ``Camera``, ``Light``.
    kind: str
    parent: Optional[int] = None
    children: List[int] = field(default_factory=list)
    #: Its ``Properties70`` rows, the class's own defaults under them.
    settings: Dict[str, Any] = field(default_factory=dict)
    #: Its attribute's: a camera's lens, a joint's size.
    attribute: Dict[str, Any] = field(default_factory=dict)
    attribute_id: Optional[int] = None
    geometry_id: Optional[int] = None
    #: Its materials, in the order its faces name them.
    material_ids: List[int] = field(default_factory=list)
    #: Whether it takes nothing of what it hangs under: no node of an FBX does.
    free: bool = False

    @property
    def is_joint(self) -> bool:
        return self.kind in ("LimbNode", "Limb", "Root")

    @property
    def keeps_size(self) -> bool:
        """Whether it sets its parent's scale aside (FBX's ``InheritType`` 2,
        what a joint's segment scale compensate writes)."""
        return self.settings.get("InheritType") == 2


@dataclass
class FbxShape:
    """One blend shape channel of the file."""

    name: str
    geometry_id: int
    #: How far on it rests, 0 to 100.
    percent: float = 0.0


class FbxNodes(PlacedNodes):
    """The nodes of one FBX, each one's place and motion, its times in the file's ticks.

    Example:
        >>> nodes = FbxNodes.load("asset.fbx")
        >>> place = nodes.world(uid)                       # where it rests
        >>> moves = nodes.curves("Take 001").get(uid, {})
        >>> nodes.local(uid, nodes.sampled(uid, moves, ticks))   # over its parent, at each tick
    """

    #: The arrays a file is to be read with (:meth:`FbxFile.load`'s *decode_arrays*).
    ARRAYS = tuple(FbxFile.CURVE_ARRAYS) + ("Matrix", "Transform", "TransformLink")
    MOVES = ("Lcl Translation", "Lcl Rotation", "Lcl Scaling")
    SHOWN = "Visibility"
    BAKES = True
    #: The shading models whose opacity is ``TransparentColor`` by ``TransparencyFactor``.
    PLAIN_MODELS = ("lambert", "phong", "blinn")
    #: ``RotationOrder`` -> the axes in the order they turn (the sphere's reads as XYZ).
    ORDERS = ("XYZ", "XZY", "YZX", "YXZ", "ZXY", "ZYX", "XYZ")
    _ONE = ("Lcl Scaling", "GeometricScaling")
    #: What turns a camera and a light from the axis the format has it look down to -Z.
    LOOKS = {"Camera": (0.0, -90.0, 0.0), "Light": (-90.0, 0.0, 0.0)}
    #: How wide a joint of size 100 is drawn, over a hundred.
    GIRTH = 0.06

    def __init__(self, fbx: FbxFile, ticks: float = FbxFile.TICKS_PER_SECOND, fps: Optional[float] = None):
        """Read *fbx*, loaded with :attr:`ARRAYS`; *ticks* a second, as its
        header states, and *fps* the frames a second to tell them in, by default
        the file's own."""
        super().__init__()
        self.ticks = float(ticks)
        self.nodes: Dict[int, FbxModel] = {}
        self.shapes: Dict[int, FbxShape] = {}
        #: How opaque each plain material (a Lambert, Phong or Blinn) says it is,
        #: 0 to 1.
        self.opacities: Dict[int, float] = {}
        self._kinds: Dict[int, str] = {}
        self._curve_arrays: Dict[int, Dict[str, Any]] = {}
        self._stacks: Dict[str, int] = {}
        self._under: Dict[int, List[Tuple[int, Optional[str]]]] = {}
        self._read(fbx)
        self.own_fps = float(fbx._fps() or 25.0)
        self.fps = float(fps or self.own_fps)
        settings = self._global_settings(fbx)
        self.upright = self._upright(settings)
        # A writer states the up axis its scene stood on (``OriginalUpAxis``, -1 where it
        # knows none): the file's own where it turned nothing. One that writes a Z-up scene
        # Y up turns each root into the file's axes, and states another or none.
        self.own_axes = (settings.get("OriginalUpAxis", -1), settings.get("OriginalUpAxisSign", 1)) == (
            settings.get("UpAxis", 2),
            settings.get("UpAxisSign", 1),
        )

    @classmethod
    def load(cls, path: str, ticks: float = FbxFile.TICKS_PER_SECOND, fps: Optional[float] = None) -> "FbxNodes":
        """The nodes of the file at *path* (:meth:`__init__`).

        Raises:
            ValueError: *path* is no binary FBX, or is damaged.
        """
        return cls(FbxFile.load(path, decode_arrays=cls.ARRAYS, raw_payloads=False), ticks, fps)

    # ---------------------------------------------------------------- reading
    @staticmethod
    def _rows(record: Mapping[str, Any]) -> Dict[str, Any]:
        """*record*'s ``Properties70``: a setting's value, a vector as a tuple. One
        of the format's own a writer flagged as a person's stands where no other
        of its name does."""
        stated: Dict[str, Any] = {}
        flagged: Dict[str, Any] = {}
        for block in record["children"]:
            if block["name"] != "Properties70":
                continue
            for row in block["children"]:
                props = row["props"]
                if len(props) < 5 or not isinstance(props[0], bytes):
                    continue
                # A person's enum states its names after its value.
                values = tuple(v for i, v in enumerate(props[4:]) if not (i and isinstance(v, bytes)))
                into = flagged if isinstance(props[3], bytes) and b"U" in props[3] else stated
                into[props[0].decode("utf-8", "replace")] = values[0] if len(values) == 1 else values
        own = {k: v for k, v in flagged.items() if k in FbxFile.NODE_PROPERTIES}
        return {**own, **stated}

    @staticmethod
    def _matrix(values: Any) -> Optional[Any]:
        """Sixteen numbers of the file as a matrix that moves a column."""
        if not isinstance(values, list) or len(values) != 16:
            return None
        return np.asarray(values, dtype=np.float64).reshape(4, 4).T

    def _read(self, fbx: FbxFile) -> None:
        defaults: Dict[str, Any] = {}
        for kind in (fbx.section("Definitions") or {}).get("children", ()):
            if kind["name"] == "ObjectType" and kind["props"][:1] == [b"Model"]:
                for template in kind["children"]:
                    if template["name"] == "PropertyTemplate":
                        defaults.update(self._rows(template))
        attributes: Dict[int, Dict[str, Any]] = {}
        clusters: Dict[int, Dict[str, Any]] = {}
        percents: Dict[int, Tuple[str, float]] = {}
        classes: Dict[int, str] = {}
        poses: Dict[int, Any] = {}
        for record in fbx.iter_objects():
            props, what = record["props"], record["name"]
            if not props or not isinstance(props[0], int):
                continue
            uid = props[0]
            self._kinds[uid] = what
            named = (FbxFile.display_name(props[1]) if len(props) > 1 else None) or ""
            classes[uid] = props[2].decode("ascii", "replace") if len(props) > 2 and isinstance(props[2], bytes) else ""
            if what == "Model":
                self.nodes[uid] = FbxModel(uid, named, classes[uid], settings={**defaults, **self._rows(record)})
            elif what == "NodeAttribute":
                attributes[uid] = self._rows(record)
            elif what == "Material":
                opacity = self._opacity(record)
                if opacity is not None:
                    self.opacities[uid] = opacity
            elif what == "AnimationStack":
                self._stacks.setdefault(named, uid)
            elif what == "AnimationCurve":
                self._curve_arrays[uid] = FbxFile._arrays_of(record)
            elif what == "Deformer" and classes[uid] == "Cluster":
                clusters[uid] = {c["name"]: self._matrix(c["props"][0]) for c in record["children"] if c["props"]}
            elif what == "Deformer" and classes[uid] == "BlendShapeChannel":
                held = next((c["props"][0] for c in record["children"] if c["name"] == "DeformPercent" and c["props"]), 0.0)
                percents[uid] = (named, float(self._rows(record).get("DeformPercent", held)))
            elif what == "Pose" and classes[uid] == "BindPose":
                for entry in record["children"]:
                    if entry["name"] != "PoseNode":
                        continue
                    held = {c["name"]: c["props"][0] for c in entry["children"] if c["props"]}
                    place = self._matrix(held.get("Matrix"))
                    if place is not None:
                        poses[held.get("Node")] = place
        over: Dict[int, List[int]] = {}
        seen = set()
        for kind, child, parent, prop in fbx.connections():
            if (child, parent, prop) in seen:
                continue
            seen.add((child, parent, prop))
            self._under.setdefault(parent, []).append((child, prop))
            if kind == "OO":
                over.setdefault(child, []).append(parent)
        for uid, node in self.nodes.items():
            node.parent = next((p for p in over.get(uid, ()) if p in self.nodes), None)
            if node.parent is not None:
                self.nodes[node.parent].children.append(uid)
            for child, prop in self._under.get(uid, ()):
                if prop is None and self._kinds.get(child) == "NodeAttribute":
                    node.attribute_id, node.attribute = child, attributes[child]
                elif prop is None and self._kinds.get(child) == "Geometry":
                    node.geometry_id = child
                elif prop is None and self._kinds.get(child) == "Material":
                    node.material_ids.append(child)
        self.binds = {uid: place for uid, place in poses.items() if uid in self.nodes}
        wearing: Dict[int, List[int]] = {}
        for uid, node in self.nodes.items():
            if node.geometry_id is not None:
                wearing.setdefault(node.geometry_id, []).append(uid)
        for uid, held in clusters.items():
            link = held.get("TransformLink")
            joint = next((c for c, _p in self._under.get(uid, ()) if c in self.nodes), None)
            if link is None or joint is None:
                continue
            self.binds[joint] = link
            self.linked.add(joint)
            mesh = link @ held["Transform"] if held.get("Transform") is not None else link
            for skin in over.get(uid, ()):
                for geometry in over.get(skin, ()):
                    for wearer in wearing.get(geometry, ()):
                        self.skins.setdefault(wearer, mesh)
        for uid, (named, percent) in percents.items():
            for blend in over.get(uid, ()):
                for geometry in over.get(blend, ()):
                    if self._kinds.get(geometry) == "Geometry":
                        self.shapes.setdefault(uid, FbxShape(named, geometry, percent))

    @classmethod
    def _opacity(cls, record: Mapping[str, Any]) -> Optional[float]:
        """What a plain material *record* says of its opacity: the one number where a
        writer states it, else what its two transparency rows leave; ``None`` where it
        says nothing, or is another kind."""
        model = next((c["props"][0] for c in record["children"] if c["name"] == "ShadingModel" and c["props"]), b"")
        if not isinstance(model, bytes) or model.decode("ascii", "replace").lower() not in cls.PLAIN_MODELS:
            return None
        rows = cls._rows(record)
        stated = rows.get("Opacity")
        if not isinstance(stated, (int, float)):
            color, factor = rows.get("TransparentColor"), rows.get("TransparencyFactor")
            if not (isinstance(color, tuple) and isinstance(factor, (int, float))):
                return None
            stated = 1.0 - sum(color) / len(color) * factor
        return min(1.0, max(0.0, float(stated)))

    @staticmethod
    def _global_settings(fbx: FbxFile) -> Dict[str, Any]:
        """What the file states of itself (``GlobalSettings``), by name."""
        held: Dict[str, Any] = {}
        for block in (fbx.section("GlobalSettings") or {}).get("children", ()):
            if block["name"] == "Properties70":
                held = {
                    row["props"][0].decode("utf-8", "replace"): row["props"][4]
                    for row in block["children"]
                    if len(row["props"]) > 4
                }
        return held

    @staticmethod
    def _upright(held: Mapping[str, Any]) -> Any:
        """What takes the file's space to meters with Z up and -Y to the front, by its
        settings *held* (:meth:`_global_settings`)."""
        turn = np.zeros((3, 3))
        for row, name, sign in ((0, "Coord", 1.0), (2, "Up", 1.0), (1, "Front", -1.0)):
            default = {"Coord": 0, "Up": 2, "Front": 1}[name]
            way = -1.0 if name == "Front" else 1.0
            turn[row, held.get(f"{name}Axis", default)] = sign * held.get(f"{name}AxisSign", way)
        if np.linalg.det(turn) < 0.5:  # left-handed, or no axes at all: as Z up
            turn = np.eye(3)
        place = np.eye(4)
        place[:3, :3] = turn * float(held.get("UnitScaleFactor") or 1.0) / 100.0
        return place

    # ---------------------------------------------------------------- places
    def setting(self, uid: int, name: str) -> Any:
        """Node *uid*'s setting *name* as a vector: the format's default where the
        file states none."""
        value = self.nodes[uid].settings.get(name)
        if isinstance(value, tuple) and len(value) == 3:
            return np.asarray(value, dtype=np.float64)
        return np.ones(3) if name in self._ONE else np.zeros(3)

    def order(self, uid: int) -> str:
        """The axes node *uid* turns about, in order."""
        held = self.nodes[uid].settings
        index = held.get("RotationOrder", 0) if held.get("RotationActive") else 0
        return self.ORDERS[index] if index in range(len(self.ORDERS)) else "XYZ"

    def axes(self, uid: int) -> Tuple[Optional[Any], Optional[Any]]:
        if not self.nodes[uid].settings.get("RotationActive"):
            return None, None
        after, before = (self.setting(uid, name) for name in ("PreRotation", "PostRotation"))
        return (self.turned(after)[0] if np.any(after) else None), (self.turned(before)[0].T if np.any(before) else None)

    def pivots(self, uid: int) -> Tuple[Any, Any, Any, Any]:
        return tuple(self.setting(uid, name) for name in ("RotationPivot", "RotationOffset", "ScalingPivot", "ScalingOffset"))

    def shown(self, uid: int) -> bool:
        return FbxFile._shown(self.nodes[uid].settings.get("Visibility", 1.0))

    def girth(self, uid: int) -> Optional[float]:
        node = self.nodes[uid]
        return (self.GIRTH * node.attribute.get("Size", 100.0) or None) if node.attribute_id is not None else None

    def offset(self, uid: int) -> Optional[Any]:
        """What moves the thing node *uid* draws and nothing under it (its
        geometric transform), or ``None`` where it has none."""
        place = (
            self.moved(self.setting(uid, "GeometricTranslation"))
            @ self.turned(self.setting(uid, "GeometricRotation"))
            @ self.sized(self.setting(uid, "GeometricScaling"))
        )[0]
        return None if np.allclose(place, np.eye(4), atol=1e-9) else place

    def drawn(self, uid: int) -> Any:
        place = self.offset(uid)
        place = np.eye(4) if place is None else place
        looks = self.LOOKS.get(self.nodes[uid].kind)
        return place if looks is None else place @ self.turned(looks)[0].round(12)

    # ---------------------------------------------------------------- motion
    def takes(self) -> List[str]:
        """The file's takes, in its order."""
        return list(self._stacks)

    def curves(self, take: str) -> Dict[int, Dict[str, Dict[int, FbxChannel]]]:
        """What *take* keys: ``{object id: {property: {component: curve}}}``, a
        node's ``Lcl`` properties, a camera's lens, a shape's percent. A property two
        layers key is the first layer's, as FBX plays the first curve of a channel."""
        found: Dict[int, Dict[str, Dict[int, FbxChannel]]] = {}
        by_node = getattr(self, "_driven", None)
        if by_node is None:
            by_node = self._driven = {}
            for target, links in self._under.items():
                for node, prop in links:
                    if prop is not None and self._kinds.get(node) == "AnimationCurveNode":
                        by_node.setdefault(node, []).append((target, prop))
        for layer, _prop in self._under.get(self._stacks.get(take), ()):
            if self._kinds.get(layer) != "AnimationLayer":
                continue
            for node, _prop in self._under.get(layer, ()):
                for target, prop in by_node.get(node, ()):
                    for curve, component in self._under.get(node, ()):
                        arrays = self._curve_arrays.get(curve)
                        if arrays is None or not arrays.get("KeyTime"):
                            continue
                        axis = {"X": 0, "Y": 1, "Z": 2}.get((component or "").rpartition("|")[2], 0)
                        held = found.setdefault(target, {}).setdefault(prop, {})
                        if axis not in held:
                            held[axis] = FbxChannel(arrays, prop, self.ticks)
        return found

    def lens(self, uid: int, curves: Mapping[int, Mapping[str, Any]]) -> Dict[str, Tuple[Any, float]]:
        moves = curves.get(self.nodes[uid].attribute_id) or {}
        found = {"focal": ("FocalLength", 1.0), "focus": ("FocusDistance", 0.001)}
        return {name: (moves[prop][0], by) for name, (prop, by) in found.items() if 0 in (moves.get(prop) or {})}


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

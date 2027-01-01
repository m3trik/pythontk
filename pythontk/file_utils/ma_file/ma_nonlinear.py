# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s bend, twist, flare, squash, sine and wave (``nonLinear``): the deformers a
handle places.

Each moves a point by one formula in its handle's own space, along the handle's Y: with ``c``
the point's Y held between the bounds and ``e`` what it stands past them,

- **bend**: about the point ``1 / curvature`` along X, by ``curvature * c``.
- **twist**: about Y, by an angle that runs from ``startAngle`` to ``endAngle``.
- **flare**: X and Z sized by what runs from ``startFlare`` to ``endFlare``, times one bulge
  of a sine as high as ``curve``.
- **squash**: Y sized by ``1 + factor`` (``1 / (1 - factor)`` below 0), X and Z by what keeps
  the volume where ``expand`` is 1, along a profile (:meth:`MaNonLinear.profile`).
- **sine**: X moved by a sine of Y; **wave**: Y moved by a cosine of how far from Y it stands.

Measured in Maya to its single precision. The node's settings are attributes added to it, so
a node made here is given its own as Maya's tool gives them (:meth:`MaNonLinear.make`).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.axis_deform import AxisDeform
from pythontk.file_utils.ma_file.ma_lattice import MaLattice
from pythontk.file_utils.ma_file.ma_shapes import MaMesh
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaNonLinear:
    """What a ``nonLinear`` node holds.

    Parameters:
        node: The ``nonLinear``.
        kind: Which it is, a key of :attr:`KINDS`.
        handle: The transform that places it.
        shape: Its handle's shape (``deformBend``...).

    Example:
        >>> held = MaNonLinear.of(values, node)
        >>> held.kind, held.settings(values)["curvature"]
        ('bend', 0.5236)
    """

    BOUNDS = ("lowBound", "highBound")
    #: ``{which: its settings}``, as Maya orders them.
    KINDS: Dict[str, Tuple[str, ...]] = {
        "bend": ("curvature", *BOUNDS),
        "twist": ("startAngle", "endAngle", *BOUNDS),
        "flare": ("startFlareX", "startFlareZ", "endFlareX", "endFlareZ", "curve", *BOUNDS),
        "squash": ("factor", "expand", "maxExpandPos", "startSmoothness", "endSmoothness", *BOUNDS),
        "sine": ("amplitude", "wavelength", "offset", "dropoff", *BOUNDS),
        "wave": ("amplitude", "wavelength", "offset", "dropoff", "dropoffPosition", "minRadius", "maxRadius"),
    }
    #: ``{a setting: (its short name, its default, its hard limits, its slider's)}``.
    SETTINGS: Dict[str, Tuple[str, float, Tuple[Optional[float], Optional[float]], Tuple[Optional[float], Optional[float]]]] = {
        "curvature": ("cur", 0.0, (None, None), (-3.14159, 3.14159)),
        "startAngle": ("sa", 0.0, (None, None), (-15, 15)),
        "endAngle": ("ea", 0.0, (None, None), (-15, 15)),
        "startFlareX": ("sfx", 1.0, (None, None), (0, 10)),
        "startFlareZ": ("sfz", 1.0, (None, None), (0, 10)),
        "endFlareX": ("efx", 1.0, (None, None), (0, 10)),
        "endFlareZ": ("efz", 1.0, (None, None), (0, 10)),
        "curve": ("crv", 0.0, (None, None), (-3, 3)),
        "factor": ("fac", 0.0, (None, None), (-10, 10)),
        "expand": ("exp", 1.0, (0, None), (0, 10)),
        "maxExpandPos": ("mp", 0.5, (0.01, 0.99), (None, None)),
        "startSmoothness": ("ss", 0.0, (0, 1), (None, None)),
        "endSmoothness": ("es", 0.0, (0, 1), (None, None)),
        "amplitude": ("amp", 0.0, (None, None), (-5, 5)),
        "wavelength": ("wav", 1.0, (0.1, None), (0.1, 10)),
        "offset": ("off", 0.0, (None, None), (-10, 10)),
        "dropoff": ("dr", 0.0, (-1, 1), (None, None)),
        "dropoffPosition": ("dp", 0.0, (0, 1), (None, None)),
        "minRadius": ("mnr", 0.0, (0, None), (0, 10)),
        "maxRadius": ("mxr", 1.0, (0, None), (0, 10)),
        "lowBound": ("lb", -1.0, (None, 0), (-10, 0)),
        "highBound": ("hb", 1.0, (0, None), (0, 10)),
    }
    #: The one setting a kind has otherwise: a sine's wavelength.
    OWN = {("sine", "wavelength"): ("wav", 2.0, (0.001, None), (0.1, 10))}
    #: The settings that are angles: radians here, degrees in a file.
    ANGLES = ("curvature", "startAngle", "endAngle")

    def __init__(self, node: MaNode, kind: str, handle: MaNode, shape: MaNode):
        self.node, self.kind, self.handle, self.shape = node, kind, handle, shape

    @classmethod
    def setting(cls, kind: str, name: str) -> Tuple[str, float, Tuple[Any, Any], Tuple[Any, Any]]:
        """:attr:`SETTINGS` of *name* as the deformer *kind* has it."""
        return cls.OWN.get((kind, name)) or cls.SETTINGS[name]

    @classmethod
    def shape_type(cls, kind: str) -> str:
        """The node type of the handle's shape of the deformer *kind* (``deformBend``)."""
        return f"deform{kind.capitalize()}"

    @classmethod
    def of(cls, values: MaEval, node: MaNode, part: bool = False) -> Optional["MaNonLinear"]:
        """The deformer *node* is; ``None`` where no handle is wired to it, or it bends some
        of a shape's points alone and *part* does not say that it may."""
        shape, handle = values.source(node, "deformerData"), values.source(node, "matrix")
        if shape is None or handle is None or not values.scene.is_a(handle[0], "transform"):
            return None
        kind = next((kind for kind in cls.KINDS if shape[0].type == cls.shape_type(kind)), None)
        if kind is None or (values.get(node, "bindToOriginalGeometry") if part else not MaLattice.bends_all(values, node)):
            return None
        return cls(node, kind, handle[0], shape[0])

    def settings(self, values: MaEval) -> Dict[str, float]:
        """What it is set to now, angles in radians."""
        return {name: values.number(self.node, name, self.setting(self.kind, name)[1]) for name in self.KINDS[self.kind]}

    @classmethod
    def make(cls, ma: MaText, name: str, kind: str, handle: MaNode, settings: Mapping[str, Any]) -> MaNode:
        """A deformer of *kind* that the transform *handle* places, its handle's shape under
        it, wired as Maya's tool wires one.

        Parameters:
            ma: The scene it is made in.
            name: What the node is called.
            settings: ``{a setting: its value, or its value at each frame}``, angles in
                radians: the first is set. A bound past where Maya's own tool lets one be set
                (a bend that begins past the handle) is added with no such limit, as the
                deformer itself has none.
        """
        node = ma.make("nonLinear", name)
        shape = ma.make(cls.shape_type(kind), f"{handle.name}Shape", handle, 'setAttr -k off ".v"')
        for setting in cls.KINDS[kind]:
            short, default, hard, soft = cls.setting(kind, setting)
            held = np.asarray(settings.get(setting, default), "f8").ravel()
            low, high = (None if a is None or worst(held) * sign < a * sign else a for a, worst, sign in ((hard[0], np.min, 1), (hard[1], np.max, -1)))
            said = [f"-dv {default:g}" if default else ""]
            said += [f"-{flag} {value:g}" for flag, value in (("min", low), ("max", high), ("smn", soft[0]), ("smx", soft[1])) if value is not None]
            angle = setting in cls.ANGLES
            ma.say(node, " ".join(filter(None, [f'addAttr -is true -ci true -k true -sn "{short}" -ln "{setting}"', *said, f'-at "{"doubleAngle" if angle else "double"}"'])))
            first = float(math.degrees(held[0]) if angle else held[0])
            if first != default:
                ma.put(node, short, first, flags="-k on")
            ma.wire(node, short, shape, short)  # the shape works out what the deformer bends by
        if ma.canon(handle, "sml") not in handle.sources:  # one handle may place several: it shows by the first
            ma.wire(node, "msg", handle, "sml")
        ma.wire(shape, "dd", node, "dd")
        ma.wire(handle, "wm", node, "ma")
        return node

    # ------------------------------------------------------------------ the formulas
    @classmethod
    def deform(cls, kind: str, points: Any, settings: Mapping[str, float]) -> Any:
        """Where *points* (a row each, in the handle's own space) stand, deformed whole."""
        at = np.asarray(points, "f8").reshape(-1, 3)
        x, y, z = at.T
        held = {name: float(settings.get(name, cls.setting(kind, name)[1])) for name in cls.KINDS[kind]}
        if kind == "wave":
            return np.stack([x, y + cls._wave(np.hypot(x, z), held), z], 1)
        low, high = held["lowBound"], held["highBound"]
        c = np.minimum(np.maximum(y, low), high)
        e, share = y - c, (c - low) / (high - low) if high > low else np.zeros_like(c)
        if kind == "bend":
            half = held["curvature"] * c / 2.0
            sin, cos = np.sin(2.0 * half), np.cos(2.0 * half)
            over = np.divide(np.sin(half), half, out=np.ones_like(half), where=np.abs(half) > 1e-12)
            # of 1 / curvature, by half the angle: nothing divides by a curvature of none
            across, along = c * over * np.sin(half), c * over * np.cos(half)
            return np.stack([across + x * cos + e * sin, along - x * sin + e * cos, z], 1)
        if kind == "twist":
            angle = held["startAngle"] + (held["endAngle"] - held["startAngle"]) * share
            return np.stack([x * np.cos(angle) - z * np.sin(angle), y, x * np.sin(angle) + z * np.cos(angle)], 1)
        if kind == "flare":
            bulge = 1.0 + held["curve"] * np.sin(np.pi * share)
            wide, deep = ((held[f"startFlare{a}"] + (held[f"endFlare{a}"] - held[f"startFlare{a}"]) * share) * bulge for a in "XZ")
            return np.stack([x * wide, y, z * deep], 1)
        if kind == "squash":
            tall = 1.0 + held["factor"] if held["factor"] >= 0.0 else 1.0 / (1.0 - held["factor"])
            wide = 1.0 / (1.0 + 2.0 * held["expand"] * (math.sqrt(tall) - 1.0) * cls.profile(share, held))
            return np.stack([x * wide, c * tall + e, z * wide], 1)
        moved = held["amplitude"] * np.sin(2.0 * np.pi * (c + held["offset"]) / held["wavelength"])
        far, drop = np.abs(c) / (max(-low, high) or 1.0), held["dropoff"]
        return np.stack([x + moved * (1.0 - drop * far if drop >= 0.0 else 1.0 + drop * (1.0 - far)), y, z], 1)

    @staticmethod
    def profile(share: Any, held: Mapping[str, float]) -> Any:
        """How much of a squash's swell stands at *share* of the way up it: none at its ends,
        all at ``maxExpandPos``. Each half is half an ellipse where its smoothness ``s`` is 0
        and a cosine where it is 1; between, the two in those shares, the ellipse that of a
        circle of radius ``1 + s`` lowered to end where it does."""
        t = np.asarray(share, "f8") ** (math.log(0.5) / math.log(held["maxExpandPos"]))
        off = 2.0 * t - 1.0
        s = np.where(off < 0.0, held["startSmoothness"], held["endSmoothness"])
        inner = np.sqrt((1.0 + s) ** 2 - 1.0)
        arc = (np.sqrt(np.maximum((1.0 + s) ** 2 - off**2, 0.0)) - inner) / (1.0 + s - inner)
        return (1.0 - s) * arc + s * np.cos(np.pi * off / 2.0) ** 2

    @staticmethod
    def _wave(out: Any, held: Mapping[str, float]) -> Any:
        """How far a wave lifts what stands *out* from its axis."""
        reach = max(held["maxRadius"] - held["minRadius"], 0.0)
        q = np.minimum(np.maximum(out - held["minRadius"], 0.0), reach)
        t, peak, drop = q / (reach or 1.0), held["dropoffPosition"], held["dropoff"]
        rising = np.abs(t - peak) / np.where(t < peak, peak or 1.0, (1.0 - peak) or 1.0)
        fade = 1.0 - drop * rising if drop >= 0.0 else -drop * rising
        return held["amplitude"] * np.cos(2.0 * np.pi * (q + held["offset"]) / held["wavelength"]) * fade

    def moved(self, values: MaEval, points: Any) -> Any:
        """Where *points* (a row each, in the world) stand, deformed as it is now."""
        frame = np.array(values.world(self.handle), "f8").reshape(4, 4)
        rows = np.column_stack((points, np.ones(len(points))))
        bent = self.deform(self.kind, (rows @ np.linalg.inv(frame))[:, :3], self.settings(values))
        bent = (np.column_stack((bent, rows[:, 3])) @ frame)[:, :3]
        return points + values.number(self.node, "envelope", 1.0) * (bent - points)


class MaNonLinears:
    """The ``nonLinear`` deformers of one scene, and which are a deform along an axis of an
    object (``AxisDeform``).

    Parameters:
        values: The scene's values.
        span: The first and last frame it plays, if any.
        apart: ``apart(a transform, another)``: whether anything moves one against the other.
        center: ``center(a transform)``: where its own point stands in its space.
    """

    def __init__(self, values: MaEval, span: Optional[Tuple[float, float]], apart: Callable[[MaNode, MaNode], bool], center: Callable[[MaNode], Sequence[float]]):
        self.values, self.span, self._apart, self._center = values, span, apart, center
        self.held: Dict[int, MaNonLinear] = {}
        #: ``{a nonLinear's id: {a mesh shape's id: the deform it is there}}``, each that is one
        #: on every mesh it moves, on every frame, by keys of its own if any. Its factor is one number where it holds
        #: still; where it plays, the bounds hold still (``AxisDeform.played``).
        self.axes: Dict[int, Dict[int, AxisDeform]] = {}
        self._meshes: Optional[List[Tuple[MaNode, Any]]] = None
        for node in values.scene.nodes.values():
            told = node.type == "nonLinear" and not any(plug.startswith("weight") for plug in node.sources)
            held = MaNonLinear.of(values, node, part=True) if told else None
            if held is not None:
                self.held[node.id] = held
        for uid, held in self.held.items():
            axes = self._along(held)
            if axes:
                self.axes[uid] = axes

    def about(self, held: MaNonLinear) -> Optional[MaNode]:
        """The object whose axis *held* works along."""
        above = held.handle.parents
        return self.values.scene.nodes[above[0]] if len(above) == 1 else None

    def _bare(self, held: MaNonLinear) -> bool:
        """Whether *held*'s handle says nothing but where it stands, by a name it would be
        given again, and all of the deform is given on every frame."""
        values, handle, node = self.values, held.handle, held.node
        kept = ("matrix", "translate", "rotate", "scale", "shear", "visibility", "offsetParentMatrix", "inheritsTransform")
        if handle.name != f"{node.name}Handle" or handle.children != [held.shape.id] or values.given(handle):
            return False
        if any(plug.startswith(kept) for plug in handle.sources) or values.source(node, "envelope") is not None:
            return False
        shown = values.get(handle, "visibility"), values.get(handle, "inheritsTransform")
        return values.number(node, "envelope", 1.0) == 1.0 and all(on is None or bool(on) for on in shown)

    def _along(self, held: MaNonLinear) -> Dict[int, AxisDeform]:
        values, about = self.values, self.about(held)
        if held.kind not in AxisDeform.KINDS.values() or about is None or values.scene.is_a(about, "joint") or not self._bare(held):
            return {}
        if any(values.source(held.node, name) is not None and values.keyed(held.node, name) is None for name in held.KINDS[held.kind]):
            return {}  # something drives it: each of its numbers is one there too
        found = AxisDeform.axis_of(held.kind, values.matrix(held.handle, "matrix"), self._center(about))
        return self._read(held, about, *found) if found else {}

    def _read(self, held: MaNonLinear, about: MaNode, method: str, axis: str) -> Dict[int, AxisDeform]:
        values, out = self.values, {}
        along = AxisDeform(method, axis, 0.0).along
        for shape, mesh in self._worn():
            if held.node not in mesh.deforms:
                continue
            before = [self.held.get(step.id) for step in mesh.order[: mesh.order.index(held.node)]]
            if None in before or len(shape.parents) != 1 or not mesh.points:
                return {}
            on = values.scene.nodes[shape.parents[0]]
            still = not self._apart(on, about) and not any(self._plays(step, about) for step in before)
            frames = [None] if self.span is None or (still and not self._plays(held, about)) else range(int(self.span[0]), int(self.span[1]) + 1)
            reach, rows, was = [], [], values.frame
            for frame in frames:
                if frame is not None:
                    values.go(float(frame))
                rows.append(held.settings(values))
                if not reach or not still:
                    reach.append(self._reach(mesh.points, on, about, before, along))
            values.go(was)
            settings = {name: np.array([row[name] for row in rows]) for name in rows[0]}
            low, high = np.array(reach).T
            told = AxisDeform.read(method, axis, settings, low, high)
            if told is None:
                return {}
            if np.ptp(told.factor) <= AxisDeform.NEAR * max(1.0, float(np.abs(told.factor).max())):
                told = told._replace(factor=float(np.mean(told.factor)))
            elif any(values.source(held.node, bound) is not None for bound in held.BOUNDS):
                return {}  # no key of its own gives the factor
            out[shape.id] = told
        return out

    def _worn(self) -> List[Tuple[MaNode, Any]]:
        """Each mesh shape a ``nonLinear`` may move, and its mesh."""
        if self._meshes is None:
            values = self.values
            shapes = [n for n in values.scene.nodes.values() if n.type == "mesh" and n.parents and n.sources.get("inMesh") and not values.get(n, "intermediateObject")]
            read = [(shape, MaMesh.of(values, shape)) for shape in shapes]
            self._meshes = [(shape, mesh) for shape, mesh in read if mesh is not None]
        return self._meshes

    def _plays(self, held: MaNonLinear, about: MaNode) -> bool:
        """Whether anything sets what *held* is set to, or moves its handle against *about*."""
        node = held.node
        return any(self.values.source(node, name) is not None for name in (*held.KINDS[held.kind], "envelope")) or self._apart(held.handle, about)

    def _reach(self, points: Any, on: MaNode, about: MaNode, before: Sequence[MaNonLinear], along: int) -> Tuple[float, float]:
        """How far the mesh *points* of the transform *on* reach along an axis of *about*,
        moved by what comes *before*."""
        def onto(rows: Any, frame: Any) -> Any:
            return rows @ frame[:3, :3] + frame[3, :3]

        world, own = (np.array(self.values.world(node), "f8").reshape(4, 4) for node in (on, about))
        if before:
            at = onto(np.asarray(points, "f8")[:, :3], world)
            for step in before:
                at = step.moved(self.values, at)
            at = onto(at, np.linalg.inv(own))[:, along]
        else:
            at = onto(np.asarray(points, "f8")[:, :3], world @ np.linalg.inv(own))[:, along]
        return float(at.min()), float(at.max())

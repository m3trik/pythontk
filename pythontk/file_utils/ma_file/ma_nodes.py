# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s transforms: where each stands, how it moves, what it draws and wears.

:class:`MaNodes` is :class:`pythontk.PlacedNodes` read from the scene's text, with no Maya. A
channel a key curve drives keeps its keys; one a rig drives is sampled, on the frames where
something that drives it moves.
"""

import functools
import math
import re
import struct
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_bendy_bones import MaBendyBone
from pythontk.file_utils.ma_file.ma_blend_shape import MaBlendShape
from pythontk.file_utils.ma_file.ma_clips import MaClip, MaClips
from pythontk.file_utils.ma_file.ma_colors import MaColors
from pythontk.file_utils.ma_file.ma_deform_numbers import MaDeformNumbers
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_humanik import MaHumanIk
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.lattice_keys import LatticeKeys
from pythontk.file_utils.ma_file.ma_lattice import MaLattice
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_lights import MaLights
from pythontk.file_utils.ma_file.ma_many_shapes import MaManyShapes
from pythontk.file_utils.ma_file.ma_materials import MaMaterials
from pythontk.file_utils.ma_file.ma_nonlinear import MaNonLinears
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_reach import MaReach
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_rivets import MaRivet
from pythontk.file_utils.ma_file.ma_shaders import MaShaders
from pythontk.file_utils.ma_file.ma_shading import MaShading
from pythontk.file_utils.ma_file.ma_shape_weights import MaShapeWeights
from pythontk.file_utils.ma_file.ma_stack import MaStack
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh, MaSkin
from pythontk.file_utils.ma_file.ma_smooth import MaSmooth
from pythontk.file_utils.ma_file.ma_surface import MaSurface
from pythontk.file_utils.ma_file.ma_time_editor import MaTimeEditor
from pythontk.file_utils.ma_file.ma_text import MaNode, MaNodeTypes, MaText
from pythontk.file_utils.ma_file.ma_turns import MaTurnCurve
from pythontk.file_utils.placed_nodes import AnimationLayer, NodeChannel, PlacedNodes
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.key_curve import CurveKey, KeyCurve
from pythontk.math_utils.key_curve_range import CurveRange
from pythontk.math_utils.scene_crossing import SceneCrossing

Place = Tuple[List[float], List[float], List[float]]
#: What is read on each frame gone to: ``{frame: [(where it is put, what reads it)]}``.
Due = Dict[float, List[Tuple[List[Any], Callable[[], Any]]]]


class _Asked(NamedTuple):
    """A channel to be told by what was read of it on each frame something moves it."""

    uid: int
    prop: str
    axis: int
    frames: List[float]
    #: What was read on each: the number, or a whole :data:`Place`.
    taken: List[Any]
    #: Which part of the place, where one was read.
    part: Optional[int] = None
    #: Whether it is a switch, which turns and slides nowhere between.
    steps: bool = False


class MaReplay(NamedTuple):
    """What one rule states of a file at each frame something moves it (:meth:`MaNodes.replays`)."""

    frames: List[int]
    #: What it states at each of *frames*.
    said: List[Any]
    #: The key curves behind it, as they were set, on frames: values as a file shows them.
    keys: List[KeyCurve]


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
        #: The curve shapes it draws (``nurbsCurve``, ``bezierCurve``), where it draws only curves (a ``Curve``).
        self.curves: List[MaNode] = []
        #: The surfaces it draws (a ``Surface``), :attr:`shape` the first; and whether that is told
        #: by a cage of its points, as a mesh is (``MaNurbsSurface.caged``).
        self.surfaces: List[MaNode] = []
        self.caged = False
        #: The locator it is drawn by, where it draws nothing else (a ``Null``).
        self.locator: Optional[MaNode] = None
        #: The light it draws, where a statement holds one of its type (a ``Null`` too: ``MaLights``).
        self.light: Optional[MaNode] = None
        self.geometry_id: Optional[int] = None
        #: The materials it wears and, where it wears several, the one of each face.
        self.material_ids: List[int] = []
        self.faces: Dict[int, int] = {}
        #: Its place is told whole, off its world, for it stands by more than its channels.
        self.composed = False
        #: A network moves it from where its channels stand it, by its offset parent
        #: matrix (``MaEval.stacked``): it lands by that, and what it plays is :attr:`MaNodes.solved`.
        self.stacked = False
        #: It takes nothing of what it hangs under, and a skin alone places what it holds:
        #: it is told by its channels, which place it in the world (``MaNodes._ride``).
        self.rides = False
        #: It takes nothing of what it hangs under, and no skin places what it holds alone:
        #: told by its channels, which place it in the world (or whole, by where it stands
        #: there: :attr:`composed`), it stands at the root here as in the other app, where
        #: nothing takes nothing of its parent, and names what it hangs under in the file
        #: (:attr:`named`, ``MaNodes._ride``).
        self.free = False
        self.named: Optional[int] = None
        #: It is free though the file has it take its parent's place (``MaNodes._lifted``).
        self.lifted = False
        #: The still offset parent matrix between it and what it hangs under (4 x 4, its
        #: columns the axes): told apart, so its channels are its own (``MaNodes._ride``).
        self.within: Any = None
        self.keeps_size = False
        self.last: Optional[List[float]] = None  # the angles it was last told at

    @property
    def is_joint(self) -> bool:
        return self.kind == "Joint"

    @property
    def shaped(self) -> bool:
        """Whether it draws a mesh, or the lattice of a deformer or the cage of a surface, whose
        points others move."""
        return self.kind == "Mesh" or self.kind == "Lattice" and self.shape is not None or self.caged

    @property
    def drawn(self) -> Optional[MaNode]:
        """The shape that holds what is said of all it draws: its mesh, its camera, the first
        of its curves (the one a curve object's data is named for), its light."""
        return self.shape or next(iter(self.curves), self.light)


class MaNodes(PlacedNodes):
    """The transforms under *roots* of the scene *values* works out.

    Parameters:
        values: The scene, at the frame it was saved on.
        roots: The transforms to take, with what hangs under them.
        span: The frames whose motion to read; ``None`` for a still.
        unsent: The ways down to what is not taken, nor anything below it.
        plain: The node types that return as a plain transform whatever type they are
            (:meth:`node_type`): a rig's apparatus, which its record writes back.
        faults: Holds a fault to the mesh, the skin or what plays it is met at.

    Example:
        >>> nodes = MaNodes(MaEval(MaText.load("O:/rig.ma")), roots, (1, 120))
        >>> nodes.world(uid)                       # where it rests, in centimeters
        >>> nodes.curves(nodes.TAKE).get(uid, {})  # {setting: {component: its curve}}
    """

    TAKE = "Take 001"
    #: The take of the keys that play nothing where they are (:attr:`muted`).
    MUTED = "muted"
    AXES = "XYZ"
    SHOWN, WEIGHT = "visibility", "weight"
    ENDS = True
    ORDERS = tuple(order.upper() for order in MaMatrix.ORDERS)
    #: What Maya draws along a path where a person keys it, under its curve's shape: no nodes of theirs.
    MARKERS = ("positionMarker", "orientationMarker")
    #: The attribute types one key curve can drive.
    NUMBERS = frozenset(("Boolean", "Int", "Long", "Short", "Byte", "enum", "Double", "Float", "angle", "distance", "time"))
    #: The attributes of a DAG node that follow what is above it.
    STANDS = re.compile(r"world|parent(?:Inverse)?Matrix")
    #: Maya's infinity modes.
    #: What a transform turns about and how far that is moved, then the same of its size.
    PIVOTS = ("rotatePivot", "rotatePivotTranslate", "scalePivot", "scalePivotTranslate")
    #: How far two pivots may stand apart and be one point, of their reach.
    ONE_POINT = 1e-9
    #: How near a number the file states stands to another and is it (a matrix's to the
    #: identity's, a point's move to none): what double precision leaves of them.
    SAME_NUMBER = 1e-9

    def __init__(
        self,
        values: MaEval,
        roots: Sequence[MaNode],
        span: Optional[Tuple[float, float]] = None,
        unsent: Collection[Tuple[int, ...]] = (),
        plain: Collection[str] = (),
        faults: Optional[Containment] = None,
        parted: Collection[int] = (),
    ):
        super().__init__()
        self.faults = faults or Containment(strict=True)
        self._unsent, self._plain, self._parted = unsent, frozenset(plain), parted
        self.values, self.scene, self.span = values, values.scene, span
        #: The clips a person parked beside what plays (``MaKeyStash``), each as a take by a
        #: name of its own: it lands beside the scene's, and plays nothing.
        self.parked: Dict[str, Any] = {}
        #: The clips the scene keeps by name and does not play (``MaClip``), each as a take likewise.
        self.clips: Dict[str, Any] = {}
        #: The keys of each channel that is muted, which play nothing (``MaMutes.lift``): the take :attr:`MUTED`.
        self.muted: Sequence[Mapping[str, Any]] = ()
        self.fps = self.ticks = float(values.fps)
        self.own_fps = self.fps / values.pace
        self.upright = np.array(SceneCrossing(values.up, "cm").matrix)  # worked out in centimeters
        #: The first of each node's places (an instanced node has several).
        self.of_node: Dict[int, int] = {}
        #: The mesh worked out of each mesh node, and its skin.
        self.meshes: Dict[int, MaMesh] = {}
        self._shaped: Dict[int, List[Any]] = {}  # what `shapes` worked out, by the shape's id
        self._stacks: Dict[int, MaStack] = {}  # and what `stack` did
        self._bent: Dict[int, bool] = {}  # what `bent` did, by the node
        self.skinned: Dict[int, MaSkin] = {}
        #: ``{blend shape target: (its blendShape, the plug of its weight)}``, by the id
        #: :meth:`curves` names it with.
        self.targets: Dict[int, Tuple[MaNode, str]] = {}
        self._groups: Dict[int, str] = {}  # where each keeps its shapes: apart for each mesh it moves
        #: By target: each plug of its blend shape that plays how much of it that gives (:meth:`_scaled`).
        self.scaled_by: Dict[int, List[str]] = {}
        self._by_path: Dict[str, int] = {}
        self._called: Dict[str, Dict[int, str]] = {}  # what `called` worked out, by the kind of node
        self._settings: Dict[int, Dict[str, Any]] = {}
        self._origins: Dict[int, Optional[Tuple[Any, Any]]] = {}
        self._chains = MaIk.chains(values)
        self._snapped = {solve.handle.id: solve for solve in self._chains.values() if solve.snaps}
        self._spans: Dict[int, Set[int]] = {}
        self._stood: Tuple[Optional[float], Dict[int, Place]] = (None, {})
        self._played: Optional[Dict[int, Dict[str, Dict[int, NodeChannel]]]] = None
        self._beside: Dict[str, Tuple[Any, Dict[int, Dict[str, Dict[int, NodeChannel]]]]] = {}  # {a take beside it: (its rows, what they do)}
        #: Each node with keys of its own under a solve, a handle its solver stands
        #: (``MaIk.snaps``), or one mixed with a constraint (``MaEval.mixed``), told with the
        #: curves; and each its offset parent matrix moves, keys or none. Its own are in those,
        #: for a reader that builds the solve over them; one that does not takes what the rig
        #: plays of it (:meth:`play_solves`), which is worked out for those it asks for alone.
        self.solved: Set[int] = set()
        #: ``{node: {setting or number: its axes}}``: what a rig plays of each that no curve of
        #: :meth:`curves` tells, for a record of it says so (:attr:`rigged`): the node stands
        #: there as the file was saved, until it is asked for (:meth:`play_solves`).
        self.standing: Dict[int, Dict[str, Set[int]]] = {}
        #: What asks how each of both is played, where that was not yet: a node's place, by the
        #: node, or a number a record sets, by the part of the rig it is (:attr:`rigged`).
        self._waits: Dict[Union[int, str], List[Callable[[Due, List[_Asked]], None]]] = {}
        self._solves_play: Dict[int, Dict[str, Dict[int, Optional[NodeChannel]]]] = {}  # and what was worked out, None of one it holds still
        self._told: Set[int] = set()  # those told by their solve (:meth:`play_solves`)
        self._alone, self._rigged = False, None
        self._sized_by_rig: Optional[Dict[int, Any]] = None  # :meth:`sizes_seen`
        self._limits_led: Dict[int, Dict[str, Tuple[List[int], List[float]]]] = {}  # :meth:`limits_led`
        #: ``{node: its channels}`` animation layers play that :meth:`curves` tells as one.
        self.merged: Dict[str, List[str]] = {}
        #: The name of each animation layer that plays a channel here (:meth:`_layered`).
        self.layers_played: Set[str] = set()
        #: Called with ``(how many, of how many)`` at each frame :meth:`curves` works out.
        self.tick: Optional[Callable[[int, int], Any]] = None
        #: ``{an ffd's id: its lattice}``, each whose points the file states; and by its own
        #: shape's id, each lattice that bends nothing.
        self.lattices: Dict[int, MaLattice] = {}
        self._lattice_parts: Dict[int, Tuple[int, str]] = {}
        self._unsent = frozenset(self._unsent) | self._read_lattices()
        #: ``{node: the one whose mesh it draws}`` of each place but the first of a mesh a skin,
        #: a lattice or the like bends: Maya draws it in each as it is bent in the first.
        self.shows: Dict[int, int] = {}
        #: The bends, twists and the like (``nonLinear``) of the scene. The handle of one that
        #: works along an axis of what it hangs under is not taken: that object is its place.
        self.nonlinears = MaNonLinears(values, span, lambda a, b: not self._still_beside(a, b), self._center)
        self._unsent |= {tuple(chain) for uid in self.nonlinears.axes for chain in self.scene.chains(self.nonlinears.held[uid].handle.id)}
        for node in roots:
            for chain in self.scene.chains(node.id)[:1]:
                self._hang(chain)
        self._set_aside()
        self._show()
        self._bind()
        self._stand_over()
        self._move_twice()
        self._ride()
        self._stack()

    @property
    def alone(self) -> bool:
        """Whether these nodes land with no rig built over them: each then plays its own
        curves (:meth:`curves`), so what a rig sets or reads of it asks nothing of it, and
        what an offset parent matrix makes of a joint is told as its own."""
        return self._alone

    @alone.setter
    def alone(self, alone: bool) -> None:
        if alone == self._alone:
            return
        self._alone = alone
        self._settings.clear()
        self._forget()
        for held in self.nodes.values():
            held.keeps_size, held.last = held.parent is not None and self.values.keeps_scale(held.node), None
        self._set_aside()
        self._stack()

    @property
    def rigged(self) -> Optional[Callable[[MaNode, str], Optional[str]]]:
        """What tells the part of the rig to be built over these nodes a plug of a node is, where
        a record of it plays that plug (``MaRigReading.plays``): :meth:`curves` leaves such a
        channel to it (:attr:`standing`), and works out each other that something sets."""
        return self._rigged

    @rigged.setter
    def rigged(self, rigged: Optional[Callable[[MaNode, str], Optional[str]]]) -> None:
        if rigged is self._rigged:
            return
        self._rigged = rigged
        self._forget()
        self._stack()

    def _forget(self) -> None:
        """Forget what plays: it is told another way from here on."""
        self._played = self._sized_by_rig = None
        for told in (self._beside, self.solved, self.standing, self._waits, self._solves_play, self._limits_led):
            told.clear()

    # ------------------------------------------------------------------ the tree
    def _stack(self) -> None:
        """Name each node its offset parent matrix moves among the :attr:`solved`: what it
        plays there is told with the curves, and a scene with none still stands it there."""
        self.solved.update(uid for uid, held in self.nodes.items() if held.stacked)

    def _hang(self, chain: List[int]) -> None:
        """Take the node *chain* leads to, its parents first, and all below each."""
        for depth in range(1, len(chain) + 1):
            held = [(chain[:depth], "".join(f"|{self.scene.nodes[uid].name}" for uid in chain[:depth]))]
            while held:  # no recursion: a chain may be a thousand deep
                way, path = held.pop()
                node = self.scene.nodes[way[-1]]
                if path not in self._by_path and self._take(node, path, way) is not None:
                    held += [([*way, kid], f"{path}|{self.scene.nodes[kid].name}") for kid in reversed(node.children)]

    def _take(self, node: MaNode, path: str, chain: List[int]) -> Optional[int]:
        """Take *node* alone, under its parent where that is taken."""
        scene = self.scene
        if not scene.is_a(node, "transform") or scene.is_a(node, "constraint") or node.type == "ikEffector" or tuple(chain) in self._unsent:
            return None
        if len(chain) > 1 and scene.is_a(scene.nodes[chain[-2]], "shape") and any(scene.nodes[kid].type in self.MARKERS for kid in node.children):
            return None
        parent = self._by_path.get(path.rpartition("|")[0])
        uid = max(self.nodes, default=0) + 1
        held = self.nodes[uid] = MaPlaced(uid, node, path, scene.chains(node.id).index(chain))
        held.name = self.given(node)
        self._by_path[path], held.parent = uid, parent
        if parent is not None:
            self.nodes[parent].children.append(uid)
        self.of_node.setdefault(node.id, uid)
        self.faults.step(("drawn", uid), f"What {held.name} draws could not be read: it arrives as a group", self._read_drawn, held, chain, instead=self._draws_nothing)
        held.stacked = self.values.stacked(node) is not None and not self._is_composed(node, moved=False)
        held.composed = not held.stacked and self._is_composed(node)
        held.keeps_size = parent is not None and self.values.keeps_scale(node)
        return uid

    @staticmethod
    def _draws_nothing(held: MaPlaced, _chain: List[int]) -> None:
        held.kind, held.shape, held.curves, held.locator, held.light, held.geometry_id = "Null", None, [], None, None, None
        held.surfaces, held.caged = [], False

    def _read_drawn(self, held: MaPlaced, chain: List[int]) -> None:
        """Tell of *held*, taken through *chain*, what it is by what it draws, and what that wears."""
        scene, node = self.scene, held.node
        own = next(iter(MaManyShapes.things(self.values, node)), [])
        curves = bool(own) and scene.is_a(own[0], "nurbsCurve")  # a bezierCurve is one
        if scene.is_a(node, "joint"):  # a joint of any type (a HumanIK control's) turns from an orient
            held.kind, held.curves = "Joint", own if curves else []
        elif own and own[0].type in ("mesh", "camera"):
            held.kind, held.shape = own[0].type.capitalize(), own[0]
        elif node.id in self._lattice_parts:
            held.kind, lattice = "Lattice", self.lattice(held.uid)
            if lattice[1] != "rest":  # whose points something may move, as a mesh's (:meth:`mesh`)
                held.shape = lattice[0].lattice
                held.geometry_id = held.shape.id
        elif curves:
            held.kind, held.curves = "Curve", own
            if all(self.values.get(shape, "aiRenderCurve") for shape in own):  # each has a thickness
                held.kind = "Strands"
                shaders = (self.values.source(shape, "aiCurveShader") for shape in own)
                held.material_ids = list(dict.fromkeys(source[0].id for source in shaders if source))
        elif own and scene.is_a(own[0], "nurbsSurface"):
            held.kind, held.shape, held.surfaces = "Surface", own[0], own
            held.caged = MaNurbsSurface.caged(self.values, held.shape)
        elif own and own[0].type in LightFactors.lights(MaLights.HOST):
            held.light = own[0]
        elif own and scene.is_a(own[0], "locator"):
            held.locator = own[0]
        if held.kind in ("Mesh", "Surface"):
            held.geometry_id = held.shape.id
            materials, held.faces = self.worn(held.shape, [*chain, held.shape.id])
            held.material_ids = [material.id for material in materials]
            for shape in held.surfaces[1:]:
                materials = [material.id for material in self.worn(shape, [*chain, shape.id])[0]]
                held.material_ids = list(dict.fromkeys((*held.material_ids, *materials)))

    def _is_composed(self, node: MaNode, apart: bool = True, moved: bool = True) -> bool:
        """Whether *node* stands by more than its own channels; with *apart* off, but for
        taking nothing of what it hangs under; with *moved* off, but for its offset parent
        matrix."""
        values = self.values
        if moved and values.source(node, "offsetParentMatrix") is not None or (self.scene.is_a(node, "joint") and any(values.three(node, "shear"))):
            return True  # a shear of any other rides its node (:meth:`carried`)
        if not moved:
            return bool(apart and node.parents and not values.get(node, "inheritsTransform"))
        still = zip(values.matrix(node, "offsetParentMatrix"), MaMatrix.IDENTITY)
        return any(abs(a - b) > self.SAME_NUMBER for a, b in still) or bool(apart and node.parents and not values.get(node, "inheritsTransform"))

    PLACES = MaEval.PLACES

    def _read_lattices(self) -> Set[Tuple[int, ...]]:
        """Read each ``ffd``'s lattice (:attr:`lattices`), and say which transform is which of
        its parts (:meth:`lattice`); return the way down to each rest that always stands where
        its lattice does (:meth:`_together`): it is not taken apart from its lattice."""
        scene, whole = self.scene, set()
        for node in scene.nodes.values():
            if node.type != "ffd":
                continue
            held = MaLattice.of(self.values, node, part=True)
            if held is None:
                continue
            points, rest = (scene.nodes[shape.parents[0]] for shape in (held.lattice, held.base))
            if held.idle(self.values):  # its lattice is one by itself, below
                whole.update(tuple(chain) for chain in scene.chains(rest.id) if self._together(points, rest, held))
                continue
            self.lattices[node.id] = held
            # A skin carries the points where its joints go, and the rest stays.
            together = not any(step.type == "skinCluster" for step in held.deforms) and self._together(points, rest, held)
            if not together:
                held.keys = LatticeKeys.read(self._said_of(held), held)
            self._lattice_parts[points.id] = (node.id, "whole" if together else "points")
            if together:
                whole.update(tuple(chain) for chain in scene.chains(rest.id))
            else:
                self._lattice_parts[rest.id] = (node.id, "rest")
        for shape in scene.nodes.values():
            if shape.type != "lattice" or not shape.parents or shape.parents[0] in self._lattice_parts or self.values.get(shape, "intermediateObject"):
                continue
            held = MaLattice.alone(self.values, shape)
            if held is not None:
                held.spread = 1.0, 1.0, 1.0
                held.keys = LatticeKeys.read(self._said_of(held), held)
                self.lattices[shape.id] = held
                self._lattice_parts[shape.parents[0]] = (shape.id, "whole")
        return whole

    def _said_of(self, held: MaLattice) -> Dict[str, Any]:
        """What the keyed lattice *held* may have been told from says of itself."""
        return {name: self.values.get(held.lattice, name) for name in (*LatticeKeys.KINDS, *LatticeKeys.COUNTS)}

    def _together(self, points: MaNode, rest: MaNode, lattice: MaLattice) -> bool:
        """Whether the rest *rest*, holding nothing but its shape, always stands where its
        lattice *points* does: beside it, neither moved by anything, or under it. That of a keyed
        lattice (``LatticeKeys``) may be wider than it, whatever it is called; any other is named
        as its lattice is (``MaLattice.rest_name``): one a person named is a node of its own.
        Says how *lattice* is told so (``MaLattice.spread``, ``keys``)."""
        if len(rest.children) != 1:
            return False
        under = rest.parents == [points.id]
        if not (under or points.parents == rest.parents):
            return False
        if any(plug.startswith(self.PLACES) for node in (rest, *(() if under else (points,))) for plug in node.sources):
            return False
        frames = [np.array(self.values.matrix(node, "matrix"), "f8").reshape(4, 4) for node in (rest, points)]
        wide = frames[0] if under else frames[0] @ np.linalg.inv(frames[1])  # the rest, in its lattice's own frame
        spread = tuple(np.diag(wide)[:3].tolist())
        near = 1e-5
        if np.abs(wide - np.diag([*spread, 1.0])).max() > near or min(spread) < 1.0 - near:
            return False
        if max(spread) > 1.0 + near:
            lattice.keys = LatticeKeys.read(self._said_of(lattice), lattice, spread)
            lattice.spread = spread if lattice.keys is not None else None
            return lattice.keys is not None
        if rest.name != MaLattice.rest_name(points.name):
            return False
        lattice.spread = 1.0, 1.0, 1.0
        lattice.keys = LatticeKeys.read(self._said_of(lattice), lattice)
        return True

    def lattice(self, uid: int) -> Optional[Tuple[MaLattice, str]]:
        """The lattice node *uid* is part of, and which part: ``"points"`` (the lattice that
        bends), ``"rest"`` (its base), or ``"whole"`` (the lattice, its rest standing with it,
        which is not taken); ``None`` for any other node."""
        held = self._lattice_parts.get(self.nodes[uid].node.id)
        return (self.lattices[held[0]], held[1]) if held else None

    def weighed(self, node: MaNode, plug: str = "envelope") -> int:
        """The id :meth:`curves` names what keys *plug* of the deformer *node* with, under
        :attr:`WEIGHT`, as a blend shape target's."""
        at = next((i for i, held in self.targets.items() if held == (node, plug)), -1 - len(self.targets))
        self.targets[at] = node, plug
        return at

    def numbers(self, uid: int) -> Dict[str, Tuple[MaNode, str]]:
        """``{what a rig graph calls it: (a deformer, its attribute)}`` of each number of what
        deforms the mesh node *uid* draws that another app has (``MaDeformNumbers``); of what bends a
        curve, or a lattice (:meth:`bent`), whether it is on alone. The node state of a blend shape
        that something plays is there by each of its weights."""
        over = MaDeforms(self.values, self.nodes[uid].shape or self.nodes[uid].curves[0], self.mesh(uid))
        blends = ((word, self.targets[at][0]) for word, at in self.weights(uid).items())
        states = {MaShapeWeights.plug(word, MaDeformNumbers.STATE): (blend, MaDeformNumbers.STATE) for word, blend in blends if self.values.source(blend, MaDeformNumbers.STATE) is not None}
        if not over.mesh.faces:
            steps = [step for step, *_held in over.held() or over.worked() or ()] if self.bent(uid) else []
            return {**{channel: held for channel, held in MaDeformNumbers.of(self.values, steps).items() if held[1] == MaDeformNumbers.STATE}, **states}

        def taken(step: MaNode) -> bool:
            if step.type == "skinCluster":
                return True
            if step.type in ("cluster", "softMod", "deltaMush", "wire"):
                return (over.pulls(step) if step.type in ("cluster", "softMod") else over.wires(step) if step.type == "wire" else over.mushes(step, apart=True)) is not None
            return step.id in self.lattices or step.id in self.nonlinears.held

        eased, found = self.stack(uid).eased, MaDeformNumbers.of(self.values, list(filter(taken, over.mesh.order)))
        return {**{channel: (step, plug) for channel, (step, plug) in found.items() if step.type != "skinCluster" or plug == MaDeformNumbers.STATE or step is eased}, **states}

    def weights(self, uid: int) -> Dict[str, int]:
        """``{what a rig graph calls its weight (``MaShapeWeights.words``): each target of the mesh
        node *uid* draws, as :meth:`shapes` names it}``."""
        targets = self.shapes(uid)
        return dict(zip(MaShapeWeights.words(name for _at, name, *_target in targets), (at for at, *_target in targets)))

    def moves(self, uid: int, by: Tuple[str, ...] = PLACES) -> bool:
        """Whether anything plays where node *uid*, or what it hangs under, stands; or plays the
        channels *by* of it."""
        return any(plug.startswith(by) for at in self.scene.chains(self.nodes[uid].node.id)[0] for plug in self.scene.nodes[at].sources)

    def encloses(self, held: MaLattice) -> Optional[bool]:
        """Whether every point the lattice *held* bends is inside its rest; ``None`` where
        that is not known on every frame: something deforms a mesh of it before it does, or
        one moves against the other."""
        rest = self.scene.nodes[held.base.parents[0]]
        into, known = MaMatrix.inverse(self.values.world(rest)), True
        for node in self.nodes.values():
            mesh = self.mesh(node.uid) if node.shaped else None
            if mesh is None or held.node not in mesh.deforms:
                continue
            if mesh.deforms[0] is not held.node or not self._still_beside(node.node, rest):
                known = False
                continue
            place = MaMatrix.product(self.values.world(node.node), into)
            if any(abs(v) > 0.5 + MaLattice.FACE for point in mesh.points for v in MaMatrix.point(point, place)):
                return False
        return True if known else None

    def take(self, node: MaNode) -> None:
        """Take *node*, which was left out as part of another, and all below it, as a node of
        its own after all."""
        chain = self.scene.chains(node.id)[0]
        self._unsent -= {tuple(way) for way in self.scene.chains(node.id)}
        self._beside.clear()  # what those takes do is told of the nodes there are
        self._hang(chain)

    def leave(self, node: MaNode) -> None:
        """Take *node*, which holds nothing, as no node of its own: it is part of something
        else (:meth:`take` back)."""
        chain = self.scene.chains(node.id)[0]
        self._unsent |= {tuple(chain)}
        self._beside.clear()
        held = self.nodes.pop(self.of_node.pop(node.id))
        del self._by_path[held.path]
        if held.parent is not None:  # a free one is no child of what it names
            self.nodes[held.parent].children.remove(held.uid)

    def _still_beside(self, a: MaNode, b: MaNode) -> bool:
        """Whether nothing moves *a* or *b*, or what holds one of them and not the other."""
        over = []
        for node in (a, b):
            chain = [self.scene.nodes[uid] for uid in self.scene.chains(node.id)[0]]
            over.append([held for held in chain if self.scene.is_a(held, "transform")])
        shared = [held for held in over[0] if held in over[1]]
        apart = [held for chain in over for held in chain if held not in shared]
        return not any(plug.startswith(self.PLACES) for held in apart for plug in held.sources)

    def hangs_under(self, uid: int) -> Optional[int]:
        """As :meth:`PlacedNodes.hangs_under`: what a free node names (:attr:`MaPlaced.named`)."""
        held = self.nodes[uid]
        return held.named if held.free else held.parent

    def rides(self, uid: int) -> bool:
        """Whether node *uid*'s channels place it in the world, as a root's do: it takes
        nothing of what it hangs under (:attr:`MaPlaced.rides`, :attr:`MaPlaced.free`)."""
        held = self.nodes[uid]
        return held.rides or held.free

    def _ride(self) -> None:
        """Tell by its channels each node that takes nothing of what it hangs under
        (``inheritsTransform`` off) where a skin alone places what it holds
        (:attr:`MaPlaced.rides`): all it draws are skinned meshes, each bound to joints
        under one node it ignores, standing where its skin counts from (:attr:`twice`), and
        nothing sets a channel of it or of a node between that one and it.

        Maya keeps a skinned mesh from moving twice that way (a rig's geometry group). The
        other app's skin places a mesh against its armature, so there the node moves with
        the rig like any group, and the mesh hangs where the file hangs it: held still
        instead, it would move against its armature. Its channels place it in the world,
        as a root's do."""
        nodes = self.nodes

        def above(uid: Optional[int]) -> List[int]:
            path = []
            while uid is not None:
                path.append(uid)
                uid = nodes[uid].parent
            return path

        for uid, held in nodes.items():
            if not held.composed or held.parent is None or self._is_composed(held.node, apart=False):
                continue
            under, going = [], [uid]
            while going:
                under.append(going.pop())
                going += nodes[under[-1]].children
            bare = lambda at: nodes[at].kind == "Null" and not any(MaMesh.under(self.values, nodes[at].node))  # noqa: E731
            if not any(at in self.skins for at in under) or not all(self.posed(at) or bare(at) for at in under):
                continue
            joints = [self.of_node.get(joint.id) for at in under if at in self.skins for joint in self.skinned[nodes[at].geometry_id].joints.values()]
            if None in joints:
                continue
            ignored, over = above(held.parent), [set(above(joint)) for joint in joints]
            holder = next((at for at in ignored if all(at in chain for chain in over)), None)
            between = ignored[: ignored.index(holder)] if holder is not None else ignored
            moved = (self._drives(nodes[at].node, f"{prop}{letter}") for at in (uid, *between) for prop in self.MOVES for letter in self.AXES)
            if holder is not None and not any(nodes[at].composed for at in between) and not any(moved):
                held.composed, held.rides = False, True
        lifted = self._lifted(above)
        for held in nodes.values():  # what else takes nothing of its parent, and stands by its channels alone, or in a still frame
            if held.stacked and held.parent is not None and self._offsets(held):
                held.within = self._framed(held)
            if held.uid in lifted:
                held.composed = held.free = held.lifted = True
                held.named, held.parent = held.parent, None
                nodes[held.named].children.remove(held.uid)
                continue
            if not held.composed:
                continue
            alone = not self._is_composed(held.node, apart=False)
            if held.parent is not None and (alone or not self.values.get(held.node, "inheritsTransform") and self._framed(held) is not None):
                held.composed, held.free = not alone, True
                held.named, held.parent = held.parent, None
                nodes[held.named].children.remove(held.uid)
            if held.composed and self._offsets(held):
                held.composed, held.within = False, np.reshape(self.values.matrix(held.node, self.WITHIN), (4, 4)).T

    #: How far a joint's own translate goes, in cm of the world, before singles are too few for it.
    FAR = 1e6

    def _lifted(self, above: Callable[[Optional[int]], List[int]]) -> Set[int]:
        """Each joint a constraint holds off what it hangs under where that is sized to nothing: its translate is
        as many times too long as that is less than one (``MaMatrix.LEAST``). A bone counts its place in the frame
        of its rest, turned there, so singles hold none so far beside one that is not, along an axis of some size,
        now or as the file plays; nor a rest so far, for what counts from that. *above*: a node and each it hangs
        under."""
        values, nodes = self.values, self.nodes
        held_off = [held for held in nodes.values() if held.is_joint and held.parent is not None and self.constrained(held.uid)]
        flat = {uid for uid in {at for held in held_off for at in above(held.parent)} if self._flattens(nodes[uid].node)}
        asked = [held for held in held_off if not flat.isdisjoint(above(held.parent))]
        if not asked:
            return set()

        def far(index: int, over: float = 0.0) -> bool:
            held = asked[index]
            over = over or np.linalg.norm(np.reshape(values.world(nodes[held.parent].node), (4, 4))[:3, :3], axis=1).max()
            return float(np.abs(values.three(held.node, "translate")).max() * over) > self.FAR

        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        now, played = [far(index, 1.0) for index in range(len(asked))], MaTextScene(values.scene, values).seen([held.node for held in asked], far)
        return {held.uid for held, at_once, told in zip(asked, now, played) if at_once or any(told)}

    def _flattens(self, node: MaNode) -> bool:
        """Whether *node* has no size along an axis, now or at a key of its own."""
        fed = [self.values.source(node, f"scale{letter}") for letter in self.AXES]
        curves = [self.values.curve(held[0]).ys for held in fed if held is not None and held[0].type.startswith("animCurve")]
        return bool((np.abs(self.values.three(node, "scale")) < MaMatrix.NO_WAY).any()) or any(min(ys) <= 0.0 <= max(ys) for ys in curves if len(ys))

    #: What a node holds between what it hangs under and its own channels.
    WITHIN = "offsetParentMatrix"

    def _offsets(self, held: MaPlaced) -> bool:
        """Whether *held* stands by its channels in a still frame of its own (:attr:`WITHIN`),
        which the other app has a like of: the parent's inverse of an object, whatever that is;
        the rest of a bone, a move and a turn alone. A skin places a mesh past either. An object
        at the root has no such inverse until it hangs in what stands for the world
        (``RigRoot``): only for one whose channels something sets, or that its frame skews, is
        that made. Any other is told by where it stands, its frame going with it (:meth:`frame`)."""
        frame, node = self._framed(held), held.node
        if frame is None or held.uid in self.skins or held.parent is not None and not self.values.get(node, "inheritsTransform"):
            return False
        if held.is_joint:
            return self.rests_in(frame)
        if held.parent is not None or any(self._drives(node, f"{prop}{letter}") for prop in self.MOVES for letter in self.AXES):
            return True
        return max(map(abs, MaMatrix.parts(self.values.world(node, held.which))[1])) > 1e-5

    @staticmethod
    def rests_in(frame: Any) -> bool:
        """Whether a bone can rest in still *frame* (4 x 4): it is a move and a turn alone."""
        turn = frame[:3, :3]
        return float(np.abs(turn.T @ turn - np.eye(3)).max()) < 1e-6 and float(np.linalg.det(turn)) > 0.0

    def leans(self) -> Dict[int, List[str]]:
        """``{a joint: what its still :attr:`WITHIN` does that no bone rests in}`` (:meth:`rests_in`)."""
        out: Dict[int, List[str]] = {}
        for uid, held in self.nodes.items():
            if not held.is_joint or not held.composed or self.values.source(held.node, self.WITHIN) is not None:
                continue
            frame = np.reshape(self.values.matrix(held.node, self.WITHIN), (4, 4)).T
            if self.rests_in(frame):
                continue
            size, lean = MaMatrix.parts(frame.T.ravel().tolist())[:2]
            skews, mirrors = max(map(abs, lean)) > 1e-4, np.linalg.det(frame[:3, :3]) < 0.0
            sizes = max(abs(abs(value) - 1.0) for value in size) > 1e-4
            out[uid] = [word for word, on in (("skews", skews), ("mirrors", mirrors), ("sizes", sizes)) if on]
        return out

    def moved_by_keys(self, uid: int) -> bool:
        """Whether keys of its own move node *uid*: a curve's, its animation layers' or a Time Editor's clips',
        where a constraint or a wire from another plays it live."""
        node = self.nodes[uid].node
        for plug in (f"{prop}{letter}" for prop in self.MOVES for letter in self.AXES):
            curve, fed = self.values.keyed(node, plug), self.values.source(node, plug)
            if curve is not None and any(self.values.moves(curve)):
                return True
            if fed is not None and (fed[0].type.startswith(MaLayers.BLEND) or fed[0].type == MaTimeEditor.PLAYS and self._drives(node, plug)):
                return True
        return False

    def _framed(self, held: MaPlaced) -> Optional[Any]:
        """The still frame of its own *held* stands in (:attr:`WITHIN`), a 4 x 4 whose columns
        are the axes, where that has an inverse to count its channels from; ``None`` where it
        is wired, but to what says which its own channels count from (``MaEval.counts_from``), or a
        joint's shear is no part of it."""
        node, values = held.node, self.values
        said = values.matrix(node, self.WITHIN) if values.source(node, self.WITHIN) is None else values.counts_from(node)
        if said is None or held.is_joint and any(values.three(node, "shear")):
            return None
        frame = np.reshape(said, (4, 4)).T
        return frame if abs(float(np.linalg.det(frame[:3, :3]))) > 1e-9 else None

    def frame(self, uid: int) -> Optional[Any]:
        """The still frame node *uid* counts its channels from (:meth:`_framed`): the one it is
        told in (:attr:`MaPlaced.within`), or that of a node told whole, whose object or bone
        has nothing to hold it by; ``None`` for none."""
        held = self.nodes[uid]
        return self._framed(held) if held.within is None and held.composed else held.within

    def within(self, uid: int, above: Any) -> Any:
        """As :meth:`PlacedNodes.within`: through node *uid*'s still offset parent matrix."""
        held = self.nodes[uid].within
        return above if held is None else above @ held

    def _whole(self, held: MaPlaced) -> bool:
        """Whether *held* is told by where it stands, not by its own channels."""
        return held.composed or held.stacked and self.alone

    def own_size(self, uid: int) -> Any:
        held = self.nodes[uid]
        return np.array(self.values.three(held.node, "scale")) if held.composed else super().own_size(uid)

    def sizes(self, uid: int) -> bool:
        node, whole = self.nodes[uid].node, self.nodes[uid].composed
        return any(self._drives(node, f"scale{letter}") and (whole or self.values.keyed(node, f"scale{letter}") is None) for letter in self.AXES)

    def keeps_whole(self, uid: int) -> bool:
        """As :meth:`PlacedNodes.keeps_whole`: what it sets aside is no ``scale`` of a node, but
        the size a matrix stands at (``MaRigBuilder._size_aside``)."""
        return self.values.keeps_whole(self.nodes[uid].node)

    def _set_aside(self) -> None:
        """Find the joints that only stand straight with their parent's own scale set aside.

        A stretched joint scales the one below it, which the turn between them skews, and
        neither a bone nor a key holds a skew: a chain whose joints are placed whole (by a
        matrix, :meth:`_whole`) is told with each parent's scale aside."""
        nodes = self.nodes
        rows = [h for h in nodes.values() if self._whole(h) and not h.keeps_size and h.is_joint and h.parent and nodes[h.parent].is_joint]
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
        for frame in (values.stands_at, *moves[:: max(1, len(moves) // 8)]):
            values.go(float(frame))
            worlds.append({uid: values.world(h.node, h.which) for uid, h in chain.items()})
            scales.append({uid: values.three(h.node, "scale") for uid, h in chain.items() if not self._whole(h)})
        values.go(values.stands_at)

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

    def sets(self) -> Dict[str, Tuple[List[int], List[str]]]:
        """``{a set's name (:meth:`called`): (its members, the sets it holds)}``, each set a person made of
        whole nodes taken here (a rig's controls), or of such sets: what the other app keeps
        as a grouping. The sets Maya keeps itself (a shading group, the lights'), a set of
        faces, its members not taken and a set holding none of these are none."""
        found: Dict[int, Tuple[List[int], List[int]]] = {}
        for node in self.scene.nodes.values():
            if node.type != "objectSet" or node.default:
                continue
            ends = [end for plug, end in node.sources.items() if plug.startswith("dagSetMembers[")]
            if any("objectGroups" in (self.scene.canon(self.scene.nodes[uid], plug) or plug) for uid, plug in ends):
                continue  # a set of parts of a shape
            held = [uid for plug, (uid, _out) in node.sources.items() if plug.startswith("dnSetMembers[")]
            found[node.id] = [self.of_node[uid] for uid, _plug in ends if uid in self.of_node], held
        kept: Dict[int, bool] = {}

        def keeps(uid: int) -> bool:
            if uid not in kept:
                kept[uid] = False  # a set holding itself, somewhere down
                members, held = found.get(uid, ((), ()))
                kept[uid] = bool(members) | any([keeps(kid) for kid in held])
            return kept[uid]

        return {
            self.called(self.scene.nodes[uid]): (members, [self.called(self.scene.nodes[kid]) for kid in held if keeps(kid)])
            for uid, (members, held) in found.items()
            if keeps(uid)
        }

    def mesh(self, uid: int) -> MaMesh:
        """The mesh node *uid* draws, worked out once for all that share it. One that Maya
        lays a node on is the surface it is there wherever a face is parted from the corner
        it starts at (``MaSurface.turned``). Of a curve (:meth:`bent`), or a lattice, one of no
        faces; of a surface, the net of its points."""
        shape = self.nodes[uid].shape or self.nodes[uid].curves[0]
        if shape.id not in self.meshes:
            said = f"The points of {shape.name} could not be read: it arrives with none"
            self.meshes[shape.id] = self.faults.step(("mesh", shape.id), said, self._mesh_read, shape) or MaMesh()
        return self.meshes[shape.id]

    def _mesh_read(self, shape: MaNode) -> MaMesh:
        if shape.type != "mesh":
            kinds = {"lattice": MaLattice.worn, "nurbsSurface": MaNurbsSurface.worn}
            return kinds.get(shape.type, MaCurveShape.bends)(self.values, shape)
        mesh = MaMesh.of(self.values, shape) or MaMesh()
        turned = MaSurface.turned(mesh, MaSurface.split(self.values, shape)) if MaSurface.laid_on(self.values, shape) else None
        if turned is not None:
            mesh.turn(turned)
        return mesh

    def stack(self, uid: int) -> MaStack:
        """How what moves the mesh, or the curve, node *uid* draws stands in the other app, worked
        out once."""
        shape = (self.nodes[uid].shape or self.nodes[uid].curves[0]).id
        if shape not in self._stacks:
            self._stacks[shape] = MaStack(self.values, self.mesh(uid))
        return self._stacks[shape]

    def bent(self, uid: int) -> bool:
        """Whether what moves the points of the curve, or the lattice, node *uid* draws is what
        another app moves one's by too: blend shapes, then clusters that hold points
        (``MaDeforms.held``), each there whole too, or what works on a curve as on a mesh
        (``MaDeforms.worked``). Points a hand moved over that are none of it, but over blend shapes
        alone, which they add to (:meth:`_adds`)."""
        held = self.nodes[uid]
        if held.kind == "Lattice" and held.shape is not None and uid not in self._bent:
            over = MaDeforms(self.values, held.shape, self.mesh(uid))
            self._bent[uid] = bool(over.mesh.deforms) and over.held() is not None
        if held.kind == "Lattice":
            return self._bent.get(uid, False)
        if held.kind != "Curve" or len(held.curves) != 1:
            return False
        if uid not in self._bent:
            over = MaDeforms(self.values, held.curves[0], self.mesh(uid))
            clusters = over.held() if over.mesh.deforms else None
            rest = MaCurveShape.rest(self.values, held.curves[0]) if clusters else None
            whole = clusters is not None and all(rest.holds_whole(points.tolist()) for _step, _held, points, *_how in clusters)
            self._bent[uid] = (whole or bool(over.mesh.deforms) and over.worked() is not None) and (self._put(held.curves[0]) <= MaCurveShape.follow(self.values, held.curves[0]) or self._adds(held.curves[0]))
        return self._bent[uid]

    def put_aside(self) -> Dict[str, List[str]]:
        """``{a curve: the points of it a hand moved}`` over what bends it, which stand where that has
        them: nothing of the other app moves a curve's points after its hooks or its bones have. One
        that arrives with no such, as it stands now, has them moved."""
        out = {}
        for uid, held in self.nodes.items():
            shape = held.curves[0] if len(held.curves) == 1 and not held.is_joint else None
            put = set() if shape is None or self._keyed_points(shape) else self._put(shape) - MaCurveShape.follow(self.values, shape)
            if put and self._rig_binds(uid, shape):
                out[held.name] = [f"cv[{at}]" for at in sorted(put)]
        return out

    def _rig_binds(self, uid: int, shape: MaNode) -> bool:
        """Whether a rig binds the curve *shape*, which node *uid* draws, by its rest: an open one, to the
        joints of a skin, or to the clusters that hold its points (``MaTextScene.clusters``)."""
        over = MaDeforms(self.values, shape, self.mesh(uid))
        if not any(step.type == "skinCluster" for step in over.mesh.deforms) and not over.held():
            return False
        rest = MaCurveShape.rest(self.values, shape)
        return rest is not None and rest.form == 0

    def _adds(self, shape: MaNode) -> bool:
        """Whether the points of the curve *shape* that a hand moved are a part of its rest, as a mesh's are
        (``MaMesh.of``): nothing but blend shapes bends it, and no key plays them."""
        steps = MaCurveShape.worn(self.values, shape).deforms
        return bool(steps) and all(step.type == "blendShape" for step in steps) and not self._keyed_points(shape)

    @staticmethod
    def _keyed_points(shape: MaNode) -> List[str]:
        """What of the points of the curve *shape* something plays."""
        return [plug for plug in shape.sources if plug.startswith("controlPoints[")]

    def _put(self, shape: MaNode) -> Set[int]:
        """The points of the curve *shape* that are moved, or keyed, over what bends it."""
        if not MaMesh.takes(self.values, shape):
            return set()
        played = {plug.partition("[")[2].partition("]")[0] for plug in self._keyed_points(shape)}
        return {int(at) for at in played} | {at for at, move in self.values.points(shape, "controlPoints").items() if any(move)}

    def _parts(self, uid: int) -> bool:
        """Whether the mesh node *uid* draws, one shown smooth, has a hard edge between two faces."""
        if MaSmooth.read(self.values, self.nodes[uid].shape) is None:
            return False
        mesh = self.mesh(uid)
        return MaSmooth.parted([hard for _a, _b, hard in mesh.edges], [edge for face in mesh.face_edges for edge in face])

    def smooth(self, uid: int) -> Optional[MaSmooth]:
        """How the mesh node *uid* draws is shown smooth; ``None`` where nothing says it is."""
        if self.nodes[uid].kind != "Mesh":
            return None  # a lattice draws no face
        return MaSmooth.read(self.values, self.nodes[uid].shape, self._parts(uid))

    def surfaces(self, uid: int) -> List[Tuple[MaNode, MaNurbsSurface, int]]:
        """The surfaces node *uid* draws (a ``Surface`` with no cage), each ``(its shape, it in the
        node's own space and centimeters, which of the node's materials it wears)``."""
        out, held = [], self.nodes[uid]
        for shape in held.surfaces:
            worn = next((material.id for way in self.scene.chains(shape.id) for material in self.worn(shape, way)[0]), None)
            out.append((shape, MaNurbsSurface.of(self.values, shape), held.material_ids.index(worn) if worn in held.material_ids else 0))
        return out

    def splines(self, uid: int) -> List[Tuple[str, MaCurveShape]]:
        """The curves node *uid* draws (a ``Curve``, or ``Strands``), each ``(its shape's name, its curve)``
        in the node's own space and centimeters; one not known is left out."""
        out = []
        for shape in self.nodes[uid].curves:
            curve = MaCurveShape.of(self.values, shape)
            if curve is not None:
                out.append((shape.name, curve))
        return out

    #: What each point of a curve was given beyond its place, by another application's word.
    GIVEN_POINTS = ("radius", "tilt", *MaCurveShape.HANDLES)
    #: Those of them that say how the handle before a Bezier's point, and the one after it, is
    #: held there, by its own numbers, and by which a handle goes with the points beside it
    #: (*Automatic*, *Vector*), wherever it is put.
    HANDLES, FOLLOWS = MaCurveShape.HANDLES, MaCurveShape.FOLLOWS

    def given_curves(self, uid: int) -> List[Tuple[MaCurveShape, Dict[str, List[float]]]]:
        """:meth:`splines`, each with what its points were given (:attr:`GIVEN_POINTS`): a
        number for each. One that is :meth:`bent` is given as it comes to that."""
        out = []
        for shape in self.nodes[uid].curves:
            curve = MaCurveShape.rest(self.values, shape) if self.bent(uid) else MaCurveShape.of(self.values, shape)
            if curve is not None:
                if self.bent(uid) and self._adds(shape) and MaMesh.takes(self.values, shape):
                    curve.nudge(self.values.points(shape, "controlPoints"))
                rows = {name: self.scene.array_of(shape, name) for name in self.GIVEN_POINTS}
                out.append((curve, {name: row for name, row in rows.items() if row}))
        return out

    #: Which point of a mesh each point of a curve is, where the curve is edges of the mesh no
    #: face has (:meth:`wires`): Maya fails on a mesh that holds one, so a writer states them
    #: beside it, each run of them a curve of degree 1. One below none is a point only
    #: they have, ``~n`` the n-th of all: Maya opens a mesh that holds one as a broken file.
    VERTEX = MaManyShapes.VERTEX

    def wires(self, uid: int) -> List[Tuple[MaCurveShape, List[int]]]:
        """The curves node *uid* draws that are edges of its mesh, each with the point of the
        mesh each of its points is (:attr:`VERTEX`)."""
        found = []
        for shape in MaMesh.under(self.values, self.nodes[uid].node):
            points = self.scene.array_of(shape, self.VERTEX) if self.scene.is_a(shape, "nurbsCurve") else None
            curve = MaCurveShape.of(self.values, shape) if points else None
            if curve is not None:
                found.append((curve, [int(point) for point in points]))
        return found

    #: The points of a mesh neither a face nor an edge has, which draw nothing and which Maya's
    #: mesh cannot hold: four numbers each, which of all its points it is and where it stands.
    UNJOINED = "unjoinedPoints"

    def unjoined(self, uid: int) -> Dict[int, List[float]]:
        """``{a point: where it stands}`` of the :attr:`UNJOINED` points of the mesh node *uid*
        draws, each told as :attr:`VERTEX` tells one the mesh has not."""
        said = iter(self.scene.array_of(self.nodes[uid].shape, self.UNJOINED) or ())
        return {~int(point): list(place) for point, *place in zip(said, said, said, said)}

    def strands(self, uid: int) -> List[Tuple[MaCurveShape, List[float], Dict[str, Any]]]:
        """The strands node *uid* draws (``Strands``: curves Arnold renders, each as thick as
        it is told), each ``(its curve, how far it reaches about each of its points or about
        them all, what else it was given)``, in centimeters as its points are."""
        out = []
        for shape in self.nodes[uid].curves:
            curve = MaCurveShape.of(self.values, shape)
            if curve is not None:
                radii = self.scene.array_of(shape, "radius") or [self.values.number(shape, "aiCurveWidth", 0.01) / 2]
                out.append((curve, radii, self.noted(shape, shape.added, but=self.STRAND)))
        return out

    def shapes(self, uid: int) -> List[Tuple[int, str, float, List[Tuple[float, Dict[int, Tuple[float, ...]]]]]]:
        """The blend shape targets on node *uid*'s mesh, in order: ``(its id, its name, its
        weight now, [(how far on, {point: how far it is moved})])``."""
        shape = (self.nodes[uid].shape or self.nodes[uid].curves[0]).id
        if shape not in self._shaped:
            self._shaped[shape] = self._targets_of(uid)
        return self._shaped[shape]

    def film_side(self, camera: MaNode) -> str:
        """The side of its film the view of *camera* is fitted to, ``"width"`` or ``"height"``
        (measured in Maya 2025): which one its ``filmFit`` names, else the one that leaves
        nothing of the image outside the film (*Fill*), or nothing of the film outside the
        image (*Overscan*), an image of the shape the file renders."""
        values = self.values
        fit = int(values.number(camera, "filmFit", 1.0))
        if fit in (1, 2):
            return ("width", "height")[fit - 1]
        image = self.scene.find("defaultResolution")
        shape = values.number(image[0], "deviceAspectRatio", 16.0 / 9.0) if image else 16.0 / 9.0
        wide = shape > values.number(camera, "horizontalFilmAperture", 1.41732) / (values.number(camera, "verticalFilmAperture", 0.94488) or 1.0)
        return "width" if wide == (fit == 0) else "height"

    def shape_weights(self, uid: int, at: int) -> Tuple[str, Dict[int, float]]:
        """``(what another app calls the weights of target *at* (:meth:`shapes`) of node *uid*'s
        mesh, nothing where it said nothing; {point: how much of it that takes})``, of the
        points that do not take it whole."""
        blend, plug = self.targets[at]
        held = MaMesh.spread(self.mesh(uid).goes, {point: share for point, (share,) in self.values.run(blend, f"{self._groups[at]}.targetWeights", 1).items()})
        held = {point: share for point, share in held.items() if abs(share - 1.0) > self.SAME_NUMBER}
        alias = MaShapeWeights.aliases(self.values.stored(blend, "attributeAliasList")).get(plug, "")
        name = self.values.get(blend, f"{alias}{MaParts.MASK}") if f"{alias}{MaParts.MASK}" in blend.added else None
        return str(name or ""), held

    def shape_settings(self, at: int) -> Dict[str, Any]:
        """``{a setting: its value}`` another app has of target *at* (:meth:`shapes`) alone, each
        an attribute of its blend shape named for the two (``MaParts.targets``)."""
        blend, plug = self.targets[at]
        stem = f"{MaShapeWeights.aliases(self.values.stored(blend, 'attributeAliasList')).get(plug, '')}_"
        rows = {name: row for name, row in blend.added.items() if stem != "_" and name.startswith(stem) and name != f"{stem}{self.GIVEN_NAME}"}
        return {name[len(stem) :]: value for name, value in self.noted(blend, rows).items()} if rows else {}

    def shape_muted(self, at: int) -> bool:
        """Whether target *at* (:meth:`shapes`) moves nothing now: it is hidden, or its blend shape
        is switched off (``MaDeforms.off``)."""
        return self.shape_hidden(at) or MaDeforms.off(self.values, self.targets[at][0])

    def shape_hidden(self, at: int) -> bool:
        """Whether target *at* moves nothing, whether its blend shape works or not (``MaBlendShape.hidden``)."""
        blend, plug = self.targets[at]
        shape = MaBlendShape(self.values, blend)
        return shape.hidden(plug) or not shape.scaled(plug)[0]

    #: What the shape a mesh rests in is called, where its author named it: an attribute of
    #: the blend shape, Maya having no target of it.
    REST_SHAPE = "restShape"

    def rest_name(self, uid: int) -> str:
        """What the shape node *uid*'s mesh rests in is called (:attr:`REST_SHAPE`), or nothing."""
        blend = next((step for step in self.mesh(uid).deforms if step.type == "blendShape" and self.REST_SHAPE in step.added), None)
        return str(self.values.get(blend, self.REST_SHAPE) or "") if blend is not None else ""

    def shapes_name(self, uid: int) -> str:
        """The name a person gave the first blend shape on node *uid*'s mesh: what the other
        app keeps its shapes under (its block of shape keys); empty where Maya named it
        (``blendShape#``) or the mesh has none."""
        blend = next((step for step in self.mesh(uid).deforms if step.type == "blendShape"), None)
        return "" if blend is None or re.fullmatch(r"blendShape\d*", blend.name) else MaText.given(blend)

    def _targets_of(self, uid: int) -> List[Tuple[int, str, float, List[Tuple[float, Dict[int, Tuple[float, ...]]]]]]:
        found, values, mesh, stack = [], self.values, self.mesh(uid), self.stack(uid)
        for blend in (step for step in mesh.deforms if step.type == "blendShape"):
            alias = MaShapeWeights.aliases(values.stored(blend, "attributeAliasList"))
            given = {plug: f"{word}_{self.GIVEN_NAME}" for plug, word in alias.items()}
            alias.update((plug, str(values.get(blend, attr))) for plug, attr in given.items() if attr in blend.added)
            made = MaBlendShape(values, blend, mesh.index(blend))
            for target in made.targets():
                if (blend.id, target.plug) in stack.lives:  # its shape is another mesh: this holds its weight alone
                    steps = [(target.full(item), {}) for item in target.items]
                else:
                    steps = [(target.full(item), self._moved(made, target.step(item), mesh)) for item in target.items]
                    steps = [(full, moved) for full, moved in steps if moved]
                if steps:
                    found.append((blend, target.plug, alias.get(target.plug, f"{MaText.own_name(blend.name)}_{target.plug[len('weight[') : -1]}"), steps, target.stem))
        out, names = [], [name for _blend, _plug, name, *_steps in found]
        called: Set[str] = set()
        for (blend, plug, name, steps, group), word in zip(found, MaShapeWeights.words(names)):
            name = word if name in called else name
            called.add(name)
            at = next((i for i, held in self.targets.items() if held == (blend, plug) and self._groups.get(i) == group), -1 - len(self.targets))
            self.targets[at], self._groups[at] = (blend, plug), group
            made_by = MaBlendShape(values, blend)
            by, self.scaled_by[at] = made_by.scaled(plug)
            if by not in (0.0, 1.0):  # part of the shape, so the weight is its own number still, for all that sets it and reads it
                steps = [(full, {point: tuple(v * by for v in move) for point, move in moved.items()}) for full, moved in steps]
            weight = math.prod((values.number(blend, plug), *map(made_by.gives, self.scaled_by[at])))
            out.append((at, name, weight, steps))
        return out

    def steps_at(self, at: int) -> List[int]:
        """The number of each shape target *at* (:meth:`shapes`) keeps (``MaShapeWeights.item``)."""
        return self.values.indices(self.targets[at][0], f"{self._groups[at]}.inputTargetItem")

    def shape_step(self, at: int, full: float) -> str:
        """The name a person gave the in-between of target *at* (:meth:`shapes`) that is whole
        at *full*; empty where the file says none."""
        blend, plug = self.targets[at]
        return str(blend.values.get(f"inbetweenInfoGroup{plug[plug.index('[') :]}.inbetweenInfo[{MaShapeWeights.item(full)}].inbetweenTargetName") or "")

    def _moved(self, blend: MaBlendShape, stem: str, mesh: MaMesh) -> Dict[int, Tuple[float, ...]]:
        """``{point: how far the step *stem* of a target of *blend* moves it}``."""
        live = self.values.source(blend.node, f"{stem}inputGeomTarget")
        kinds = {"mesh": MaMesh.of, "lattice": MaLattice.alone, "nurbsSurface": MaMesh.of}
        made = kinds.get(live[0].type, MaCurveShape.of)(self.values, live[0]) if live else None
        rest = mesh.first or mesh.points
        if made is not None and len(made.points) == len(rest):
            off = {i: tuple(a - b for a, b in zip(p, q)) for i, (p, q) in enumerate(zip(made.points, rest))}
            off = {i: d for i, d in off.items() if any(abs(v) > self.SAME_NUMBER for v in d)}
        else:
            off = {point: tuple(move) for point, move in zip(*(blend.stated(stem, mesh.named) or ((), ())))}
        return MaMesh.spread(mesh.goes, off)

    def _show(self) -> None:
        places: Dict[int, List[int]] = {}
        for uid, held in self.nodes.items():
            if held.kind == "Mesh" or held.caged:
                places.setdefault(held.geometry_id, []).append(uid)
        for uids in places.values():
            mesh = self.mesh(uids[0]) if len(uids) > 1 else None
            if mesh is not None and (self.stack(uids[0]).lives or any(step is mesh.skin or step.type in ("ffd", "nonLinear", "cluster", "softMod", "deltaMush", "wire") for step in mesh.deforms)):
                order = list(self.nodes[uids[0]].shape.parents)
                first = min(uids, key=lambda uid: order.index(self.nodes[uid].node.id))
                self.shows.update((uid, first) for uid in uids if uid != first)

    def _bind(self) -> None:
        """Where each joint, and what it hangs under, stood when a skin was bound to it."""
        column = lambda held: np.asarray(held, dtype=np.float64).reshape(4, 4).T  # noqa: E731
        for uid, held in self.nodes.items():
            if not held.shaped or uid in self.shows:
                continue
            mesh = self.mesh(uid)
            if mesh.skin is None:
                continue
            if held.geometry_id not in self.skinned:
                said = f"The skin {mesh.skin.name} could not be read: its mesh arrives without"
                self.skinned[held.geometry_id] = self.faults.step(("skin", mesh.skin.id), said, MaSkin, self.values, mesh.skin)
            skin = self.skinned[held.geometry_id]
            if skin is None:
                continue
            pose = self.values.source(skin.node, "bindPose")
            carried = self._carried(pose[0]) if pose is not None else np.eye(4)
            self.skins[uid] = self.binds[uid] = carried @ column(skin.geometry)
            weighing = {index for row in skin.weights.values() for index, weight in row.items() if weight}
            for index, joint in sorted(skin.joints.items()):
                at = self.of_node.get(joint.id)
                if at is None:
                    continue
                bound = carried @ column(MaMatrix.inverse(skin.binds[index]))
                self.binds.setdefault(at, bound)
                if index in weighing:
                    self.binds[at] = bound
                    self.linked.add(at)
            if pose is not None:
                self._posed(pose[0], carried)
        # A skeleton no skin binds has a bind pose too where it was given one.
        for node in self.scene.nodes.values():
            if node.type == "dagPose" and self.values.get(node, "bindPose"):
                self._posed(node, self._carried(node))
        # A skeleton a character's definition holds stood at its stance when it was
        # characterized: where no skin says where it stood, it stood there.
        for node in self.scene.nodes.values():
            if node.type == "HIKCharacterNode":
                for joint, stood in MaHumanIk.stances(self.values, node).items():
                    if joint in self.of_node:
                        self.binds.setdefault(self.of_node[joint], column(stood))

    def _stand_over(self) -> None:
        """Find each skinned mesh its skin takes as it stands over a node (:attr:`over`), one
        that stood, as the skin counts, where its bind pose has it."""
        for uid in self.skins:
            held = self.skinned[self.nodes[uid].geometry_id].over
            node = self.of_node.get(held[0].id) if held is not None and held[0] is not None else None
            if held is None or node is None and held[0] is not None:
                continue
            stood = np.eye(4) if node is None else self.binds.get(node)
            then = np.asarray(held[1], dtype=np.float64).reshape(4, 4).T
            if stood is not None and MathUtils.is_near(stood, then, self.STOOD):
                self.over[uid] = node

    def _move_twice(self) -> None:
        """Find each skinned mesh that does not stand where its skin counts from
        (:attr:`MaSkin.counted`), now or as the scene plays, or that its skin does not take at times
        (``MaDeforms.off``): its transforms move it on top of its skin (:attr:`twice`)."""
        column = lambda held: np.asarray(held, dtype=np.float64).reshape(4, 4).T  # noqa: E731
        due: Dict[int, Set[int]] = {}
        for uid in self.skins:
            node, skin = self.nodes[uid].node, self.skinned[self.nodes[uid].geometry_id]
            if skin.space in (node, self.nodes[uid].shape):
                continue  # it counts from the mesh itself
            if MaDeforms.off(self.values, skin.node) or self.values.source(skin.node, MaDeformNumbers.STATE) is not None:
                due[uid] = set()  # what is switched off leaves it where its transforms have it
                continue
            if self._apart(uid):
                due[uid] = set()
                continue
            frames = {frame for at in (node, skin.space) if at is not None for held in self._over(at) for frame in self._frames(held)}
            if frames:
                due[uid] = frames
        found = {uid for uid, frames in due.items() if not frames}
        for frame in sorted(set().union(*due.values())):
            if len(found) == len(due):
                break
            self.values.go(float(frame))
            found |= {uid for uid, frames in due.items() if uid not in found and frame in frames and self._apart(uid)}
        self.values.go(self.values.stands_at)
        for uid in self.skins:
            if uid in found:
                skin = self.skinned[self.nodes[uid].geometry_id]
                space = self.of_node.get(skin.space.id) if skin.space is not None else None
                self.twice[uid] = (None, column(skin.counted)) if space is None else (space, np.eye(4))

    def _apart(self, uid: int) -> bool:
        """Whether skinned mesh *uid* stands, at this frame, elsewhere than its skin counts from."""
        held = self.nodes[uid]
        counted = self.skinned[held.geometry_id].counts_from(self.values)
        reach = self.STOOD * max(1.0, *(abs(at) for at in counted[12:15]))
        return any(abs(a - b) > reach for a, b in zip(self.values.world(held.node, held.which), counted))

    def _over(self, node: MaNode) -> Iterator[MaNode]:
        """*node* and what it hangs under, up to the first that takes nothing of what holds it."""
        for uid in reversed(self.scene.chains(node.id)[0]):
            held = self.scene.nodes[uid]
            yield held
            if self.scene.is_a(held, "transform") and not self.values.get(held, "inheritsTransform"):
                return

    def _members(self, pose: MaNode) -> Dict[int, Tuple[int, Any]]:
        """``{its number in the pose: (the node, where it stood)}`` of the bind pose *pose*."""
        members = {}
        for i in self.values.indices(pose, "members"):
            at = self.of_node.get(pose.sources.get(f"members[{i}]", (None,))[0])
            bound = self.values.get(pose, f"worldMatrix[{i}]")
            if at is not None and isinstance(bound, list):
                members[i] = at, np.asarray(bound, dtype=np.float64).reshape(4, 4).T
        return members

    def _carried(self, pose: MaNode) -> Any:
        """What carries the places the bind pose *pose* says to those said before it. Two skins
        of one rig may be bound at two times, the rig moved between, and a rest is where a
        joint stood over what it hangs from: so by the lowest group of the pose that a pose
        before it has too, from where it stood in this one to where it stood in that."""
        found = np.eye(4), -1
        for at, stood in self._members(pose).values():
            held, deep, above = self.nodes[at], 0, self.hangs_under(at)
            if held.is_joint or at not in self.binds:
                continue
            while above is not None:
                deep, above = deep + 1, self.hangs_under(above)
            if deep > found[1]:
                reach = self.STOOD * max(1.0, float(np.abs(stood[:3, 3]).max()))
                same = np.abs(self.binds[at] - stood).max() <= reach
                found = (np.eye(4) if same else self.binds[at] @ np.linalg.inv(stood)), deep
        return found[0]

    def _posed(self, pose: MaNode, carried: Any) -> None:
        """Where each node the bind pose *pose* holds stood in it, the groups above its joints
        too, *carried* to the places said before it (:meth:`_carried`): one a skin, or a pose
        before it, says a place for keeps that."""
        members = {i: (at, carried @ stood) for i, (at, stood) in self._members(pose).items()}
        for at, stood in members.values():
            self.binds.setdefault(at, stood)
        for i, (at, _bound) in members.items():
            # What a joint hangs under now stood, then, where the pose says what the
            # joint hung under did: the world's place for a group put over it since.
            over, held = self.hangs_under(at), pose.sources.get(f"parents[{i}]")
            above = re.match(r"members\[(\d+)\]$", held[1]) if held and held[0] == pose.id else None
            if over is None or held is None or held[0] != pose.id or not (above or held[1] == "world"):
                continue
            if above is None:
                self.binds.setdefault(over, np.eye(4))
            elif int(above.group(1)) in members:
                self.binds.setdefault(over, members[int(above.group(1))][1])

    # ------------------------------------------------------------------ places
    def _stand(self, held: MaPlaced) -> Place:
        """``(translation, rotation in degrees, scale)`` at this frame."""
        if self._stood[0] != self.values.frame:
            self._stood = (self.values.frame, {})
        place = self._stood[1].get(held.uid)
        if place is None:
            place = self._stood[1][held.uid] = self._off_none(held, self._place(held))
        return place

    def _off_none(self, held: MaPlaced, place: Place) -> Place:
        """*place* of *held*, whose move and size are as many times less as an object over it that has no size lands
        larger than Maya has it (``MaMatrix.landed``): what a constraint holds away from one is so far off in it."""
        move, turn, size = place
        far = [max(map(abs, part)) > self.FAR for part in (move, size)]
        if not any(far):
            return place
        by, above = 1.0, self.nodes.get(held.parent)
        while above is not None:
            stands = self._stand(above)[2]
            by *= MaMatrix.sizes(stands)[0] / self._least(above)(stands)[0]
            above = self.nodes.get(above.parent)
        return [v * by if far[0] else v for v in move], turn, [v * by if far[1] else v for v in size]

    def _place(self, held: MaPlaced) -> Place:
        values, node = self.values, held.node
        if not (held.composed or held.stacked):
            turn = [math.degrees(v) for v in values.turned_whole(node, values.three(node, "rotate"))]
            return list(values.three(node, "translate")), turn, list(values.three(node, "scale"))
        parent = self.nodes.get(held.parent)
        above = values.world(parent.node, parent.which) if parent else MaMatrix.IDENTITY
        if held.within is not None:
            above = MaMatrix.mul(held.within.T.ravel().tolist(), above)
        place = MaMatrix.mul(values.world(node, held.which), MaMatrix.inverse(above))
        move = list(place[12:15])
        center = self.origin(held.uid)
        if center is not None:  # it turns about its pivot still: its translate is to there
            move = [at - off for at, off in zip(MaMatrix.point(center[0].tolist(), place), center[1].tolist())]
        if held.keeps_size and parent:
            place = MaMatrix.mul(place, MaMatrix.scaling(self._stand(parent)[2]))
        scale, _shear, turn, _move = MaMatrix.parts(place)
        if scale[2] < 0:  # mirrored: Maya's matrices turn all three axes over, a scale the last
            scale, turn = [-scale[0], -scale[1], scale[2]], [-v for v in turn[:8]] + list(turn[8:])
        order = 0
        if held.stacked:  # by its own channels' words: between the turns its type holds about them
            order = int(values.number(node, "rotateOrder"))
            after = values.three(node, "jointOrient") if held.is_joint or values.oriented(node) else (0.0, 0.0, 0.0)
            turn = MaMatrix.product(MaMatrix.inverse(MaMatrix.rotation(values.three(node, "rotateAxis"))), turn, MaMatrix.inverse(MaMatrix.rotation(after)))
        angles = MaMatrix.euler(turn, order)
        if held.last:
            angles = MaMatrix.nearest(angles, held.last, order)
        held.last = angles
        return move, [math.degrees(v) for v in angles], scale

    def _held(self, uid: int) -> Dict[str, Any]:
        """What node *uid* rests at: its moves, its pivots and the fixed turns about its own."""
        found = self._settings.get(uid)
        if found is not None:
            return found
        held, values = self.nodes[uid], self.values
        three = lambda attr: np.asarray(values.three(held.node, attr), dtype=np.float64)  # noqa: E731
        found = self._settings[uid] = dict(zip(self.MOVES, (np.array(v, dtype=np.float64) for v in self._stand(held))))
        if held.stacked and uid not in self._told:  # its own, beneath what its offset parent matrix makes of it
            own = values.three(held.node, "translate"), np.degrees(values.turned_whole(held.node, values.three(held.node, "rotate"))), values.three(held.node, "scale")
            found.update(zip(self.MOVES, (np.array(v, dtype=np.float64) for v in own)))
        if uid not in self._told and not held.composed and values.laid_by(held.node) is not None:  # its own, beneath what lays it on a surface
            own = [not values.driven_alone(held.node, f"translate{axis}") for axis in self.AXES]
            found["translate"][own] = np.array(values.own_move(held.node), dtype=np.float64)[own]
        solve = self._chains.get(held.node.id) if uid not in self._told and not held.composed else None
        for name in solve.gives(held.node) if solve is not None else ():  # its own, beneath the solve
            plugs = [f"{name}{axis}" for axis in self.AXES]
            kept = [solve.in_part and not values.driven_alone(held.node, plug) or values.holds(held.node, plug) for plug in plugs]
            if any(kept):
                own = [float((values.own(held.node, plug) if keeps else now) or 0.0) for plug, keeps, now in zip(plugs, kept, values.three(held.node, name))]
                found[name] = np.degrees(values.turned_whole(held.node, own)) if name == "rotate" else np.array(own, dtype=np.float64)
        for name in self.MOVES:  # its own, beneath what a constraint gives of it
            for at, axis in enumerate(self.AXES if uid not in self._told and not held.composed else ()):
                own = values.own_apart(held.node, f"{name}{axis}")
                if own is not None:
                    found[name][at] = math.degrees(own) if name == "rotate" else own
        found["scale"] = np.array(self._least(held)(found["scale"]))
        found["pivots"], found["axes"] = super().pivots(uid), (None, None)
        if not held.composed:
            if held.is_joint:
                after = np.degrees(three("jointOrient"))
                whole = values.whole(held.node)
                if whole is not None:  # the two are the one rest of its bone
                    found["axes"] = (self.turned(np.degrees(MaMatrix.euler(MaMatrix.mul(whole, MaMatrix.rotation(np.radians(after))))))[0], None)
                    return found
            else:
                found["pivots"] = self._turned_about(uid)
                # a type that holds a joint orient turns by it after its own (HumanIK's effector)
                after = np.degrees(three("jointOrient")) if values.oriented(held.node) else np.zeros(3)
            found["axes"] = tuple(self.turned(turn)[0] if turn.any() else None for turn in (after, np.degrees(three("rotateAxis"))))
        elif self.origin(uid) is not None:  # a rig writes its translate; it turns about its pivot still
            found["pivots"] = self._turned_about(uid)
        return found

    def _turned_about(self, uid: int) -> Tuple[Any, Any, Any, Any]:
        """As :meth:`pivots`: a node's one point (:meth:`origin`) as both of them, since its
        place here has no shear and Maya's two are that point with it alone; else as filed."""
        found = self.origin(uid)
        if found is None:
            return self._pivots(self.nodes[uid].node)
        origin, offset = found
        return origin, offset - origin, origin, np.zeros(3)

    def _pivots(self, node: MaNode) -> Tuple[Any, Any, Any, Any]:
        """What the transform *node* turns about and how far that is moved, then the same of its size."""
        return tuple(np.asarray(self.values.three(node, attr), dtype=np.float64) for attr in self.PIVOTS)

    def origin(self, uid: int) -> Optional[Tuple[Any, Any]]:
        """As :meth:`PlacedNodes.origin`: a transform's, which a rig that writes its translate
        leaves it too (:meth:`about`). A joint has none."""
        if uid not in self._origins:
            self._origins[uid] = self._origin_of(self.nodes[uid].node)
        return self._origins[uid]

    def _origin_of(self, node: MaNode) -> Optional[Tuple[Any, Any]]:
        if self.scene.is_a(node, "joint") or self._own_framed(node):
            return None
        pivots, size = self._pivots(node), self._still_size(node)
        if size is None and self._moved_pivot(node):
            return None
        found = self.about(pivots, *(size or ()))
        reach = max(1.0, float(np.abs(pivots).max()))
        return found if found is not None and float(np.abs(found).max()) > self.ONE_POINT * reach else None

    def lights(self, node: MaNode) -> bool:
        """Whether what *node* draws is a light, and nothing before it (``MaManyShapes.things``): it
        shines from the node's own frame, whatever point that turns about."""
        lit = {shape.id for shape in MaMesh.under(self.values, node) if self.scene.is_a(shape, "light") or shape.type in MaLights.ARNOLD}
        return bool(lit) and all(shape.id in lit for thing in MaManyShapes.things(self.values, node)[:1] for shape in thing)

    #: What of a node says nothing of how large it is, to whatever reads it.
    UNSIZED = ("translate", "rotate", "visibility", "message", "instObjGroups", "parentMatrix", "parentInverseMatrix")

    def sizes_alone(self, uid: int) -> bool:
        """Whether how large node *uid* is, each way, is told by its scale alone (:meth:`sizes_itself`), and
        nothing hangs under it or turns about a point of its own: so what draws it as large may tell that
        otherwise."""
        node = self.nodes[uid].node
        holds = any(self.scene.is_a(self.scene.nodes[kid], "transform") for kid in node.children)
        about = np.any(self._pivots(node)) or self._moved_pivot(node) or any(self.values.three(node, "shear"))
        return not (holds or about) and self.sizes_itself(uid)

    def sizes_itself(self, uid: int) -> bool:
        """Whether the scale of node *uid* stands, or plays by keys of its own in what plays alone, and
        nothing else gives it, holds it within limits or reads it: its numbers may then be others."""
        node = self.nodes[uid].node
        given = {plug: self.scene.nodes[source[0]] for plug, source in node.sources.items() if plug.startswith(("scale", "shear"))}
        own = all(plug in ("scaleX", "scaleY", "scaleZ") and self.values.in_time(curve) and not self.values.warped(curve) for plug, curve in given.items())
        told = any(ends and not plug.startswith(self.UNSIZED) and MaText.leaf(plug) not in node.added for plug, ends in node.outs.items())
        return own and not told and "scale" not in self.limits(uid) and not any("scale" in self.curves(take).get(uid, {}) for take in self.takes() if take != self.TAKE)

    def frames_own(self, uid: int) -> bool:
        return self._own_framed(self.nodes[uid].node)

    def _own_framed(self, node: MaNode) -> bool:
        """:meth:`frames_own` of *node*: a lattice bends, a light shines and a camera looks from there."""
        return node.id in self._lattice_parts or self.lights(node) or any(shape.type == "camera" for shape in MaMesh.under(self.values, node))

    def leaned(self, uid: int, center: Any) -> Any:
        node = self.nodes[uid].node
        shear, size, hinge = self.values.three(node, "shear"), self.setting(uid, self.MOVES[2]), self.pivots(uid)[2]
        if not any(shear) or not np.all(size) or self.scene.is_a(node, "joint"):
            return center
        lean = np.asarray(MaMatrix.shearing(shear), dtype=np.float64).reshape(4, 4)[:3, :3]
        return hinge + ((np.asarray(center) - hinge) * size) @ lean / size

    def constrained(self, uid: int) -> bool:
        node = self.nodes[uid].node
        given = [source[0] for name in self.MOVES[:2] for axis in self.AXES for source in (self.values.source(node, f"{name}{axis}"),) if source is not None]
        mixed = [self.scene.nodes.get(source[0]) for one in given if one.type == "pairBlend" for source in one.sources.values()]
        return any(one is not None and self.scene.is_a(one, "constraint") for one in (*given, *mixed))

    def _moved_pivot(self, node: MaNode) -> bool:
        """Whether something moves a point *node* turns or sizes about, or how far one was moved."""
        return any(self.values.source(node, f"{name}{axis}") is not None for name in self.PIVOTS for axis in "XYZ")

    def _still_size(self, node: MaNode) -> Optional[Tuple[Any, Any]]:
        """The scale and the shear of *node* where nothing moves them, nor its pivots."""
        moved = any(self.values.source(node, name) is not None for name in ("scaleX", "scaleY", "scaleZ", *self.CARRIED))
        return None if moved or self._moved_pivot(node) else (self.values.three(node, "scale"), self.values.three(node, "shear"))

    @classmethod
    def about(cls, pivots: Sequence[Any], size: Optional[Any] = None, shear: Sequence[float] = (0.0, 0.0, 0.0)) -> Optional[Tuple[Any, Any]]:
        """``(origin, offset)``: the one point a transform of the *pivots* (:attr:`PIVOTS`)
        turns and sizes about, and how far that stands from its translate. Its scale pivot
        where that, moved, is its rotate pivot, as Maya moves a pivot. Where the two stand
        apart, a turn about one point and a *size* (its scale, still, and its *shear*) about
        another are the same turn and size about a third. ``None`` where the size may move
        (``None``) or is flat: no one point is both.

        Example:
            >>> origin, offset = MaNodes.about(((4, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0)), (2, 1, 1))
            >>> origin.tolist(), offset.tolist()
            ([2.0, 0.0, 0.0], [4.0, 0.0, 0.0])
        """
        pivot, shift, hinge, slide = (np.asarray(v, dtype=np.float64) for v in pivots)
        if cls._as_one(pivot, shift, hinge, slide):
            return hinge, shift + pivot
        if size is None or not np.all(size):
            return None
        sized = np.asarray(MaMatrix.mul(MaMatrix.scaling(size), MaMatrix.shearing(shear)), dtype=np.float64).reshape(4, 4)[:3, :3]
        return hinge + (pivot - hinge - slide) @ np.linalg.inv(sized), shift + pivot

    @classmethod
    def _as_one(cls, pivot: Any, shift: Any, hinge: Any, slide: Any) -> bool:
        reach = max(1.0, float(np.abs((pivot, shift, hinge, slide)).max()))
        return float(np.abs(slide + hinge - pivot).max()) <= cls.ONE_POINT * reach

    #: What rides by name of a transform the one point it lands about (:meth:`about`) does
    #: not tell: its two pivots, and how far each was moved.
    APART = PIVOTS

    def apart(self, uid: int, moved: bool = False, lost: bool = False) -> Dict[str, List[float]]:
        """``{name: value}`` of :attr:`APART` on node *uid* where its two pivots are no one
        point and it lands about another all the same; with *moved* where its pivot was moved
        too, for a reader with no place to keep how far; and with *lost* whatever they are, for one
        that keeps none of them."""
        node = self.nodes[uid].node
        if lost:
            return {name: value.tolist() for name, value in zip(self.APART, self._pivots(node))}
        size = self._still_size(node)
        if size is None or self.scene.is_a(node, "joint") or node.id in self._lattice_parts:
            return {}
        pivots = self._pivots(node)
        if self._as_one(*pivots) and not (moved and pivots[1].any()) or self.about(pivots, *size) is None:
            return {}
        return {name: value.tolist() for name, value in zip(self.APART, pivots)}

    def _center(self, node: MaNode) -> Any:
        """Where the point *node* lands about stands in its own space (:meth:`origin`)."""
        found = self._origin_of(node)
        return np.zeros(3) if found is None else found[0]

    def setting(self, uid: int, name: str) -> Any:
        return self._held(uid)[name]

    #: What a joint's bone is drawn as long as where the app that wrote the file said so
    #: and Maya holds no length (a joint has none): a length attribute of the joint, in its
    #: own space as the translate of what hangs under it, so its groups may size it, which
    #: a writer gives only where a reader would draw it otherwise (``PlacedNodes.length``).
    BONE_LENGTH = "boneLength"

    #: How wide a joint's bone is drawn at its tail, in the joint's own space, where the
    #: app that wrote the file said so: a joint has one radius (``PlacedNodes.tail_radius``).
    BONE_TAIL = "boneTailRadius"
    #: How a joint's bone stands from its joint: the angles, in degrees, a rotate of the joint's
    #: own axes makes the bone's of (its Y runs along it). A joint's axes are free of its bone,
    #: so a reader points one at its children; the app that wrote the file says so where its
    #: bone runs another way (``PlacedNodes.bone_axes``).
    BONE_AXES = "boneAxes"
    #: Whether a joint's bone is joined to the one above it: said, off, of one that only stands
    #: at that one's tail, where a reader would join the two (``PlacedNodes.joins``).
    BONE_JOINED = "useConnect"
    #: What a writer gives a joint of its bone's shape: no note a person gave it.
    BONE_SHAPE = (BONE_LENGTH, BONE_TAIL, BONE_AXES, BONE_JOINED)

    GIVEN_NAME = MaText.GIVEN_NAME
    #: Maya's switches that hide a node and another app may have no word for, by where they
    #: are: the node's own (a drawing override, its level of detail) and what it draws (a
    #: shape's own switch). A reader carries each by name where it hides (:meth:`hides`).
    HIDES = {"own": ("overrideEnabled", "overrideVisibility", "lodVisibility", "visibility"), "drawn": ("visibility",)}
    #: Another app's switches, given a node where they are not the pair Maya's
    #: ``visibility`` stands for (its viewport and its renders, both): a hide in one view
    #: alone, in every viewport, in renders. Maya hides the node as nearly as it can
    #: (``visibility`` off, or its shapes' render switches off), and a reader carries them back.
    SWITCHES = ("hideInViewport", "disableInViewports", "disableInRenders")
    #: The last two of those again, of a node whose ``visibility`` plays one of them alone: whether the
    #: other, which stands still, hides it. Told only while something plays it (:meth:`still`), so a
    #: node whose keys a person takes off in Maya shows as it does there.
    STILL = ("stillInViewports", "stillInRenders")
    #: What a writer turns off of the shapes of a node hidden in renders alone.
    UNRENDERED = ("primaryVisibility", "castsShadows", "visibleInReflections", "visibleInRefractions")
    #: Another app's switches of a grouping, given the set it is (:meth:`set_switches`):
    #: its object's, and its leaving the view out whole. Maya's sets hide nothing: a writer
    #: hides what they hold as nearly as it can, which a reader gives back to the grouping.
    SET_SWITCHES = (*SWITCHES, "excludeFromViewLayer")
    #: How another app draws a node that draws nothing of its own, by that app's words, each
    #: given it where a reader would draw it otherwise: its kind of handle, and, of one Maya
    #: draws not at all, how large (:meth:`look`).
    LOOK = ("emptyDisplayType", "emptyDisplaySize")
    #: A joint's Draw Style that draws no bone.
    UNDRAWN = 2
    #: Maya's turn of a node beneath its own ``rotate``, which another app may hold in no slot
    #: of its own: a reader carries it by name, and a writer turns the node by it again.
    AXIS = "rotateAxis"
    #: And the order it turns in, where the other app holds its turn by no angles.
    ORDER = "rotateOrder"
    #: And its name for the turn a joint counts its own from, which a bone's rest holds with
    #: the turn the joint was bound at.
    ORIENT = "jointOrient"
    #: Maya's switch by which a joint sets its parent joint's size aside. Under no joint it does
    #: nothing, and says something only once the joint is hung on one: it rides off by its name.
    ASIDE = "segmentScaleCompensate"
    #: How another app keys a node's turn (its ``rotation_mode``, by its own words), given it
    #: where a reader would land it otherwise (:meth:`turn_mode`): Maya keys every turn by its
    #: three angles.
    TURN_MODE = "rotationMode"
    #: The words of it that key a turn by no angles of an order.
    QUATERNION, AXIS_ANGLE = "QUATERNION", "AXIS_ANGLE"
    #: What the light, or the camera, of a node is called where others have the same one: each
    #: has a shape of its own in Maya, whose light lights from the first place it hangs in and
    #: no other (measured in 2025). And what of a node that no shape is named for is called, where
    #: that is not the node's own name: its light, its armature.
    SHARED = "sharedData"
    #: What a writer gives a node for a reader to restore: no note a person gave it.
    MARKS = (*BONE_SHAPE, MaBendyBone.MARK, GIVEN_NAME, SHARED, *SET_SWITCHES, *STILL, *LOOK, TURN_MODE, MaEval.WHOLE, MaEval.KEYED_AXES, MaEval.HOLDS, MaEval.STACK, MaEval.STACK_FRAME, MaEval.KEPT_ON, MaEval.KEPT_READS, MaEval.ALIGNED, MaShaders.SOURCE, MaClips.SLOT, MaClips.TRACKS)
    #: Maya's own of a locator that another app's one size of a handle does not tell, which a
    #: reader carries by name where they do not (:meth:`locator`).
    LOCATOR = ("localPosition", "localScale")
    #: How large a handle that is no locator draws itself (HumanIK's effector).
    SIZED = "radius"
    #: Maya's own attributes of a transform another app's node has no channel for, which ride
    #: that node by name (keys too: :meth:`curves`) where any is set (:meth:`carried`): its
    #: shear, which a reader there shows as nearly as its app can.
    CARRIED = ("shearXY", "shearXZ", "shearYZ")
    #: What says a curve is a strand, a thing with a thickness that is rendered, and how
    #: thick: Arnold's own controls of a curve, and how far it reaches about each of its
    #: points where that is no one width (:meth:`strands`). No note.
    STRAND = ("aiRenderCurve", "aiCurveWidth", "aiCurveShader", "radius")
    #: What a display layer holds of its wiring, no setting of it (:meth:`layers`).
    LAYER_WIRING = ("identification", "ufeMembers")
    #: What of a display layer something may play: what it colors by, its RGB as one, and its switches.
    LAYER_PLAYS = (*MaColors.LAYER, MaColors.RGB, "visibility", "levelOfDetail", "shading", "texturing", "playback", "hideOnPlayback")

    def layers(self) -> Dict[str, Tuple[List[int], Dict[str, Any]]]:
        """``{a display layer's name (:meth:`called`): (the nodes it draws, taken here; what the file sets of
        it)}``: each layer a person made, whose switch hides what it draws as Maya's own
        does (:meth:`undrawn` leaves that out), and what is said of it (its
        ``visibility``, its ``displayType``, its ``color``, its place) but its wiring
        (:attr:`LAYER_WIRING`): of what something plays, what it is now."""
        out: Dict[str, Tuple[List[int], Dict[str, Any]]] = {}
        for node in self.scene.nodes.values():
            if node.type != "displayLayer" or node.default or node.name == "defaultLayer":
                continue
            members = [self.of_node[uid] for uid, plug in node.outs.get("drawInfo", ()) if plug == "drawOverride" and uid in self.of_node]
            said = {name: value for name, value in node.values.items() if name not in self.LAYER_WIRING and name not in self.MARKS}
            for plug in self._layer_played(node):
                said.update({part: self.values.number(node, part) for part in self.scene.children_of(node, plug) or (plug,)})
            out[self.called(node)] = (members, said)
        return out

    def layer_plays(self) -> Dict[str, Tuple[MaNode, List[str]]]:
        """``{a display layer's name (:meth:`called`): (its node, which of :attr:`LAYER_PLAYS` something
        plays)}``."""
        layers = [node for node in self.scene.nodes.values() if node.type == "displayLayer"] if self.span else ()
        return {self.called(node): (node, played) for node, played in ((node, self._layer_played(node)) for node in layers) if played}

    def _layer_played(self, node: MaNode) -> List[str]:
        return [plug for plug in self.LAYER_PLAYS if any(part in node.sources for part in (plug, *self.scene.children_of(node, plug)))] if node.sources else []

    def set_switches(self, name: str) -> Dict[str, bool]:
        """``{switch: True}`` of another app the set *name* was given (:attr:`SET_SWITCHES`)."""
        node = self._set_named(name)
        return {switch: True for switch in self.SET_SWITCHES if node is not None and switch in node.added and self.values.get(node, switch)}

    def set_notes(self, name: str) -> Dict[str, Any]:
        """``{name: value}`` of what the set *name* was given (as :meth:`notes`)."""
        node = self._set_named(name)
        return {} if node is None else self.noted(node, node.added, but=self.MARKS)

    def set_abouts(self, name: str) -> Dict[str, Dict[str, Any]]:
        """What is said about each of :meth:`set_notes` beside its value (as :meth:`abouts`)."""
        node = self._set_named(name)
        return {} if node is None else {attr: self.said_about(node, attr) for attr in node.added}

    def _set_named(self, name: str) -> Optional[MaNode]:
        return next((node for node in self.scene.nodes.values() if node.type == "objectSet" and self.called(node) == name), None)

    def hides(self, uid: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """``({switch: value}, {switch: value})``: what hides node *uid* by a switch another
        app may have no word for, on the node and on what it draws (:attr:`HIDES`), each
        only where it hides and no keys or wire set it; and the switches of another app it
        was given (:attr:`SWITCHES`), on the node, while it is hidden so (:meth:`_given_off`). Its own ``visibility`` is one only where
        something else hides it as well (what it hangs under, another switch of its own, that
        of what it draws): hidden either way, another app says it once."""
        held, values = self.nodes[uid], self.values
        node, own, drawn = held.node, {}, {}

        def set_alone(at: MaNode, *plugs: str) -> bool:
            return all(values.source(at, plug) is None for plug in plugs)

        if values.get(node, "overrideEnabled") and not values.get(node, "overrideVisibility") and set_alone(node, "overrideEnabled", "overrideVisibility"):
            own.update(overrideEnabled=True, overrideVisibility=False)
        if not values.get(node, "lodVisibility") and set_alone(node, "lodVisibility"):
            own["lodVisibility"] = False
        shapes = [s for s in MaMesh.under(values, node) if not values.get(s, "intermediateObject")]
        if shapes and all(not values.get(s, "visibility") and set_alone(s, "visibility") for s in shapes):
            drawn["visibility"] = False
        if self._off(uid) and (own or drawn or self.blinks(uid) or self._off_above(uid)):
            own[self.SHOWN] = False
        own.update((name, True) for name in self.SWITCHES if name in node.added and values.get(node, name) and self._given_off(uid, name, shapes))
        return own, drawn

    def _given_off(self, uid: int, name: str, shapes: Iterable[MaNode]) -> bool:
        """Whether node *uid*, which draws *shapes*, is still hidden as the switch *name* of another app
        says it was: a person may have shown it in Maya since. Where its visibility plays, that says what
        the other app's flags do, and its eye alone is a switch beside it."""
        if self.switched(uid) or self.blinks(uid):
            return name == self.SWITCHES[0]
        unrendered = [not self.values.get(shape, plug) for shape in shapes for plug in self.UNRENDERED if self.scene.canon(shape, plug) is not None]
        return self._unseen(uid) or name == self.SWITCHES[2] and (any(unrendered) or not unrendered)

    def _unseen(self, uid: int) -> bool:
        """Whether Maya's screen shows nothing of node *uid* as the scene rests, whatever hides it."""

        def overridden(node: MaNode) -> bool:
            return bool(self.values.get(node, "overrideEnabled")) and not self.values.get(node, "overrideVisibility")

        shapes = [s for s in MaMesh.under(self.values, self.nodes[uid].node) if not self.values.get(s, "intermediateObject")]
        if shapes and all(overridden(s) or not self.values.get(s, "visibility") for s in shapes):
            return True
        at: Optional[int] = uid
        while at in self.nodes:
            if self._off(at) or overridden(self.nodes[at].node):
                return True
            at = self.hangs_under(at)
        return False

    def still(self, uid: int) -> Tuple[Optional[bool], Optional[bool]]:
        """Of node *uid*, whether each switch of another app that its visibility does not play hides it
        (:attr:`STILL`): ``None`` of one that it does, and of both where nothing plays it."""
        node = self.nodes[uid].node
        plays = self.switched(uid) or self.blinks(uid)
        view, render = (bool(self.values.get(node, name)) if plays and name in node.added else None for name in self.STILL)
        return view, render

    def switched(self, uid: int) -> bool:
        """Whether something plays whether node *uid* shows, its keys or a wire: :meth:`shown`
        is where the scene rests then, no more."""
        return self.values.source(self.nodes[uid].node, self.SHOWN) is not None

    def _off(self, uid: int) -> bool:
        return not self.shown(uid) and not self.switched(uid)

    def _off_above(self, uid: int) -> bool:
        above = self.hangs_under(uid)
        while above in self.nodes:
            if self._off(above):
                return True
            above = self.hangs_under(above)
        return False

    def unnamed_shape(self, uid: int) -> str:
        """What a person called the shape of the light or the locator node *uid* is, which an app may have no
        name of its own for; ``""`` where Maya named it (``MaText.shape_of``), or the node draws anything else."""
        node = self.nodes[uid].node
        shapes = list(MaMesh.under(self.values, node))
        if len(shapes) != 1 or not (shapes[0].type == "locator" or self.scene.is_a(shapes[0], "light")):
            return ""
        return "" if shapes[0].name == MaText.shape_of(node.name) else MaText.given(shapes[0])

    def look(self, uid: int) -> Dict[str, Any]:
        """``{name: value}`` of how the app that wrote the file draws node *uid*, as far as it
        says so (:attr:`LOOK`)."""
        node = self.nodes[uid].node
        return {name: self.values.get(node, name) for name in self.LOOK if name in node.added}

    def locator(self, uid: int) -> Tuple[Optional[float], Dict[str, List[float]]]:
        """``(how large node *uid*'s locator is drawn, {name: value})``, or the node itself where
        its type draws a handle of its own (:attr:`SIZED`): the one length of its arms, ``None`` for one of uneven arms or no locator, and what that does not tell
        of it (:attr:`LOCATOR`): where it stands in its node, and its arms where uneven."""
        shape = next((s for s in MaMesh.under(self.values, self.nodes[uid].node) if s.type == "locator"), None)
        if shape is None:
            held = self.nodes[uid]
            draws = self.scene.types.oriented(held.node.type) and self.SIZED in self.scene.types.rows(held.node.type)
            return (self.values.number(held.node, self.SIZED) if draws else None), {}
        place, sizes = ([float(v) for v in self.told(shape, name)] for name in self.LOCATOR)
        drawn = MaEval.scales(self.scene.worked)["distance"]  # an arm is its size times the scene's working unit (measured in 2025)
        sizes = [size * drawn for size in sizes]
        even = min(sizes) > 0.0 and max(sizes) - min(sizes) <= 1e-6 * max(sizes)
        beside = {self.LOCATOR[0]: place} if any(place) else {}
        return (sizes[0], beside) if even else (None, {**beside, self.LOCATOR[1]: sizes})

    def carried(self, uid: int) -> Dict[str, float]:
        """``{name: value}`` of :attr:`CARRIED` on node *uid*, all of them where any is set or
        keyed; none of a joint's, whose shear places it whole."""
        held, values = self.nodes[uid], self.values
        if held.is_joint or not any(values.get(held.node, name) or values.source(held.node, name) is not None for name in self.CARRIED):
            return {}
        return {name: float(values.get(held.node, name) or 0.0) for name in self.CARRIED}

    @staticmethod
    def given(node: MaNode) -> str:
        """*node*'s name as its author gave it (``MaText.given``)."""
        return MaText.given(node)

    def called(self, node: MaNode) -> str:
        """What *node*, a set or a display layer, is told by: the name its author gave it, which
        the first alone holds of two that have it (a double made in Maya keeps what its original
        was given); any other its own, which Maya gives to no other of its kind."""
        if node.type not in self._called:
            kind = [held for held in self.scene.nodes.values() if held.type == node.type]
            names, taken = self._called.setdefault(node.type, {}), {held.name for held in kind}
            for held in kind:
                given = self.given(held)
                names[held.id] = held.name if given in taken else given
                taken.add(names[held.id])
        return self._called[node.type][node.id]

    def length(self, uid: int) -> Optional[float]:
        return self._shape(uid, self.BONE_LENGTH)

    def bone_axes(self, uid: int) -> Optional[Any]:
        node = self.nodes[uid].node
        if self.BONE_AXES not in node.added:
            return None
        turn = np.reshape(MaMatrix.rotation([math.radians(float(self.values.get(node, f"{self.BONE_AXES}{x}") or 0.0)) for x in "XYZ"]), (4, 4)).T
        return np.where(np.abs(turn - turn.round()) < 1e-9, turn.round(), turn)  # a quarter turn is one

    def tail_radius(self, uid: int) -> Optional[float]:
        return self._shape(uid, self.BONE_TAIL)

    def joins(self, uid: int) -> bool:
        """As the file says; where it does not, a joint nothing draws alone: what is drawn is a
        control, which a hand moves. (Bug, fixed 2026-12-30: one resting at its parent's end was
        joined to it, and no hand could move it.)"""
        said, held = self._shape(uid, self.BONE_JOINED), self.nodes[uid]
        return said != 0.0 if said is not None else held.is_joint and not next(iter(MaManyShapes.things(self.values, held.node)), None)

    def _shape(self, uid: int, name: str) -> Optional[float]:
        node = self.nodes[uid].node
        return float(self.values.get(node, name)) if name in node.added else None

    #: Each constraint's rest of a setting it gives: ``{setting: {type: rest attribute}}``.
    RESTS = {
        "translate": dict.fromkeys(("pointConstraint", "parentConstraint", "pointOnPolyConstraint"), "restTranslate"),
        "rotate": dict.fromkeys(("orientConstraint", "parentConstraint", "pointOnPolyConstraint", *MaEval.AIMS.values()), "restRotate"),
        "scale": {"scaleConstraint": "restScale"},
    }

    def rest(self, uid: int) -> Dict[str, Any]:
        """Maya keeps no value of a channel a constraint drives: the node's own is the
        constraint's rest, where its rest is on (``enableRestPosition``, on as Maya makes one);
        of one mixed with its own, that (``MaEval.own_apart``); of an axis the constraint
        skips, what the node holds, which its rest says as it was made."""
        node, out = self.nodes[uid].node, {}
        for name, kinds in self.RESTS.items():
            own = [self.values.own_apart(node, f"{name}{axis}") for axis in "XYZ"]
            if None not in own:
                own = np.array(own, "f8")
                out[name] = np.degrees(own) if name == "rotate" else own
                continue
            held = [self.values.source(node, f"{name}{axis}") for axis in "XYZ"]
            made = {source[0].id: source[0] for source in held if source}
            if len(made) != 1:
                continue  # none drives it, or more than one: no one rest
            (constraint,) = made.values()
            if constraint.type in kinds and self.values.get(constraint, "enableRestPosition"):
                given = self.values.three(constraint, kinds[constraint.type])
                rest = np.array([value if source else self.values.own(node, f"{name}{axis}") or 0.0 for value, source, axis in zip(given, held, "XYZ")], "f8")
                out[name] = np.degrees(rest) if name == "rotate" else rest
        return out

    #: What a constraint's rest is called, on a node another app holds none for.
    RESTED = ("restTranslate", "restRotate", "restScale")
    #: How far a rest stands from where its constraint holds its node and is there, in
    #: centimeters and degrees: what two apps' arithmetic leaves between.
    RESTS_THERE = 1e-4

    def rests_apart(self, uid: int) -> Dict[str, Tuple[float, ...]]:
        """``{"restTranslate": (x, y, z), "restRotate": ...}``: node *uid*'s rests
        (:meth:`rest`), in centimeters and degrees, each only where one constraint gives it and
        it is not where that holds the node: one another app's node may have no place for."""
        node, out = self.nodes[uid].node, {}
        over = self.anim_layers.over.get(node.id, {})
        for (name, kinds), said in zip(self.RESTS.items(), self.RESTED):
            sources = [over[plug][0] if plug in over else self.values.source(node, plug) for plug in (f"{name}{axis}" for axis in "XYZ")]
            if not any(source and source[0].type in kinds for source in sources):
                continue  # nothing holds it, or a mix whose own is the node's
            if over and None not in sources:  # beneath layers: the node's own is what those play
                held, what = next(source[0] for source in sources if source[0].type in kinds), f"constraint{name.capitalize()}"
                rest, stands = (np.array(self.values.three(held, plug), "f8") for plug in (kinds[held.type], what)) if self.values.get(held, "enableRestPosition") else (None, None)
                rest, stands = (None, None) if rest is None else (np.degrees(rest), np.degrees(stands)) if name == "rotate" else (rest, stands)
            else:
                rest = self.rest(uid).get(name)
                stands = np.array(self.values.three(node, name), "f8")
                stands = np.degrees(stands) if name == "rotate" else stands
            if rest is None:
                continue
            if np.abs(rest - stands).max() > self.RESTS_THERE:
                out[said] = tuple(map(float, rest))
        return out

    def _rested(self, uid: int, size: Any = None) -> Any:
        """A joint turns from its orient: with no bind stated it rests there, so its rotate
        is its pose and a key on it lands as set. One that stands by more than its channels
        has no orient apart from its turn, and rests as it stands."""
        held = self.nodes[uid]
        if not held.is_joint or held.composed:
            return super()._rested(uid, size)
        sized = np.ones((1, 3)) if size is None else np.asarray(size, "f8")[None]
        return self.local(uid, {self.MOVES[1]: np.zeros((1, 3)), self.MOVES[2]: sized})[0]

    def pivots(self, uid: int) -> Tuple[Any, Any, Any, Any]:
        return self._held(uid)["pivots"]

    def axes(self, uid: int) -> Tuple[Optional[Any], Optional[Any]]:
        return self._held(uid)["axes"]

    def order(self, uid: int) -> str:
        held = self.nodes[uid]
        return "XYZ" if held.composed else self.ORDERS[int(self.values.number(held.node, "rotateOrder"))]

    def turn_mode(self, uid: int) -> Optional[str]:
        held = self.nodes[uid]
        said = self.values.get(held.node, self.TURN_MODE) if self.TURN_MODE in held.node.added else None
        if isinstance(said, str) and (said in (self.QUATERNION, self.AXIS_ANGLE) or sorted(said) == ["X", "Y", "Z"]):
            return said
        return self.QUATERNION if not held.composed and self.values.plays_quaternion(held.node) else None

    def shown(self, uid: int) -> bool:
        return bool(self.values.get(self.nodes[uid].node, self.SHOWN))

    def bare(self, uid: int) -> bool:
        """By its *Draw Style* (:attr:`UNDRAWN`), where no shape of its own draws it and nothing
        plays the style. A view picks no such joint either (measured on 2025)."""
        return self._own_drawn(uid) and not self.restyles(uid) and int(self.values.number(self.nodes[uid].node, "drawStyle")) == self.UNDRAWN

    def restyles(self, uid: int) -> bool:
        """Whether something plays the *Draw Style* of node *uid*, a joint no shape of its own draws."""
        return self._own_drawn(uid) and self.values.source(self.nodes[uid].node, "drawStyle") is not None

    def _own_drawn(self, uid: int) -> bool:
        held = self.nodes[uid]
        return held.is_joint and not held.curves and held.locator is None

    def locks(self, uid: int) -> Dict[str, Tuple[bool, bool, bool]]:
        flags = self.nodes[uid].node.flags

        def locked(plug: str) -> Optional[bool]:
            return flags.get(plug, {}).get("lock")

        out: Dict[str, Tuple[bool, bool, bool]] = {}
        for family in self.MOVES:
            whole = bool(locked(family))
            axes = tuple(bool(locked(f"{family}{axis}")) if locked(f"{family}{axis}") is not None else whole for axis in "XYZ")
            if any(axes):
                out[family] = axes
        return out

    def undrawn(self, uid: int) -> bool:
        """Whether the screen hides node *uid* for a reason its own switch does not tell: a
        drawing override on it or above it (a display layer's included), or its shapes all
        switched off. A switch keyed or driven is its keys' to say, so such a node is not."""
        held, values = self.nodes[uid], self.values

        def off(node: MaNode) -> bool:  # a layer's switch is the layer's (:meth:`layers`)
            source = values.source(node, "overrideVisibility")
            layered = source is not None and source[0].type == "displayLayer"
            return bool(values.get(node, "overrideEnabled")) and not values.get(node, "overrideVisibility") and not layered

        if values.source(held.node, "visibility") is not None:
            return False
        at: Optional[int] = uid
        while at in self.nodes:
            if off(self.nodes[at].node):
                return True
            at = self.hangs_under(at)
        shapes = list(MaMesh.under(values, held.node))
        return bool(shapes) and all(off(s) or any(not values.get(s, plug) and values.source(s, plug) is None for plug in ("visibility", "lodVisibility")) for s in shapes)

    def veiled(self, uid: int) -> List[str]:
        """The switches by which something hides and shows node *uid*, or what it draws, as the scene plays,
        beside its own ``visibility`` and a display layer: a drawing override's, while that is on, and its
        level of detail's."""
        values, out = self.values, []
        moves = lambda at, plug: (values.source(at, plug) or (None,))[0] is not None and not values.set_apart(at, plug)  # noqa: E731
        for at in (self.nodes[uid].node, *MaMesh.under(values, self.nodes[uid].node)):
            blinks = moves(at, "overrideEnabled")
            if moves(at, "overrideVisibility") and (blinks or values.get(at, "overrideEnabled")) or blinks and not values.get(at, "overrideVisibility"):
                out.append("overrideVisibility")
            if moves(at, "lodVisibility"):
                out.append("lodVisibility")
        return list(dict.fromkeys(out))

    def node_type(self, uid: int) -> Optional[str]:
        """The Maya node type node *uid* returns as where what it lands as does not say it:
        its own where it is a transform or a joint of another type (HumanIK's effector and
        control: ``hikIKEffector``, ``hikFKJoint``) and none of *plain* (a rig's
        apparatus), else ``"locator"`` or ``"group"`` where it is a transform that draws
        nothing but locators, or nothing at all; ``MaManyShapes.KIND`` for one that is there for
        what its parent draws besides; None for any other node."""
        held = self.nodes[uid]
        if held.node.id in self._parted:
            return MaManyShapes.KIND
        own = held.node.type
        if own not in ("transform", "joint") and own not in self._plain:
            return own
        if held.kind != "Null":
            return None
        drawn = self.draws(uid)
        return ("locator" if drawn else "group") if drawn <= {"locator"} else None

    def draws(self, uid: int) -> Set[str]:
        """The types of the shapes node *uid* draws."""
        return {shape.type for shape in MaMesh.under(self.values, self.nodes[uid].node) if not MaRivet.carries(self.values, shape)}

    def girth(self, uid: int) -> Optional[float]:
        return 2.0 * self.values.number(self.nodes[uid].node, "radius", 1.0)

    # ------------------------------------------------------------------ what a person gave it
    def notes(self, uid: int, drawn: bool = False) -> Dict[str, Any]:
        """``{name: value}`` of what was added to node *uid* by hand or by a tool: a number,
        a text, a choice by its number (of a setting, by its word), a vector as a list; and of a transform or joint of
        another type, what the file sets of the attributes its type holds beyond theirs
        (``MaNodeTypes.own``: a HumanIK effector's reach), but what places it; and the
        settings only Maya has (``MaEval.settings``). With *drawn*, those of the shape it
        draws: its mesh, its camera, the first of its curves (the one a curve object's data
        is named for), its light, less what that one's statement says; none where it draws none
        of them."""
        held = self.nodes[uid]
        node = held.drawn if drawn else held.node
        if node is None:
            return {}
        if drawn:
            unseen = self.UNRENDERED if self.SWITCHES[2] in held.node.added or self.still(uid)[1] else ()
            drawn_as = self.STRAND if held.kind == "Strands" else (*self.GIVEN_POINTS, self.VERTEX) if held.curves else ()
            drawn_as += (*LatticeKeys.KINDS, *LatticeKeys.COUNTS) if held.kind == "Lattice" else ()
            rows = self.values.given(node)
            if self.blinks(uid):
                rows = {**rows, self.SHOWN: self.scene.types.rows(node.type)[self.SHOWN]}
            if MaSurface.SPLIT in rows and MaSurface.laid_on(self.values, node) and MaSurface.split(self.values, node) == 1 and MaSurface.turned(self.mesh(uid), 2) is not None:
                unseen = (*unseen, MaSurface.SPLIT)  # what an application that parts each face so says of a surface by itself
            rides: Dict[str, bool] = {}
            if node.type == "mesh":  # what says how it is shown smooth does not ride as well (:meth:`smooth`)
                rides, unseen = MaSmooth.rides(self.values, node, self._parts(uid)), (*unseen, self.UNJOINED)
            elif node is held.light:
                rides = MaLights.rides(self.values, node)
            rows = {**rows, **{name: self.scene.types.rows(node.type)[name] for name, rides_so in rides.items() if rides_so}}
            unseen = (*unseen, *(name for name, rides_so in rides.items() if not rides_so))
            return self.noted(node, rows, but=(self.GIVEN_NAME, *drawn_as, *unseen))
        # Less what a writer gave it to restore (its bone's shape, its name), which is no note.
        rows = self.values.given(node)
        # Where a solve starts: the rig's records say it.
        said = ("preferredAngle",) if self.values.ik_of(node) is not None or MaReach.bends(self.values, node) else ()
        if held.is_joint and held.curves:  # drawn by them alone, as a writer draws a bone's shape: any other way is a note
            rows = {**rows, "drawStyle": self.scene.types.rows(node.type)["drawStyle"]}
            said += ("drawStyle",) if int(self.values.get(node, "drawStyle") or 0) == self.UNDRAWN else ()
        said += tuple(name for name in rows if self.values.LIMIT.match(name))  # :meth:`limits`
        if any(self.scene.nodes[uid].type == "skinCluster" for uid, _plug in node.outs.get("lockInfluenceWeights", ())):
            said += ("lockInfluenceWeights",)  # the skin says it of each joint it binds (``MaSkin.locked``)
        return self.noted(node, rows, but=(*self.MARKS, *said))

    def blinks(self, uid: int) -> bool:
        """Whether what node *uid* draws is shown and hidden as the scene plays by a switch of
        its own (its shapes' :attr:`SHOWN`, one thing setting them all, or like keys), which hides nothing
        the node holds. It is said with the rest of what the shape holds (:meth:`notes`,
        :meth:`crosses`); one that stands still is a switch (:meth:`hides`)."""
        held, values = self.nodes[uid], self.values
        if held.drawn is None and held.locator is None:
            return False
        shapes = [s for s in MaMesh.under(values, held.node) if not values.get(s, "intermediateObject")]
        sources = [values.source(s, self.SHOWN) for s in shapes]
        if None in sources or not sources:
            return False
        said = [self._curve_of(node) if values.in_time(node) else (node.id, plug) for node, plug in sources]
        return all(one == said[0] for one in said[1:])

    def crosses(self, node: MaNode, plug: str) -> bool:
        """Whether a rig says *plug* of *node*, a transform of any kind or the shape one draws
        (:attr:`MaPlaced.drawn`), by its name (``MaEval.crosses``): what lands as a property a
        driver can hold, and be read off."""
        above = self.of_node.get(node.parents[0]) if node.parents else None
        drawn = above is not None and self.nodes[above].drawn is node
        if plug == self.SHOWN and (drawn or above is not None and self.nodes[above].locator is node):
            return self.blinks(above)
        if drawn and node is self.nodes[above].light:  # but what its statement says
            whole = (self.scene.row(node, plug) or ("", "", "", None))[3]
            if {plug, whole} & {*MaLights.SAID, *MaLights.TINTED, MaLights.OUTLINE}:
                return False
        return (drawn or self.scene.is_a(node, "transform")) and self.values.crosses(node, plug)

    def limit_notes(self, uid: int, family: str, axes: Collection[int] = (0, 1, 2)) -> Dict[str, Any]:
        """As :meth:`notes`, the limits of node *uid*'s *family* channels *axes* alone: for a target
        none of whose own channels hold them, keyed or a rig's to set too. An end in force says its number, for
        something may read it; one that is off, and stays so, none."""
        node, word = self.nodes[uid].node, self.values.LIMITED[family]
        rows, every = self.values.settings(node), self.scene.types.rows(node.type)
        for played in (*self.values.limits_play(node), *(name for name in self.values.LIMITS if name.endswith("Enable") and self.values.get(node, name))):
            bound = every[played.replace("Enable", "")][3]  # the three it is one of
            rows.update((name, every[name]) for name in (bound, *((played,) if played.endswith("Enable") else ())))
        others = tuple(f"{word}{axis}Limit" for at, axis in enumerate("XYZ") if at not in axes)
        return self.noted(node, {name: row for name, row in rows.items() if self.values.LIMIT.match(name) and word in name and not any(other in name for other in others)})

    def shared(self) -> Dict[str, List[int]]:
        """``{what it is called: the nodes}`` of each light, or camera, that is one to the app
        that wrote them (:attr:`SHARED`)."""
        out: Dict[str, List[int]] = {}
        for uid, held in self.nodes.items():
            if self.SHARED in held.node.added:
                out.setdefault(str(self.values.get(held.node, self.SHARED)), []).append(uid)
        return out

    def abouts(self, uid: int, drawn: bool = False) -> Dict[str, Dict[str, Any]]:
        """What is said about each of :meth:`notes` beside its value (``MaText.about``), and
        ``past``: which of its ends (``min``, ``max``) what plays it goes past, for Maya holds a
        number at them that a person sets, and none that keys or a wire give it."""
        held = self.nodes[uid]
        node = held.drawn if drawn else held.node
        return {name: self.said_about(node, name) for name in (*node.added, *(name for name in node.flags if name not in node.added))} if node is not None else {}

    def said_about(self, node: MaNode, name: str) -> Dict[str, Any]:
        """What :meth:`abouts` says of the attribute *name* of *node*."""
        said = self.scene.about(node, name)
        past = self._played_past(node, name, said)
        return {**said, "past": past} if past else said

    def _played_past(self, node: MaNode, name: str, said: Mapping[str, Any]) -> Tuple[str, ...]:
        """The words of the ends *said* of the attribute *name* of *node* that what plays it goes
        past: a key curve as far as it reaches, anything else wherever it is moved."""
        ends = {word: float(said[word]) for word in ("min", "max") if word in said}
        low, high = math.inf, -math.inf
        for plug in (self.scene.children_of(node, name) or (name,)) if ends else ():
            fed = self.values.source(node, plug)
            if fed is not None:
                least, most = self._curve_of(fed[0]).reach() if fed[0].type.startswith("animCurve") else (-math.inf, math.inf)
                low, high = min(low, least), max(high, most)
        return tuple(word for word, end in ends.items() if (low < end - CurveRange.NEAR if word == "min" else high > end + CurveRange.NEAR))

    def shader_notes(self, shader: MaNode) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """As :meth:`notes` and :meth:`abouts`, of the material *shader*: the attributes added
        to it, and the settings of its type the file sets that no reading of a material states
        (``MaMaterials.NODE_TABLE``: a Blinn's roll off), where that type is one it can be
        written as again (``MaShading.SHADERS``)."""
        rows = self.values.given(shader) if shader.type in MaShading.SHADERS else shader.added
        told = MaMaterials.NODE_TABLE.get(shader.type) or {}
        notes = self.noted(shader, rows, but=(*self.MARKS, *(told.get("inputs") or ()), *(told.get("values") or ())))
        return notes, {name: self.said_about(shader, name) for name in notes if name in shader.added}

    @classmethod
    def own_name(cls, name: str, node_type: str = "transform", among: Collection[str] = ()) -> str:
        """What a node of *node_type* calls the property a person, or a tool, gave it as *name*
        in another app: as Maya spells it (``UsdLayers.spelled``), with ``_`` after it where a
        reader would take one so called for something else: a writer's own (:attr:`MARKS`), any
        of the type's by its short name (``tx``, ``v``), and by its long one but a setting
        (``MaEval.settable``), or a text about another of the properties *among* which it is one
        (``MaText.BESIDE``). A setting's long name is that setting.

        Parameters:
            name (str): The property's name in that app.
            node_type (str): The type of the node; ``light`` and ``MaShading.SHADER`` stand for each
                type a light, or a material, is written as.
            among (Collection[str]): The names of the properties beside a text; none for a number,
                which is about no other.

        Returns:
            str: The attribute's name.

        Example:
            >>> [MaNodes.own_name(name) for name in ("arm length", "scale", "tx", "overrideColor", "givenName")]
            ['arm_length', 'scale_', 'tx_', 'overrideColor', 'givenName_']
            >>> [MaNodes.own_name("grip_description", among=names) for names in (("grip",), ("reach",))]
            ['grip_description_', 'grip_description']
        """
        name = UsdLayers.spelled(name)
        about = {name[: -len(end)] for end in MaText.BESIDE.values() if name.endswith(end)}
        kept = name in cls.MARKS or name in cls._kept(node_type) or about and any(cls.own_name(each, node_type) in about for each in among)
        return f"{name}_" if kept else name

    @classmethod
    def own_label(cls, attr: str, label: str, node_type: str = "transform") -> str:
        """What another app calls the property a node of *node_type* has as *attr*: its nice name
        *label*, where *attr* is what a node calls a property of that name (:meth:`own_name`),
        else *attr* (an artist's own nice name is no name of a property).

        Example:
            >>> [MaNodes.own_label(*said) for said in (("arm_length", "arm length"), ("tx_", "tx"), ("footRoll", "Roll"))]
            ['arm length', 'tx', 'footRoll']
        """
        about = [label[: -len(end)] for end in MaText.BESIDE.values() if label.endswith(end)]
        return label if label and attr in (cls.own_name(label, node_type), cls.own_name(label, node_type, about)) else attr

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _kept(node_type: str) -> Set[str]:
        """The names a node of *node_type* keeps for its own (:meth:`own_name`), whichever of its
        types it is written as: no setting, but what the statement of a light
        (``MaLights.SAID``), or the reading of a material (``MaMaterials.NODE_TABLE``), says."""
        lit = node_type == "light"
        kept: Set[str] = set()
        settings: Set[str] = set()
        for kind in (node_type, *(LightFactors.lights(MaLights.HOST) if lit else MaShading.SHADERS if node_type == MaShading.SHADER else ())):
            rows, told = MaNodeTypes.get().rows(kind), MaMaterials.NODE_TABLE.get(kind) or {}
            stated = {*MaEval.STATED, *(told.get("inputs") or ()), *(told.get("values") or ()), *(MaLights.SAID if lit else ())}
            kept.update({row[0] for row in rows.values()} - set(rows))
            for attr in rows:
                name, row = attr, rows[attr]
                while name not in stated and (row[3] in stated or (rows.get(row[3]) or ("", ""))[1] in MaText.VECTORS):
                    name, row = row[3], rows[row[3]]  # one number of a vector: the vector
                (kept if name in stated or not MaEval.settable(name, row) else settings).add(attr)
        return kept - settings

    def clip_notes(self, clip: MaClip) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
        """As :meth:`notes` and :meth:`abouts`, of *clip*, one read (``MaClips``)."""
        notes = self.noted(clip.source, clip.source.added, but=self.MARKS)
        return notes, {name: self.scene.about(clip.source, name) for name in notes}

    def noted(self, node: MaNode, rows: Mapping[str, Any], but: Collection[str] = ()) -> Dict[str, Any]:
        """``{name: value}`` of *node*'s attributes *rows*, as :meth:`notes` gives them."""
        out: Dict[str, Any] = {}
        vectors = MaText.VECTORS
        for name, row in rows.items():
            above = rows.get(row[3]) if row[3] else None
            if name in but or any(name.endswith(end) and name[: -len(end)] in rows and word in self.scene.beside(node, name[: -len(end)]) for word, end in MaText.BESIDE.items()):
                continue
            if row[1] in ("message", "compound", "matrix") or {"a", "n"} & set(row[2]) or (above and above[1] in vectors):
                continue
            value = self.told(node, name)
            if row[1] == "t:String":
                out[name] = value if isinstance(value, str) else ""
            elif row[1] == "enum" and name in node.added and name not in self.scene.types.rows(node.type):
                out[name] = int(value or 0)  # what each number says: ``MaText.about``
            elif row[1] == "enum" and name in node.sources:
                out[name] = int(value or 0)  # what moves it works in numbers
            elif row[1] == "enum":
                fields = row[5] if len(row) > 5 and row[5] else {}  # its choices may not count from 0
                out[name] = fields.get(str(int(value or 0)), int(value or 0))
            elif row[1] in vectors and value is not None:
                kinds = {rows[part][1] for part in self.scene.children_of(node, name) if part in rows} if row[1] == MaText.ROW else {""}
                one = bool if kinds == {"Boolean"} else int if kinds <= {"Int", "Short"} else float
                out[name] = [one(v) for v in value]
            elif row[1] in MaText.ARRAYS:
                out[name] = MaText.array_of(node, name) or []
            elif isinstance(value, (bool, int, float)) and not row[1].startswith("t:"):
                out[name] = bool(value) if row[1] == "Boolean" else int(value) if row[1] in ("Int", "Long", "Short", "Byte") else float(value)
        return out

    def links(self, uid: int) -> Dict[str, Tuple[bool, Dict[int, MaNode]]]:
        """``{name: (whether it takes many, {place: the node})}`` of each link node *uid* was
        given to another: an added attribute of the kind ``message`` (``MaText.link``) and
        the node wired into each of its places, ``0`` the one place of a link that takes
        one. A link to nothing is none, unless it takes many; no link is a note
        (:meth:`notes`), and none of a writer's own is a link a person gave (:attr:`MARKS`)."""
        node, out = self.nodes[uid].node, {}
        for name, row in node.added.items():
            if row[1] != "message" or row[3] or name in self.MARKS:
                continue
            many, to = "a" in row[2], {}
            for plug, (end, _out) in node.sources.items():
                stem, _bracket, place = plug.rstrip("]").partition("[")
                if stem == name and (place.isdigit() if many else not place):
                    to[int(place or 0)] = self.scene.nodes[end]
            if many or to:
                out[name] = (many, dict(sorted(to.items())))
        return out

    def told(self, node: MaNode, plug: str) -> Any:
        """What *plug* holds now, as a reader is told it (``MaEval.TOLD``)."""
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
        value = value / self.values.told(node, MaText.leaf(plug))
        return struct.unpack("f", struct.pack("f", value))[0] if row and row[1] == "Float" else value

    # ------------------------------------------------------------------ motion
    def takes(self) -> List[str]:
        """What plays, then each clip a person parked or keeps beside it (:attr:`parked`,
        :attr:`clips`), then what is muted (:attr:`muted`)."""
        beside = [*self.parked, *self.clips, *([self.MUTED] if self.muted else [])]
        return [self.TAKE, *beside] if self.span or beside else []

    def curves(self, take: str = TAKE) -> Dict[int, Dict[str, Dict[int, NodeChannel]]]:
        """What the scene keys: each node's :attr:`MOVES`, its :attr:`SHOWN` and the numbers
        a person gave it, each blend shape
        target's :attr:`WEIGHT`; what a parked *take* does of a node's own."""
        rows, at = self.parked[take].curves if take in self.parked else None, 0.0
        if rows is None and take in self.clips:
            rows, at = self.clips[take].curves, self.clips[take].span[0]
        elif rows is None and take == self.MUTED:
            rows = self.muted
        if rows is not None:  # told once, while those are its rows: each node asks what every take does of it
            if self._beside.get(take, (None,))[0] is not rows:
                self._beside[take] = rows, self._parked(rows, at)
            return self._beside[take][1]
        if self._played is None:
            self._played = self._play() if self.span else {}
        return self._played if take == self.TAKE else {}

    def _parked(self, curves: Iterable[Mapping[str, Any]], at: float = 0.0) -> Dict[int, Dict[str, Dict[int, NodeChannel]]]:
        """:meth:`curves` of keys that play nothing, each said as ``MaKeyStash.read`` says a
        clip's: the keys alone, on the channels they are of. A number a channel holds is one
        key, at the frame *at*."""
        found: Dict[int, Dict[str, Dict[int, NodeChannel]]] = {}
        uids = {held.node.id: uid for uid, held in reversed(self.nodes.items())}
        weights = {(blend.id, plug): target for target, (blend, plug) in self.targets.items()}
        curves = list(curves)
        for joint, axis, rows in self.values.turns_kept(curves):  # about its bone's axes, all three
            if not any(isinstance(row["curve"], MaNode) for row in rows.values()):
                continue
            turned = {plug: self._curve_of(row["curve"]) if isinstance(row["curve"], MaNode) else KeyCurve([CurveKey(at, math.degrees(row["curve"]), interpolation="step")]) for plug, row in rows.items()}
            curves = [said for said in curves if said not in rows.values()]
            as_keyed = self.values.as_keyed(self.values.turned_curves(joint, axis, turned), (row["curve"] for row in rows.values()))
            curves += [{"node": joint, "plug": f"rotate{axis_}", "curve": curve} for axis_, curve in zip(self.AXES, as_keyed) if curve is not None]
        for said in curves:
            node, plug, curve = said["node"], said["plug"], said["curve"]
            uid, channel = uids.get(node.id), self._channel_of(node, plug)
            if (node.id, plug) in weights:
                uid, channel = weights[node.id, plug], (self.WEIGHT, 0)
            if uid is not None and channel is not None:
                by = None if channel[0] in self.MOVES else 1.0 / self.values.told(node, plug)
                if isinstance(curve, MaNode):
                    held = self._channel(curve, by)
                elif isinstance(curve, KeyCurve):
                    held = NodeChannel(curve)
                else:
                    by = by or (math.degrees(1.0) if channel[0] == self.MOVES[1] else 1.0)
                    held = NodeChannel(KeyCurve([CurveKey(at, curve * by, interpolation="step")]))
                found.setdefault(uid, {}).setdefault(channel[0], {})[channel[1]] = held
        return {uid: self._sizes_landed(uid, moves) for uid, moves in found.items()}

    @staticmethod
    def _least(held: MaPlaced) -> Callable[[Sequence[float]], List[float]]:
        """What says the sizes *held* lands with, none of them 0: what is flat keeps its way for what hangs on it or
        follows it. A joint's are Maya's own, for a skin was bound to it at that and no app inverts where it stands."""
        return MaMatrix.sizes if held.is_joint else MaMatrix.landed

    def _sizes_landed(self, uid: int, moves: Dict[str, Dict[int, NodeChannel]]) -> Dict[str, Dict[int, NodeChannel]]:
        """*moves*, the channels of node *uid*, with each key of a size of 0 as that lands (:meth:`_least`)."""
        sized, held = moves.get(self.MOVES[2]) or {}, self.nodes.get(uid)
        flat = [axis for axis, channel in sized.items() if (np.abs(channel.values) < MaMatrix.LEAST).any()]
        if not flat or held is None:
            return moves
        still, out = self.values.three(held.node, self.MOVES[2]), dict(sized)
        for axis in flat:
            curve = sized[axis].curve.copy()
            none = [key for key in curve.keys if abs(key.value) < MaMatrix.LEAST]
            times = [key.time for key in none]
            rows = np.stack([sized[one].curve.values_at(times) if one in sized else np.full(len(none), still[one]) for one in range(3)], axis=1)
            for key, row in zip(none, rows.tolist()):
                key.value = self._least(held)(row)[axis]
            out[axis] = NodeChannel(curve, sized[axis].plays)
            out[axis].layers = sized[axis].layers
        return {**moves, self.MOVES[2]: out}

    def _channel_of(self, node: MaNode, plug: str) -> Optional[Tuple[str, int]]:
        """The setting *plug* of *node* is and its component, as :meth:`curves` tells them;
        ``None`` where it tells of none."""
        if plug[:-1] in self.MOVES and plug[-1:] in self.AXES:
            return plug[:-1], self.AXES.index(plug[-1])
        given = self.values.given(node)
        row = given.get(plug)
        if plug == self.SHOWN or row is not None and row[1] in self.NUMBERS and not (row[3] and row[3] in given):
            return plug, 0
        above = given.get(row[3]) if row is not None and row[3] else None
        if above is None:
            return None
        return (row[3], self.scene.children_of(node, row[3]).index(plug)) if above[1] in MaText.VECTORS else (plug, 0)

    def play_solves(self, uids: Optional[Iterable[int]] = None, numbers: Iterable[str] = ()) -> Dict[int, Set[str]]:
        """Tell each of *uids* by what its solve, or the rig, plays of it (:attr:`solved`,
        :attr:`standing`), and where that stands it, for a reader that builds none over its own;
        and by what the rig plays of it each number that is one of *numbers*, parts of the rig
        (:attr:`rigged`). Without *uids*, all that was not told yet. Each frame is gone to once
        for all of them: ask for them together. A node named by its numbers alone is told those:
        its place waits on, to be asked for.

        Returns:
            ``{node: the settings and numbers told now}``."""
        self.curves()
        if uids is None:
            uids, numbers = [one for one in self._waits if one in self.nodes], [one for one in self._waits if one not in self.nodes]
        placed = [uid for uid in uids if uid in self.solved or uid in self._waits]
        told: Dict[int, Set[str]] = {uid: set(self.MOVES) for uid in placed}
        for one in self._work_out([*told, *numbers]):
            told.setdefault(one.uid, set()).add(one.prop)
        told = {uid: names for uid, names in told.items() if not self._lost(uid)}
        self._told.update(told.keys() & set(placed))
        for uid in told:
            self._settings.pop(uid, None)
            self._rest.pop(uid, None)
            curves = self._curves_so(uid)
            if curves:
                self.curves()[uid] = curves
            else:  # it all stands still, over whatever keys lie beneath
                self.curves().pop(uid, None)
        return told

    def solved_curves(self, uid: int) -> Dict[str, Dict[int, NodeChannel]]:
        """Node *uid*'s curves as its solve, or the rig, plays it (:attr:`solved`,
        :attr:`standing`), its others with them: none of what those hold still, whatever is keyed beneath."""
        self._work_out([uid])
        return self._curves_so(uid)

    def _curves_so(self, uid: int) -> Dict[str, Dict[int, NodeChannel]]:
        """Node *uid*'s curves with what was worked out by now of its solve's, or the rig's, in place of its own."""
        held = dict(self.curves().get(uid, {}))
        for prop, moves in self._solves_play.get(uid, {}).items():
            held[prop] = {axis: move for axis, move in {**held.get(prop, {}), **moves}.items() if move is not None}
        return self._sizes_landed(uid, {prop: moves for prop, moves in held.items() if moves})

    def _work_out(self, asked: Iterable[Union[int, str]]) -> List[_Asked]:
        """Sample what waits of each of *asked* (:attr:`_waits`): a node as it stands on each
        frame, whatever it holds of its own, or a number. Returns what was."""
        self.curves()
        due: Due = {}
        landed: List[_Asked] = []
        for one in [one for one in asked if one in self._waits]:
            if one in self.nodes:
                self.nodes[one].last = None  # its angles run on from its own first frame
            for ask in self._waits.pop(one):
                ask(due, landed)
        self._sweep(due)
        for one in landed:
            self._solves_play.setdefault(one.uid, {}).setdefault(one.prop, {})[one.axis] = None  # it stands still
        for one, curve in self._told_so(landed):
            self._solves_play.setdefault(one.uid, {}).setdefault(one.prop, {})[one.axis] = NodeChannel(curve)
        for one in landed:
            left = self.standing.get(one.uid, {})
            left.get(one.prop, set()).discard(one.axis)
            if not left.get(one.prop, True):
                del left[one.prop]
            if not left:
                self.standing.pop(one.uid, None)
        return [one for one in landed if not self._lost(one.uid)]

    def _contained(self, uid: int, read: Callable[..., Any]) -> Callable[..., Any]:
        """*read*, a part of telling what node or shape *uid* plays: a fault in it costs the motion
        of that one alone (:meth:`_lost`)."""
        name = self.nodes[uid].name if uid in self.nodes else self.targets[uid][0].name
        return functools.partial(self.faults.step, ("motion", uid), f"What plays {name} could not be read: it lands without", read)

    def _lost(self, uid: int) -> bool:
        """Whether what plays *uid* could not be told (:meth:`_contained`): none of it is."""
        return ("motion", uid) in self.faults.left

    def _ask_place(self, held: MaPlaced, channels: Sequence[Tuple[int, str, int]], due: Due, landed: List[_Asked]) -> None:
        """Ask in *due* how *held* stands on each frame it plays over, and in *landed* for the
        curve of each of *channels*, ``(which part of that, the setting, its axis)``."""
        frames, rows = self._stood_too(self._frames(held.node, self._whole(held) and held.parent is not None, held.keeps_size)), []
        stands = self._contained(held.uid, functools.partial(self._stand, held))
        for frame in frames:
            due.setdefault(frame, []).append((rows, stands))
        landed += [_Asked(held.uid, prop, axis, frames, rows, part) for part, prop, axis in channels]

    def _ask_number(self, uid: int, prop: str, axis: int, node: MaNode, plugs: Sequence[str], steps: bool, due: Due, landed: List[_Asked]) -> None:
        """Ask in *due* for what *plugs* of *node* come to (:meth:`_counts`), times each other, on each
        frame they play over, and in *landed* for its curve; with *steps*, that of a switch."""
        frames, taken = self._stood_too(self._frames(node)), []
        read = self._contained(uid, lambda: math.prod(self._counts(node, plug) for plug in plugs))
        for frame in frames:
            due.setdefault(frame, []).append((taken, read))
        landed.append(_Asked(uid, prop, axis, frames, taken, steps=steps))

    def _counts(self, node: MaNode, plug: str) -> float:
        """What *plug* of *node* is as a number another app has: of a deformer's node state, whether
        that works (``MaDeforms.works``)."""
        held = float(self.told(node, plug) or 0.0)
        return MaDeforms.works(held) if self._switches(node, plug) else held

    @staticmethod
    def _switches(node: MaNode, plug: str) -> bool:
        """Whether *plug* of *node* is what switches a deformer on and off."""
        return plug == MaDeformNumbers.STATE and MaDeformNumbers.has(node, plug)

    def _switched(self, curve: KeyCurve) -> Optional[KeyCurve]:
        """What the keys *curve* of a node state play of what they switch: 1 where it is on, 0 where it is
        off (``MaDeforms.works``); ``None`` where it turns between two keys, two alike that it leaves
        along a slope among them, or goes on past them."""

        def turns(key: CurveKey, after: CurveKey) -> bool:
            leaves = key.interpolation != "linear" and any(abs(handle[1]) > 1e-9 for handle in (key.out_handle, after.in_handle))
            return key.interpolation != "step" and (key.value != after.value or leaves)

        if {curve.pre_infinity, curve.post_infinity} & {"linear", "cycle_offset"} or any(map(turns, curve.keys, curve.keys[1:])):
            return None
        for key in curve.keys:
            key.value, key.interpolation = MaDeforms.works(key.value), "step"
        return curve

    def _stood_too(self, frames: List[int]) -> List[float]:
        """*frames*, and the one each node is told as it stands at where they play short of it and a rig is to
        be built, which is measured there (``MaRigReading.section``)."""
        saved = self.values.stands_at
        short = self._rigged is not None and frames and not self.span[0] <= saved <= self.span[1]
        return sorted([*frames, saved]) if short else frames

    def _told_so(self, landed: Iterable[_Asked]) -> Iterator[Tuple[_Asked, KeyCurve]]:
        """The curve of each of *landed* once each frame was gone to, a key on each, but one past
        :attr:`span` (:meth:`_stood_too`) that holds what the end there does; of a switch where it
        turns; of none that nothing moves, and none that is :meth:`_lost`."""
        for one in landed:
            if one.frames and not self._lost(one.uid):
                rows = list(zip(one.frames, one.taken if one.part is None else (row[one.part][one.axis] for row in one.taken)))
                for at, beside in ((0, 1), (-1, -2)):
                    if len(rows) > 1 and not self.span[0] <= rows[at][0] <= self.span[1] and rows[at][1] == rows[beside][1]:
                        del rows[at]
                if one.steps:
                    rows = [row for at, row in enumerate(rows) if at in (0, len(rows) - 1) or row[1] != rows[at - 1][1]]
                yield one, KeyCurve([CurveKey(float(frame), value, interpolation="step" if one.steps else "linear") for frame, value in rows])

    def _left(self, uid: int, prop: str, axis: int, node: MaNode, plug: str) -> Optional[str]:
        """The part of the rig that plays *plug* of *node* (:attr:`rigged`), component *axis* of
        *prop* of *uid*, which then stands there (:attr:`standing`); ``None`` where none does,
        and of each place of a node but the first, which is the one a rig is built on."""
        if self.alone or self._rigged is None or self.of_node.get(node.id, uid) != uid and uid in self.nodes:
            return None
        part = self._rigged(node, plug)
        if part is not None:
            self.standing.setdefault(uid, {}).setdefault(prop, set()).add(axis)
        return part

    def parts_rigged(self, node: MaNode, plugs: Iterable[str]) -> Set[str]:
        """The parts of the rig (:attr:`rigged`) that play *plugs* of *node*, where it plays all
        of them; none where one is not its own to play."""
        parts = {self._rigged(node, plug) for plug in plugs} if self._rigged is not None and not self.alone else {None}
        return set() if None in parts else parts

    def played_by_rig(self, uid: int) -> Collection[str]:
        return self.standing.get(uid, {}).keys()

    #: How many parts of what plays a size a rig gives is looked at the ends of (:meth:`sizes_seen`).
    SEEN = 8

    def sizes_seen(self, uid: int) -> Any:
        prop = self.MOVES[2]
        if self._sized_by_rig is None and self.span and self.standing:
            seen: Dict[int, List[Any]] = {at: [] for at, moves in self.standing.items() if prop in moves}
            start, stop = self.span
            frames = {round(start + (stop - start) * part / self.SEEN) for part in range(self.SEEN + 1)} if seen else ()
            self._sweep({frame: [(rows, functools.partial(self.values.three, self.nodes[at].node, prop)) for at, rows in seen.items()] for frame in frames})
            self._sized_by_rig = {at: np.array(rows, dtype=np.float64) for at, rows in seen.items()}
        return (self._sized_by_rig or {}).get(uid, super().sizes_seen(uid))

    def _sweep(self, due: Due) -> None:
        """Read what is asked for on each frame of *due*, going to each once."""
        for done, frame in enumerate(sorted(due)):
            if self.tick is not None:
                self.tick(done, len(due))
            self.values.go(float(frame))
            for taken, read in due[frame]:
                taken.append(read())
        if due:
            self.values.go(self.values.stands_at)

    def _play(self) -> Dict[int, Dict[str, Dict[int, NodeChannel]]]:
        found: Dict[int, Dict[str, Dict[int, NodeChannel]]] = {}
        due: Due = {}
        landed: List[_Asked] = []
        laid: Dict[Tuple[int, str, int], List[Any]] = {}  # what the animation layers play of each channel

        def channel(uid: int, prop: str, axis: int, curve: Any) -> None:
            found.setdefault(uid, {}).setdefault(prop, {})[axis] = curve if isinstance(curve, NodeChannel) else NodeChannel(curve)

        def layered(uid: int, prop: str, axis: int, node: MaNode, plug: str, by: float, parts: Sequence[Any] = (), own: bool = False) -> None:
            """Key a channel by what its layers play together, a key a frame, and keep them by it;
            of one that plays more than its layers, by the *parts* they are, or by its *own* alone."""
            frames, taken = self._stood_too(self._frames(self.values.source(node, plug)[0])) or [int(self.span[0])], []
            if parts:
                landed.append(_Asked(uid, prop, axis, frames, AnimationLayer.together(parts, frames, MaLayers.none(plug) == 1.0).tolist()))
                return
            read = self._contained(uid, lambda: (self.values.own_apart(node, plug) if own else self.values.number(node, plug)) * by)
            for frame in frames:
                due.setdefault(frame, []).append((taken, read))
            landed.append(_Asked(uid, prop, axis, frames, taken))

        def number(uid: int, prop: str, node: MaNode, plug: str, steps: bool = False, axis: int = 0, beside: Optional[str] = None) -> None:
            """Key *prop* of *uid* by what plays *plug* of *node*, times what stands at *beside* of it."""
            curve, state, share = self.values.keyed(node, plug), self._switches(node, plug), self.values.number(node, beside) if beside else 1.0
            told = None if curve is None else self._curve_of(curve, share / self.values.told(node, MaText.leaf(plug)))
            if state:
                told, steps = told and self._switched(told), True
            elif steps and told is not None and any(key.interpolation != "step" and key.value != after.value for key, after in zip(told.keys, told.keys[1:])):
                told = None  # a switch that turns between two keys, where its curve crosses a half
            by = 1.0 / self.values.told(node, MaText.leaf(plug))
            parts = [] if curve is not None or state else self._layered(node, plug, by)
            if told is not None:
                channel(uid, prop, axis, told if state else self._counts_on(told, curve, share, node, plug))
            elif parts:
                laid[uid, prop, axis] = parts
                layered(uid, prop, axis, node, plug, by)
            elif curve is not None or self._drives(node, plug):
                ask = functools.partial(self._ask_number, uid, prop, axis, node, [plug, beside] if beside else [plug], steps)
                part = self._left(uid, prop, axis, node, plug) if curve is None else None
                if part is None:
                    ask(due, landed)
                else:  # with the place where the record that gives it gives that too
                    self._waits.setdefault(part if "." in part else uid, []).append(self._contained(uid, ask))

        def played(uid: int) -> None:
            """Tell what plays of node *uid*, or ask for it."""
            held = self.nodes[uid]
            node, sampled, waits = held.node, [], []
            turned = [] if held.composed else self.values.whole_curves(node)  # the three angles its keys turn its bone by
            for part, prop in enumerate(self.MOVES):
                for axis, letter in enumerate(self.AXES):
                    plug = f"{prop}{letter}"
                    mixed = None if held.composed else self.values.mixed(node, plug)
                    over = not held.composed and plug in self.anim_layers.over.get(node.id, ())
                    apart = over and mixed is not None and mixed[0].type == "pairBlend"  # beside others of it that layers play
                    at = mixed if mixed is not None and not apart else (node, plug)  # where its own comes in
                    curve = None if held.composed else self.values.keyed(*at)
                    by = math.degrees(1.0) if prop == self.MOVES[1] else 1.0
                    parts = [] if held.composed or curve is not None else self._layered(node, plug, by, at)
                    whole = turned[axis] if turned and prop == self.MOVES[1] else None
                    beneath = over or mixed is not None or self._beneath(held, prop, plug, curve is not None or bool(parts) or whole is not None)
                    left = not parts and curve is None and mixed is None and self._drives(node, plug) and self._left(uid, prop, axis, node, plug)
                    if beneath:
                        self.solved.add(uid)
                    if beneath or left:
                        waits.append((part, prop, axis))
                    if left:  # a record's: it stands there
                        continue
                    if turned and whole is None and prop == self.MOVES[1]:
                        continue  # none of its keys
                    if whole is not None:
                        channel(uid, prop, axis, whole)
                        continue
                    if apart:  # what the mix leaves of it
                        if not parts:
                            layered(uid, prop, axis, node, plug, by, own=True)
                        elif isinstance(parts[0][1], KeyCurve):
                            channel(uid, prop, axis, parts[0][1])
                        continue
                    if parts or mixed is not None and curve is None and self.values.source(*at) is not None:
                        laid[uid, prop, axis] = parts
                        layered(uid, prop, axis, *at, by, parts if over else ())
                        continue
                    if over and curve is None and self.values.source(node, plug)[0].type.startswith(MaLayers.BLEND):
                        layered(uid, prop, axis, node, plug, by, own=True)
                        continue
                    if beneath and curve is None:
                        if held.stacked and self.values.source(node, plug) is not None:
                            layered(uid, prop, axis, node, plug, by)  # what a constraint gives it, under that matrix
                        continue  # else its own there stands still (:meth:`rest`)
                    if curve is not None and self.values.holds(node, plug):
                        continue
                    if curve is not None:
                        channel(uid, prop, axis, self._channel(curve))
                    elif held.composed or self._drives(node, plug):
                        sampled.append((part, prop, axis))
            if sampled:
                self._ask_place(held, sampled, due, landed)
            if waits:
                self._waits[uid] = [self._contained(uid, functools.partial(self._ask_place, held, waits))]
            number(uid, self.SHOWN, node, self.SHOWN, True)
            given = self.values.given(node)
            limits = self.values.limits_play(node) if not held.composed else {}  # each by its own word alone
            for name, row in given.items():
                above = given.get(row[3]) if row[3] else None  # a part of a vector is its axis; of a pair, itself
                if name in limits:
                    continue
                if row[1] in self.NUMBERS and "a" not in row[2] and not (above and above[1] in MaText.VECTORS):
                    number(uid, name, node, name)
                elif row[1] in MaText.VECTORS:  # one property here, each part of it a channel
                    for axis, part in enumerate(self.scene.children_of(node, name)):
                        if part not in limits:
                            number(uid, name, node, part, axis=axis)
            for name in self.carried(uid):
                number(uid, name, node, name)
            for name in limits:
                word = RigGraph.limit_on(*self.values.LIMITS[name])
                number(uid, word, node, name, steps=self.values.LIMITS[name][2])
                if word in self.standing.get(uid, ()):  # a record's to play: what it comes to all the same (:meth:`limits_led`)
                    frames, taken = self._limits_led.setdefault(uid, {})[word] = self._frames(node), []
                    for frame in frames:
                        due.setdefault(frame, []).append((taken, self._contained(uid, functools.partial(self._counts, node, name))))
            for name in self.PIVOTS if self._moved_pivot(node) and not (held.composed or held.is_joint) else ():
                for axis, letter in enumerate(self.AXES):
                    number(uid, name, node, f"{name}{letter}", axis=axis)
            if self.bent(uid):
                self.shapes(uid)
                for step in self.mesh(uid).deforms:
                    if step.type == "cluster" and self.values.source(step, "envelope") is not None:
                        self.weighed(step)
                for step, plug in self.numbers(uid).values():
                    self.weighed(step, plug)
            if held.shaped:
                self.shapes(uid)
                for _at, _axis, by, plug in self.mesh(uid).played:
                    self.weighed(by, plug)
                for step, plug in self.numbers(uid).values():
                    self.weighed(step, plug)

        def weight(at: int) -> None:
            """The same of shape *at* of a blend shape."""
            (blend, plug), plays = self.targets[at], self.scaled_by.get(at) or ()
            alone = len(plays) == 1 and self.values.source(blend, plug) is None
            if not plays:
                number(at, self.WEIGHT, blend, plug)
            elif alone and self.values.keyed(blend, plays[0]) is not None:  # as much of a weight that stands still
                number(at, self.WEIGHT, blend, plays[0], beside=plug)
            else:
                self._ask_number(at, self.WEIGHT, 0, blend, (plug, *plays), False, due, landed)

        for tell, those in ((played, self.nodes), (weight, self.targets)):
            for uid in those:
                self._contained(uid, tell)(uid)
        self._sweep(due)
        for one, curve in self._told_so(landed):
            channel(one.uid, one.prop, one.axis, curve)
        for (uid, prop, axis), parts in laid.items():
            if not self._lost(uid):
                found[uid][prop][axis].layers = parts
        return {uid: self._sizes_landed(uid, moves) for uid, moves in found.items() if not self._lost(uid)}

    def limits(self, uid: int) -> Dict[str, Dict[int, Tuple[Optional[float], Optional[float]]]]:
        held, out = self.nodes[uid], {}
        past = (self.alone or uid in self._told) and self.values.laid_by(held.node) is not None  # where a surface leaves it, which they do not hold
        for plug, sides in (self.values.limits_ever(held.node) if not held.composed else {}).items():
            if past and plug.startswith("translate"):
                continue
            if plug.startswith("rotate"):
                sides = tuple(None if side is None else math.degrees(side) for side in sides)
            out.setdefault(plug[:-1], {})["XYZ".index(plug[-1])] = sides
        return out

    def limits_play(self, uid: int) -> Dict[str, Any]:
        held = self.nodes[uid]
        return {} if held.composed else {RigGraph.limit_on(*self.values.LIMITS[name]): by for name, by in self.values.limits_play(held.node).items()}

    def limits_led(self, uid: int, take: str = TAKE) -> Dict[str, Tuple[Sequence[float], Sequence[float]]]:
        self.curves()
        return self._limits_led.get(uid, {}) if take == self.TAKE else {}

    def limits_called(self, uid: int) -> List[Dict[str, Any]]:
        return self.values.constraints_of(self.nodes[uid].node) or []

    def chained(self, uid: int) -> bool:
        return self._solves(self.nodes[uid].node, "rotate")

    def slides(self, uid: int) -> bool:
        held = self.nodes[uid]
        return super().slides(uid) if self.alone else not held.composed and self.values.slides(held.node)

    def spells(self, uid: int) -> bool:
        held = self.nodes[uid]
        return not self.alone and not held.composed and not self._solves(held.node, "rotate") and held.node.id not in self._snapped and self.values.spells(held.node)

    def led(self, uid: int) -> bool:
        """Whether a rig sets the turn of node *uid* (a constraint, a solve, a wire) and no
        key of its own lies on it, whose curve is about the node's own axes."""
        if self.alone:
            return False
        node = self.nodes[uid].node
        plugs = [f"rotate{letter}" for letter in self.AXES]
        ends = [self.values.mixed(node, plug) or (node, plug) for plug in plugs]
        keyed = any(self.values.keyed(*end) is not None and not self.values.holds(node, plug) for plug, end in zip(plugs, ends))
        return not keyed and any(self._drives(node, plug) for plug in plugs) and not any(self.anim_layers.of(*end) for end in ends)

    @property
    def anim_layers(self) -> MaLayers:
        """The scene's animation layers."""
        return self.values.layers

    def _layered(self, node: MaNode, plug: str, by: float = 1.0, at: Optional[Tuple[MaNode, str]] = None) -> List[Any]:
        """What each animation layer gives *plug* of *node*, whose own comes in *at* another
        where a constraint takes a part of it (``MaLayers.of``)."""
        at = at or (node, plug)
        parts, source = self.anim_layers.of(*at, by), self.values.source(*at)
        if not parts and source is not None and source[0].type.startswith(MaLayers.BLEND):
            self.merged.setdefault(MaText.given(node), []).append(plug)
        self.layers_played.update(layer.name for layer, _given in parts if layer is not None)
        return parts

    def _drives(self, node: MaNode, plug: str) -> bool:
        """Whether anything sets *plug*: no Time Editor whose clips there are muted, or play it as
        only Maya knows."""
        source = self.values.source(node, plug)
        if source is not None and source[0].type == MaTimeEditor.PLAYS:
            return self.values.editor.known((node.id, plug))
        return source is not None or self._solves(node, plug[:-1])

    def _beneath(self, held: MaPlaced, prop: str, plug: str, keyed: bool) -> bool:
        """Whether *held*'s own *plug*, which keys of its own play (*keyed*) or nothing does, lies under what an
        IK plays of it: a key on what the solve sets, a number on what it takes a part of
        (``MaIk.in_part``), either on the handle Maya stands (``MaIk.snaps``), or under
        what its offset parent matrix makes of it (``MaEval.stacked``) or the surface it is
        laid on (``MaEval.laid_by``)."""
        node = held.node
        if held.composed or not keyed and not held.stacked and self.values.source(node, plug) is not None:
            return False
        if held.stacked or prop != "scale" and node.id in self._snapped or prop == "translate" and self.values.laid_by(node) is not None:
            return True
        return self._solves(node, prop) and (keyed or self._chains[node.id].in_part)

    def _solves(self, node: MaNode, prop: str) -> bool:
        """Whether an IK sets *prop* of *node*, one of the joints it leads."""
        solve = self._chains.get(node.id)
        return solve is not None and prop in solve.gives(node)

    def _curve_of(self, node: MaNode, by: Optional[float] = None) -> KeyCurve:
        """A key curve on frames, its values as Maya holds them times *by*; with none, an
        angle in degrees."""
        if by is None:
            by = math.degrees(1.0) if node.type[10] == "A" else 1.0
        return self.values.key_curve(node, self.fps, by)

    def _counts_on(self, told: KeyCurve, curve: MaNode, by: float, node: MaNode, plug: str) -> Any:
        """*told*, the keys *curve* plays *plug* of *node* by, as a channel; of one that holds whole numbers alone,
        with what it comes to: Maya rounds a slope there, and its own arithmetic tells which way a half goes."""
        kind = (self.scene.row(node, MaText.leaf(plug)) or ("", ""))[1]
        if kind not in self.values.COUNTED or not any(key.interpolation in ("linear", "bezier") for key in told.keys[:-1]):
            return told
        return NodeChannel(told, lambda at: KeyCurve.rounded(np.asarray(self.values.played(curve, at)) * by))

    def _channel(self, node: MaNode, by: Optional[float] = None) -> NodeChannel:
        """:meth:`_curve_of`, as what it plays exactly: one angle of a turn Maya plays as a
        quaternion is no curve of its own."""
        curve = self._curve_of(node, by)
        if not isinstance(self.values.curve(node), MaTurnCurve):
            return NodeChannel(curve)
        by = math.degrees(1.0) if by is None else by
        return NodeChannel(curve, lambda at: np.asarray(self.values.played(node, at)) * by)

    def replays(self, rules: Mapping[Any, Tuple[Iterable[MaNode], Callable[[], Any]]]) -> Dict[Any, MaReplay]:
        """What each of *rules* states as the scene plays.

        Parameters:
            rules: ``{what: (the nodes it is read off, what states it now)}``. What feeds
                those nodes says when, and by which keys.

        Returns:
            ``{what: its statements}`` of each that something moves."""
        out: Dict[Any, MaReplay] = {}
        due: Dict[int, List[Tuple[List[Any], Any, str, Callable[[], Any]]]] = {}
        for what, (nodes, say) in rules.items():
            nodes = list(nodes)
            frames = sorted({frame for node in nodes for frame in self._frames(node)})
            if len(frames) < 2:
                continue
            curves = [self._curve_of(curve, 1.0 / self.values.shown(curve)) for curve in self._keyed_by(nodes)]
            out[what] = MaReplay(frames, [], curves)
            for frame in frames:
                due.setdefault(frame, []).append((out[what].said, ("played", what), nodes[0].name, say))
        for frame in sorted(due):
            self.values.go(float(frame))
            for said, owner, name, say in due[frame]:
                said.append(self.faults.step(owner, f"What plays of {name} could not be read: it stands still", say))
        if due:
            self.values.go(self.values.stands_at)
        return {what: replay for what, replay in out.items() if ("played", what) not in self.faults.left}

    def _keyed_by(self, nodes: Iterable[MaNode]) -> List[MaNode]:
        """Each curve keyed in time that feeds one of *nodes*, through whatever math."""
        going, seen, out = list(nodes), set(), []
        while going:
            at = going.pop(0)
            if at.id in seen:
                continue
            seen.add(at.id)
            if self.values.in_time(at):
                out.append(at)
                continue
            for own, (uid, _there) in at.sources.items():
                row = self.scene.row(at, MaText.leaf(own))
                if row is None or row[1] != "message":
                    going.append(self.scene.nodes[uid])
        return out

    def _frames(self, node: MaNode, whole: bool = False, aside: bool = False) -> List[int]:
        """The frames of :attr:`span` at which something that sets *node*'s channels moves,
        each run with the frame on either side of it; empty where nothing does.

        *whole*: its place is read against its parent's, not off its channels; *aside*, with
        that one's own scale set aside."""
        if not self.span:
            return []
        start, stop = (int(end) for end in self.span)
        found: Set[int] = set()
        going: List[Tuple[MaNode, bool]] = [(node, False)]  # (node, whether where it stands counts)
        parents = [self.scene.nodes[p] for p in node.parents]
        if whole and (not self.values.get(node, "inheritsTransform") or aside or self.values.keeps_scale(node)):
            going += [(p, True) for p in parents]
        seen: Set[Tuple[int, bool]] = set()
        while going:
            at, stands = going.pop()
            if (at.id, stands) in seen:
                continue
            seen.add((at.id, stands))
            if self.values.in_time(at):
                found.update(self._when(at, start, stop))
                continue
            if at.type == MaTimeEditor.PLAYS:
                found.update(self.values.editor.moves())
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
            solve = self._chains.get(at.id) or self._snapped.get(at.id)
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
            frames, endless = self.values.moves(node)
            found = self._spans[node.id] = frames | {frame + 1 for frame in frames}
            if endless:
                found.update(range(start, stop + 1))
        return found


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

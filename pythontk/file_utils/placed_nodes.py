# !/usr/bin/python
# coding=utf-8
"""A scene file's nodes: where each stands, how it moves, where it stood when bound.

Every format places a node by the same terms (a move, a turn about its own axes between two
fixed ones, a size, pivots) and keys them by curves. :class:`PlacedNodes` is that, with what
each format states filled in by its reader: :class:`pythontk.FbxNodes` and
:class:`pythontk.MaNodes`. So a host stands and plays what it made of a file by one set of
rules, whichever the file was.
"""

from __future__ import annotations

from typing import Any, Callable, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pythontk.math_utils.key_curve import KeyCurve


class AnimationLayer:
    """One layer of a scene's animation, over what is below it.

    Parameters:
        name: What a person calls it.
        how: What it does with what is below: ``combine`` (moves and turns add to it, sizes
            multiply it), ``add`` (all add to it) or ``replace`` (it takes its place).
        weight: How much of it plays, a number or its keys.
        mute: It plays nothing now.
        lock: It is kept from being edited.
        own: What the app that holds it says of it that another has no word for, by name.
    """

    COMBINE, ADD, REPLACE = "combine", "add", "replace"

    def __init__(self, name: str, how: str = COMBINE, weight: Union[KeyCurve, float] = 1.0, mute: bool = False, lock: bool = False, own: Optional[Mapping[str, Any]] = None):
        self.name, self.how, self.weight, self.mute, self.lock, self.own = name, how, weight, mute, lock, dict(own or {})

    @classmethod
    def together(cls, parts: Sequence[Tuple[Optional["AnimationLayer"], Union[KeyCurve, float]]], frames: Any, multiplies: bool = False) -> Any:
        """What *parts* play together at each of *frames*: ``[(None, what is under them all),
        (a layer, what that gives), ...]`` from the lowest up. *multiplies*: a layer that
        combines multiplies what is below it, as it does a size.

        Example:
            >>> AnimationLayer.together([(None, 2.0), (AnimationLayer("Up", weight=0.5), 4.0)], [1.0])
            array([4.])"""

        value = cls._at(parts[0][1], frames)
        for layer, given in parts[1:]:
            if not layer.mute:
                value = layer._over(value, cls._at(given, frames), cls._at(layer.weight, frames), multiplies)
        return value

    @classmethod
    def turned(cls, parts: Sequence[Sequence[Tuple[Optional["AnimationLayer"], Union[KeyCurve, float]]]], frames: Any) -> Any:
        """What the four numbers of a quaternion (w, x, y, z) play together at each of *frames*,
        a row each: *parts*, what :meth:`together` takes of each number, all through the same
        layers. One that combines turns what is below it, by its share of its own turn, which it
        tells as what is off no turn; any other plays each number by itself.

        Example:
            >>> half = AnimationLayer("Half", weight=0.5)  # of a half turn about Z
            >>> AnimationLayer.turned([[(None, 1.0), (half, -1.0)], *([(None, 0.0), (half, v)] for v in (0.0, 0.0, 1.0))], [1.0]).round(4).tolist()
            [[0.7071], [0.0], [0.0], [0.7071]]"""
        value = np.array([cls._at(held[0][1], frames) for held in parts])
        for step in zip(*(held[1:] for held in parts)):
            layer, own = step[0][0], np.array([cls._at(given, frames) for _layer, given in step])
            if layer.mute:
                continue
            share = cls._at(layer.weight, frames)
            if layer.how != cls.COMBINE:
                value = layer._over(value, own, share)
                continue
            one, two = cls._whole(value), cls._whole(own + cls._STILL)
            half, side = np.arccos(np.clip(two[0], -1.0, 1.0)) * share, np.linalg.norm(two[1:], axis=0)
            (a, *u), (b, *v) = one, (np.cos(half), *(two[1:] / np.where(side > 0.0, side, 1.0) * np.sin(half)))
            value = np.array([a * b - np.sum([p * q for p, q in zip(u, v)], axis=0), *(a * np.array(v) + b * np.array(u) + np.cross(u, v, axis=0))])
        return value

    #: The quaternion that turns nothing, a column of numbers.
    _STILL = np.array([[1.0], [0.0], [0.0], [0.0]])

    @classmethod
    def _whole(cls, turns: Any) -> Any:
        """The quaternions *turns*, a column each, put to length one."""
        size = np.linalg.norm(turns, axis=0)
        return np.where(size > 0.0, turns / np.where(size > 0.0, size, 1.0), cls._STILL)

    @staticmethod
    def _at(held: Union[KeyCurve, float], frames: Any) -> Any:
        return np.asarray(held.values_at(frames)) if isinstance(held, KeyCurve) else np.full(len(frames), float(held))

    def _over(self, below: Any, own: Any, share: Any, multiplies: bool = False) -> Any:
        """What this layer makes of the number *below* it with its *own*, by its *share*."""
        if self.how == self.REPLACE:
            return below + share * (own - below)
        return below * own**share if multiplies and self.how == self.COMBINE else below + share * own


class NodeChannel:
    """One number of a node over time: a :class:`pythontk.KeyCurve` on the reader's frames."""

    #: What it is made of where animation layers play it: ``[(None, what is under them all), (a
    #: layer, what that gives), ...]`` from the lowest up, each a curve or a number that holds.
    #: The curve is then what they play together, a key a frame.
    layers: Sequence[Tuple[Optional[AnimationLayer], Union[KeyCurve, float]]] = ()

    def __init__(self, curve: KeyCurve, plays: Optional[Callable[[Any], Any]] = None):
        """*plays*: its value at each of an array of frames, where *curve* is only as near as
        keys come to it (one angle of a turn a file plays as a quaternion)."""
        self.curve, self.plays = curve, plays
        self.times = np.array([key.time for key in curve.keys], dtype=np.float64)
        self.values = np.array([key.value for key in curve.keys], dtype=np.float64)
        self.repeats = (curve.pre_infinity, curve.post_infinity) != ("constant", "constant")
        self._straight = np.array([key.interpolation == "linear" for key in curve.keys], dtype=bool)

    def holds(self) -> bool:
        """Whether every key has one value, as near as 32 bits keep it."""
        values = self.values
        return len(values) < 2 or float(np.ptp(values)) <= 1e-6 * max(1.0, float(np.abs(values).max()))

    def bends(self, i: int) -> bool:
        """Whether the span after key *i* eases."""
        return self.curve.keys[i].interpolation == "bezier"

    def baked(self, fps: float) -> bool:
        """Whether straight lines between its keys are the curve itself. Keys on every frame
        are not by that alone: a person's keep their slopes and their steps."""
        return not self.repeats and self.plays is None and bool(self._straight[: max(1, len(self.times) - 1)].all())

    def key_curve(self, fps: float, offset: float = 0.0) -> KeyCurve:
        """The curve with its tangents and steps, *offset* frames on."""
        return self.curve.with_keys_moved(range(len(self.times)), offset) if offset else self.curve

    def sample(self, at: Any) -> Any:
        """Its value at each of the frames *at*."""
        at = np.asarray(at, dtype=np.float64)
        if not len(self.times):
            return np.zeros(len(at))
        if self.plays is not None:
            return self.plays(at)
        if self._straight.all() and not self.repeats:
            return np.interp(at, self.times, self.values)
        return np.array([self.curve.evaluate(float(t)) for t in at])


class PlacedNodes:
    """The nodes of one file, each one's place and motion.

    Matrices are 4 x 4 arrays that move a column of coordinates, in the file's own axes and
    unit (:attr:`upright` takes them to meters, Z up).

    A node holds ``uid``, ``name``, ``kind`` (``Null``, ``Mesh``, ``Camera``, ``Light``,
    ``Curve`` or a joint's), ``parent``, ``children``, ``is_joint``, ``keeps_size`` (it sets its parent's
    scale aside), ``geometry_id`` and ``material_ids``.
    """

    #: The settings that move a node, by the format's names: its move, its turn (degrees), its size.
    MOVES: Tuple[str, str, str] = ("translate", "rotate", "scale")
    #: The setting that says whether a node shows, by the format's name.
    SHOWN: str = "visibility"
    #: Whether the format's writers key every frame of a switch, so that one of its keys that
    #: turns nothing says nothing.
    BAKES: bool = False
    #: Whether a reader ends an object as its node ends, past its own channels, where that is
    #: what keeps those the ones that play: off where a file only passes through a scene (an
    #: interchange format's, which states its nodes by where they stand).
    ENDS: bool = False
    #: The settings a node's :meth:`pivots` are, by the format's names: what a take may move too
    #: (:meth:`curves`). None in a format whose pivots stand still.
    PIVOTS: Tuple[str, ...] = ()
    #: The frames the file plays, first and last, where it says.
    span: Optional[Tuple[float, float]] = None

    def __init__(self) -> None:
        self.nodes: Dict[int, Any] = {}
        #: Where a node stood when a skin was bound to it, in the file's space.
        self.binds: Dict[int, Any] = {}
        #: The joints a skin is bound to.
        self.linked: set = set()
        #: Where each skinned mesh's node stood then.
        self.skins: Dict[int, Any] = {}
        #: The skinned meshes their own transforms move on top of their skin, each with what its
        #: skin counts from: ``(the node that place is in, or None for the world, the place)``.
        #: A point stands where the skin takes it, out of that place, into its node's own.
        self.twice: Dict[int, Tuple[Optional[int], Any]] = {}
        #: The skinned meshes a skin takes as they stand over a node at each frame, wherever that
        #: or they go, each with the node (``None``: the world), as an Armature modifier
        #: takes a mesh its armature does not carry. Such a mesh stands as any node does.
        self.over: Dict[int, Optional[int]] = {}
        self.upright: Any = np.eye(4)
        #: Whether the file's axes are those of the scene it was written from: a root's
        #: settings are then as they were set there. ``False`` where its writer turned the
        #: scene into the file's axes, so each root holds that turn among its own.
        self.own_axes: bool = True
        #: The frames a second its times are told in, what it counts time in, a second, and
        #: the file's own frames a second.
        self.fps = self.ticks = self.own_fps = 24.0
        self._rest: Dict[int, Any] = {}
        self._bound: Dict[int, Any] = {}
        self._sized: Dict[int, Any] = {}  # {a node: the size of its own when bound} (:meth:`_bound_size`)
        self._below: Dict[int, Optional[Tuple[Any, Any]]] = {}  # :meth:`_bound_below`, by joint

    # ------------------------------------------------------------ what a format fills in
    def setting(self, uid: int, name: str) -> Any:
        """Node *uid*'s setting *name* as a vector."""
        raise NotImplementedError

    def order(self, uid: int) -> str:
        """The axes node *uid* turns about, in order."""
        return "XYZ"

    def turn_mode(self, uid: int) -> Optional[str]:
        """How the app the file came from keys node *uid*'s turn, by that app's word
        (``"QUATERNION"``, ``"AXIS_ANGLE"``, or an order), where the file says it or plays the
        turn as a quaternion; ``None`` where it is told by its angles, in :meth:`order`."""
        return None

    def length(self, uid: int) -> Optional[float]:
        """How long node *uid*'s bone is drawn, where the file says it (a bone the app that
        wrote it holds and the format has no word for); ``None`` where it is drawn by its
        children, or as long as its parent."""
        return None

    def bone_axes(self, uid: int) -> Optional[Any]:
        """The turn (4x4, its columns the bone's axes) node *uid*'s bone stands at its joint's
        place times, where the file says it; ``None`` where the bone points at its children."""
        return None

    def tail_radius(self, uid: int) -> Optional[float]:
        """How wide node *uid*'s bone is drawn at its tail, where the file says it; ``None``
        where it is half its head's (:meth:`girth`), as a bone is made."""
        return None

    def still(self, uid: int) -> Tuple[Optional[bool], Optional[bool]]:
        """Of node *uid*, whether each switch of another app that its visibility does not play hides it;
        ``None`` of one that it does, or that the file says nothing of."""
        return None, None

    def led(self, uid: int) -> bool:
        """Whether a rig sets the turn of node *uid*, and no key of its own: not in a file that tells no rig."""
        return False

    def joins(self, uid: int) -> bool:
        """Whether node *uid*'s bone may be joined to the one it hangs from where it stands at
        that one's tail: not where it is a control's, or the file says it only stands there, free to move."""
        return True

    def rest(self, uid: int) -> Dict[str, Any]:
        """``{setting: vector}``: what node *uid* holds of its own beneath what a constraint
        gives it, of each setting (:attr:`MOVES`) one does; where it stands with the
        constraint's weights off. Empty where none holds it, or the format keeps no such
        value apart from where the node stands."""
        return {}

    def rests_apart(self, uid: int) -> Dict[str, Tuple[float, ...]]:
        """Those of :meth:`rest` that are not where node *uid*'s constraint holds it, by the
        format's own names and in its units. Empty for a format that keeps none."""
        return {}

    def within(self, uid: int, above: Any) -> Any:
        """*above*, where what node *uid* hangs under stands, as the frame its own channels
        count from: that place, but for a format whose nodes hold one of their own between."""
        return above

    def frame(self, uid: int) -> Optional[Any]:
        """The still frame of its own node *uid* counts its channels from (4 x 4), one its place
        is told whole with too (:meth:`within` then says nothing of it); ``None`` for none."""
        return None

    def own_size(self, uid: int) -> Any:
        """The size of node *uid*'s own as it stands, of the one it is told at (:meth:`setting`): the same, but
        where a still frame it is told whole with sizes it too. What hangs under it may set that aside alone."""
        return self.setting(uid, self.MOVES[2])

    def sizes(self, uid: int) -> bool:
        """Whether something other than keys sets the size of node *uid*'s own (:meth:`own_size`), whatever it is
        now; of one told whole, whose curves are of its still frame too, whether keys do as well."""
        return False

    def keeps_whole(self, uid: int) -> bool:
        """Whether node *uid*, which sets its parent's size aside (``keeps_size``), sets aside
        all the size that one stands at in its own parent, not that one's own size alone."""
        return False

    def axes(self, uid: int) -> Tuple[Optional[Any], Optional[Any]]:
        """The fixed turns after and before node *uid*'s own, as matrices; ``None`` for none."""
        return None, None

    def pivots(self, uid: int) -> Tuple[Any, Any, Any, Any]:
        """What node *uid* turns about and how far that is moved, then the same of its size."""
        return (np.zeros(3),) * 4

    def frames_own(self, uid: int) -> bool:
        """Whether what node *uid* draws stands from the node's own frame, whatever point that turns
        about: no reader may measure it from another."""
        return False

    def constrained(self, uid: int) -> bool:
        """Whether a constraint of the format's places or turns node *uid*: it stands, or sees from,
        the point the node turns about."""
        return False

    def leaned(self, uid: int, center: Any) -> Any:
        """Where :meth:`local` has to be asked for *center*, a point of what node *uid* holds, to say
        where that is drawn: there itself, for a node with no shear of its own."""
        return center

    @staticmethod
    def hinged(pivots: Sequence[Any], size: Any, center: Any) -> Tuple[Any, Any]:
        """``(where a node turns about, how far that is from what it holds at *center*)`` of its
        *pivots* (:meth:`pivots`), sized by *size*: the point over its translate, along the axes
        it hangs in, and how far it stands from *center*, a point of what the node holds, along
        its own turned axes: a node then stands that point at its move and the first, and
        *center* off it by the second, turned with it. Each may be a row a frame.

        Example:
            >>> about, off = PlacedNodes.hinged(((4, 0, 0), (0, 0, 0), (1, 0, 0), (0, 0, 0)), (2, 1, 1), (1, 0, 0))
            >>> about.tolist(), off.tolist()
            ([4.0, 0.0, 0.0], [3.0, 0.0, 0.0])
        """
        pivot, shift, hinge, slide, size, center = (np.asarray(v, dtype=np.float64) for v in (*pivots, size, center))
        return pivot + shift, pivot - hinge - slide - size * (center - hinge)

    @classmethod
    def unhinged(cls, about: Any, off: Any, size: Any, center: Any, one: bool = True) -> Tuple[Any, Any, Any, Any]:
        """The *pivots* that :meth:`hinged` tells so. Two sets do: a node that turns and sizes about
        one point, and one sized about *center* itself; of the two, the one whose point was moved
        by the least, the first where they are alike or a node may be so at all (*one*).

        Example:
            >>> [row.tolist() for row in PlacedNodes.unhinged((4, 0, 0), (3, 0, 0), (2, 1, 1), (1, 0, 0))]
            [[4.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        """
        about, off, size, center = (np.asarray(v, dtype=np.float64) for v in (about, off, size, center))
        apart = off + center
        ways = [(apart, about - apart, center, np.zeros(3))]
        if one:
            both = off / np.where(size == 0, 1.0, size) + center
            ways.insert(0, (both, about - both, both, np.zeros(3)))
        reach = cls.HINGED_NEAR * max(1.0, float(np.abs(about).max()), float(np.abs(off).max()))
        return min(ways, key=lambda way: round(float(np.abs(way[1]).max()) / reach))

    #: How near a node's pivots are to those that stand it as it stands, of their reach: what single
    #: precision leaves of them.
    HINGED_NEAR = 1e-5

    def origin(self, uid: int) -> Optional[Tuple[Any, Any]]:
        """``(origin, offset)`` of node *uid* where what it holds may be measured from the
        one point it turns and sizes about: that point among what it holds, and how far it
        stands from the node's translate. ``None`` where the node has no such point, or the
        format's nodes land as they are."""
        return None

    def shown(self, uid: int) -> bool:
        """Whether node *uid* is switched on."""
        return True

    def bare(self, uid: int) -> bool:
        """Whether node *uid* is a joint no view draws, for a reason of its own that hides
        nothing it holds."""
        return False

    def hides(self, uid: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """``({switch: value}, {switch: value})``: what hides node *uid* beside
        :meth:`shown`, on the node and on what it draws, by names a receiver keeps as they
        are; :attr:`SHOWN` itself where it is off under one that is off. None where the
        format has none."""
        return {}, {}

    def locks(self, uid: int) -> Dict[str, Tuple[bool, bool, bool]]:
        """``{"translate" | "rotate" | "scale": (x, y, z)}``: the axes of node *uid*'s own
        channels a person locked, each family one of them is locked of; none by default."""
        return {}

    def limits(self, uid: int) -> Dict[str, Dict[int, Tuple[Optional[float], Optional[float]]]]:
        """``{"translate" | "rotate" | "scale": {axis: (least, most)}}``: what each of node
        *uid*'s own channels is held between, whatever sets it (a turn in degrees), ``None``
        a side with no limit; none by default."""
        return {}

    def limits_play(self, uid: int) -> Dict[str, Any]:
        """What of node *uid*'s :meth:`limits` something sets, keys or a rig, each end and each switch
        by the graph's word for it (``RigGraph.limit_on``), which :meth:`curves` keys it by, and
        what that is, equal for two that one thing sets; none by default."""
        return {}

    def limits_led(self, uid: int, take: str) -> Dict[str, Tuple[Sequence[float], Sequence[float]]]:
        """``{word: (frames, what it is at each)}`` of each of node *uid*'s :meth:`limits_play` that a rig
        built over these nodes sets in *take*, which no curve of :meth:`curves` tells; none by default."""
        return {}

    def limit_notes(self, uid: int, family: str, axes: Collection[int] = (0, 1, 2)) -> Dict[str, Any]:
        """``{name: value}``: the limits of node *uid*'s *family* channels *axes*, in the words of the app the file
        came from, for a target nothing holds within them; none by default."""
        return {}

    def limits_called(self, uid: int) -> List[Dict[str, Any]]:
        """What the app the file came from holds of node *uid*'s :meth:`limits` beside their
        numbers, in its own words and their order there; none by default."""
        return []

    def chained(self, uid: int) -> bool:
        """Whether an IK turns node *uid*, a joint of its chain; none by default."""
        return False

    def drawn(self, uid: int) -> Any:
        """What moves the thing node *uid* draws and nothing under it, where a camera and a
        light look down their own -Z."""
        return np.eye(4)

    def girth(self, uid: int) -> Optional[float]:
        """How wide a joint is drawn; ``None`` where nothing says."""
        return None

    def hangs_under(self, uid: int) -> Optional[int]:
        """The node *uid* hangs under in the file: its parent, or, for one that takes nothing of
        what it hangs under and so stands at the root, the one it names (hook)."""
        return self.nodes[uid].parent

    def rides(self, uid: int) -> bool:
        """Whether node *uid* takes nothing of what it hangs under while a skin alone places
        what it holds, so its channels place it in the world, as a root's do."""
        return False

    def takes(self) -> List[str]:
        """The file's takes, in its order."""
        return []

    def curves(self, take: str) -> Dict[int, Dict[str, Dict[int, Any]]]:
        """What *take* keys: ``{node: {setting: {component: curve}}}``."""
        return {}

    def spells(self, uid: int) -> bool:
        """Whether a rig sets or reads one angle of node *uid*'s own turn by itself; none by
        default."""
        return False

    def notes(self, uid: int, drawn: bool = False) -> Dict[str, Any]:
        """``{name: value}`` of what a person or a tool added to node *uid*, or with *drawn* to
        what it draws; none by default."""
        return {}

    def slides(self, uid: int) -> bool:
        """Whether something plays node *uid*'s own translate, a channel at a time: what moves
        it lies along the axes its translate is told in. A curve that holds one value moves nothing."""
        return any(not curve.holds() for take in self.takes() for curve in self.curves(take).get(uid, {}).get(self.MOVES[0], {}).values())

    def played_by_rig(self, uid: int) -> Collection[str]:
        """The settings and numbers of node *uid* that a rig to be built plays and no curve of
        :meth:`curves` tells: it stands there. None by default."""
        return ()

    def sizes_seen(self, uid: int) -> Any:
        """The sizes ``(n, 3)`` a rig gives node *uid* here and there as it plays, where it plays
        one (:meth:`played_by_rig`); none by default."""
        return np.empty((0, 3))

    def lens(self, uid: int, curves: Mapping[int, Mapping[str, Any]]) -> Dict[str, Tuple[Any, float]]:
        """What *curves* key of camera *uid*: ``focal`` (millimeters) and ``focus`` (the
        file's units), each as its curve and what that is times."""
        return {}

    # ------------------------------------------------------------------ places
    @staticmethod
    def moved(by: Any) -> Any:
        """Moves along the three axes, as matrices."""
        by = np.atleast_2d(np.asarray(by, dtype=np.float64))
        place = np.broadcast_to(np.eye(4), (len(by), 4, 4)).copy()
        place[:, :3, 3] = by
        return place

    @staticmethod
    def sized(by: Any) -> Any:
        """Sizes along the three axes, as matrices."""
        by = np.atleast_2d(np.asarray(by, dtype=np.float64))
        place = np.broadcast_to(np.eye(4), (len(by), 4, 4)).copy()
        for axis in range(3):
            place[:, axis, axis] = by[:, axis]
        return place

    @staticmethod
    def turned(degrees: Any, order: str = "XYZ") -> Any:
        """Turns about the axes of *order*, the first of them first, as matrices."""
        angles = np.radians(np.atleast_2d(np.asarray(degrees, dtype=np.float64)))
        place = np.broadcast_to(np.eye(4), (len(angles), 4, 4))
        for letter in order:
            axis = "XYZ".index(letter)
            a, b = (axis + 1) % 3, (axis + 2) % 3
            turn = np.broadcast_to(np.eye(4), (len(angles), 4, 4)).copy()
            cos, sin = np.cos(angles[:, axis]), np.sin(angles[:, axis])
            turn[:, a, a], turn[:, a, b], turn[:, b, a], turn[:, b, b] = cos, -sin, sin, cos
            place = turn @ place
        return place

    def swings(self, uid: int) -> bool:
        """Whether turning or sizing node *uid* moves the point it stands at."""
        pivot, _shift, hinge, slide = self.pivots(uid)
        return any(float(np.abs(off).max()) > 1e-6 for off in (pivot, hinge, slide))

    def local(self, uid: int, moves: Optional[Mapping[str, Any]] = None) -> Any:
        """Node *uid* over its parent: ``(4, 4)`` at rest, or ``(n, 4, 4)`` with
        *moves*, ``{setting: (n, 3), ...}`` (:meth:`sampled`)."""
        if moves is None and uid in self._rest:
            return self._rest[uid]
        move, turn, size = ((moves or {}).get(name, self.setting(uid, name)) for name in self.MOVES)
        pivots = self.pivots(uid)
        if moves is not None:
            pivots = [np.atleast_2d(moves.get(name, rest)) for name, rest in zip(self.PIVOTS or (None,) * 4, pivots)]
        pivot, shift, hinge, slide = pivots
        after, before = self.axes(uid)
        place = self.moved(np.atleast_2d(move) + shift + pivot)
        if after is not None:
            place = place @ after
        place = place @ self.turned(turn, self.order(uid))
        if before is not None:
            place = place @ before
        place = place @ self.moved(slide + hinge - pivot) @ self.sized(size) @ self.moved(-hinge)
        if moves is not None:
            return place
        self._rest[uid] = place[0]
        return place[0]

    def _hung(self, uid: int, above: Any, size: Any, local: Any = None) -> Any:
        """Node *uid* where it rests under a parent that stands at *above* with a
        *size* of its own, which a node that keeps its size sets aside: its place is
        still measured in it. *local* is its place over that parent, as it rests
        when None."""
        local, above = self.local(uid) if local is None else local, self.within(uid, above)
        place = above @ local
        if self.nodes[uid].keeps_size:
            place[:3, :3] = above[:3, :3] / np.where(size == 0, 1.0, size) @ local[:3, :3]
        return place

    def frame_then(self, uid: int) -> Any:
        """The frame node *uid*'s own channels counted from when its skeleton was bound:
        where what it hangs from stood then, or the file's own space (:meth:`within`)."""
        above = self.nodes[uid].parent
        return self.within(uid, np.eye(4) if above is None else self.bound(above))

    def _hung_then(self, uid: int, local: Any) -> Any:
        """Where node *uid* stood then at *local* over what it hangs from (:meth:`_hung`)."""
        above = self.nodes[uid].parent
        stood = (np.eye(4), np.ones(3)) if above is None else (self.bound(above), self._bound_size(above))
        return self._hung(uid, *stood, local)

    def world(self, uid: int) -> Any:
        """Where node *uid* rests in the file's space."""
        chain = [uid]
        while self.nodes[chain[-1]].parent is not None:
            chain.append(self.nodes[chain[-1]].parent)
        place = self._hung(chain[-1], np.eye(4), np.ones(3))
        for above, at in zip(chain[:0:-1], chain[-2::-1]):  # from the top, as a chain is as deep as it is
            place = self._hung(at, place, self.setting(above, self.MOVES[2]))
        return place

    def bound(self, uid: int) -> Any:
        """Where node *uid* stood when its skeleton was bound: as the file states it, else
        as it rests over what it hangs from (:meth:`_stood_then`)."""
        waiting: List[int] = []  # it, and what it hangs from up to one whose place is known
        at: Optional[int] = uid
        while at is not None and at not in self._bound:
            waiting.append(at)
            at = None if at in self.binds else self.nodes[at].parent
        for at in reversed(waiting):
            self._bound[at] = self.binds[at] if at in self.binds else self._stood_then(at)
        return self._bound[uid]

    def posed(self, uid: int) -> bool:
        """Whether its joints alone say where skinned mesh *uid* is: neither its own transforms
        move it too (:attr:`twice`), nor does its skin take it as it stands (:attr:`over`)."""
        return uid in self.skins and uid not in self.twice and uid not in self.over

    #: A joint's bind off by more than this, of how far out it stands, is another place.
    STOOD = 1e-5

    def _stood_then(self, uid: int) -> Any:
        """Where node *uid* stood then, the file stating no bind for it: as it rests now
        over what it hangs from. A joint is held to the first joint bound under it, which
        was bound where its own translate puts it under this one (a joint's translate and
        orient are its rig's, its turn its pose): at no size of its own, as no bind states
        one; else at the size it has now; else it has moved since (a root that carries no
        weight is moved and sized to place its character), and stood where that bind says.
        Any other node is held to that joint for its size alone (:meth:`_sized_then`)."""
        unsized = self._hung_then(uid, self._rested(uid))
        if not self.nodes[uid].is_joint:
            return self._sized_then(uid, unsized)
        below = self._bound_below(uid)
        if below is None:
            own = self.setting(uid, self.MOVES[2])
            if not (own < 0.0).any() or not any(self.nodes[child].keeps_size for child in self.nodes[uid].children):
                return unsized
            # What sets that size aside stands mirrored by none of it, so it was mirrored then.
            self._sized[uid] = np.where(own < 0.0, -1.0, 1.0)
            return self._hung_then(uid, self._rested(uid, self._sized[uid]))
        stood, rest = below
        reach = self.STOOD * max(1.0, float(np.abs(stood[:3, 3]).max()))
        own = self.setting(uid, self.MOVES[2])
        for size, place in ((np.ones(3), unsized), (own, None)):
            place = self._hung_then(uid, self._rested(uid, size)) if place is None else place
            if float(np.abs((place @ rest)[:3, 3] - stood[:3, 3]).max()) <= reach:
                self._sized[uid] = size
                return place
        then = stood @ np.linalg.inv(rest)
        sizes = np.linalg.norm(then[:3, :3], axis=0)
        then[:3, :3] *= np.linalg.norm(unsized[:3, :3], axis=0) / np.where(sizes == 0, 1.0, sizes)
        return then

    @staticmethod
    def spans(place: Any) -> bool:
        """Whether the three axes of *place* (3 x 3 or 4 x 4) hold a volume between them, however small each is, so
        what stands in it is told by its inverse: a node sized to nothing may be held as the least size its
        app makes a matrix of.

        Example:
            >>> PlacedNodes.spans(np.diag((1.0, 1e-12, 1e-12))), PlacedNodes.spans(np.diag((1.0, 1.0, 0.0)))
            (True, False)
        """
        axes = np.asarray(place, "f8")[:3, :3]
        size = np.linalg.norm(axes, axis=0)
        return bool(size.all()) and abs(float(np.linalg.det(axes / size))) > 1e-13  # a turn in a frame flat along one axis leaves as little

    def _sized_then(self, uid: int, place: Any) -> Any:
        """*place*, where node *uid*, no joint, rests over what it hung from, at the size it had
        when the first joint under it was bound: a group is sized to place its character, and
        what that joint was bound at, less the sizes between the two, was the group's. One
        under a joint the file states no bind for tells nothing: that had a size then too."""
        below = list(self.nodes[uid].children)
        while below and below[0] not in self.binds:
            below[:1] = () if self.nodes[below[0]].is_joint else self.nodes[below[0]].children
        size = np.linalg.norm(place[:3, :3], axis=0)
        if not below or not size.all() or not self.spans(self.world(uid)):
            return place
        frame = place[:3, :3] / size
        between = np.linalg.norm(np.linalg.inv(self.world(uid)[:3, :3]) @ self.world(below[0])[:3, :3], axis=0)
        then = np.linalg.norm(np.linalg.inv(frame) @ self.binds[below[0]][:3, :3] / np.where(between == 0, 1.0, between), axis=1)
        if not then.all() or (np.abs(then - size) <= 1e-4 * np.maximum(1.0, size)).all():
            return place
        self._sized[uid] = self.setting(uid, self.MOVES[2]) * then / size
        place = place.copy()
        place[:3, :3] = frame * then
        return place

    def _bound_below(self, uid: int) -> Optional[Tuple[Any, Any]]:
        """``(where it stood then, how it rests over joint *uid*)`` of the first joint
        under *uid* the file states a bind for, through joints it states none for: read
        once a joint, so a chain is read once whichever of its joints asks."""
        waiting, order = [uid], []
        while waiting:
            at = waiting.pop()
            if at not in self._below:
                order.append(at)
                waiting += [child for child in self.nodes[at].children if self.nodes[child].is_joint and child not in self.binds]
        for at in reversed(order):  # each after what is under it
            self._below[at] = None
            for child in self.nodes[at].children:
                stated = self.nodes[child].is_joint and ((self.binds[child], None) if child in self.binds else self._below[child])
                if stated:
                    rest = self.within(child, np.eye(4)) @ self._rested(child)
                    self._below[at] = stated[0], rest if stated[1] is None else rest @ stated[1]
                    break
        return self._below[uid]

    def unmoved(self, uid: int) -> Any:
        """Where node *uid* stood when its skeleton was bound, less its own move: the frame
        its translate counts from, turned and sized as it was bound, about the point it
        turns about. A bone that rests there has the node's translate as its location,
        where one that rests as the node was bound has only how far it moved since."""
        above = self.nodes[uid].parent
        bound = self.bound(uid)
        over = self.frame_then(uid)
        frame = over[:3, :3] / self._bound_size(above) if above is not None and self.nodes[uid].keeps_size else over[:3, :3]
        if not self.spans(frame):
            return bound
        turn = np.linalg.inv(frame) @ bound[:3, :3]  # its own turn and size then
        size = np.linalg.norm(turn, axis=0)
        pivot, shift, hinge, slide = self.pivots(uid)
        still = shift + pivot + turn / np.where(size == 0, 1.0, size) @ (slide + hinge - pivot) - turn @ hinge
        place = bound.copy()
        place[:3, 3] = over[:3, 3] + over[:3, :3] @ still
        return place

    def _rested(self, uid: int, size: Any = None) -> Any:
        """Node *uid* over its parent where the file states no bind for it: as it rests
        now, a joint at *size*: none of its own where None (:meth:`_stood_then`)."""
        if not self.nodes[uid].is_joint:
            return self.local(uid)
        return self.local(uid, {self.MOVES[2]: np.ones((1, 3)) if size is None else np.asarray(size, "f8")[None]})[0]

    def zeroed(self, uid: int) -> Any:
        """Where node *uid* stands with no move, turn or size of its own, over where what it
        hangs from was bound: the frame its own channels count from, where a bone that
        stands for it rests so that its channels are the node's."""
        zero = {self.MOVES[0]: np.zeros((1, 3)), self.MOVES[1]: np.zeros((1, 3)), self.MOVES[2]: np.ones((1, 3))}
        return self._hung_then(uid, self.local(uid, zero)[0])

    def _bound_size(self, uid: int) -> Any:
        """The size of node *uid*'s own when its skeleton was bound, below zero along each axis it
        was mirrored on then (:meth:`_mirrored_then`)."""
        above = self.nodes[uid].parent
        if uid not in self.binds:
            self.bound(uid)  # told as where it stood is (:meth:`_stood_then`)
            return self._sized.get(uid, np.ones(3) if self.nodes[uid].is_joint else self.setting(uid, self.MOVES[2]))
        if uid in self._sized:
            return self._sized[uid]
        turn, over = self.binds[uid][:3, :3], self.frame_then(uid)[:3, :3]
        if above is not None and self.nodes[uid].keeps_size:
            over = over / self._bound_size(above)
        if self.spans(over):
            turn = np.linalg.inv(over) @ turn
        size = np.linalg.norm(turn, axis=0)
        self._sized[uid] = np.where(size == 0, 1.0, size) * self._mirrored_then(uid, turn)
        return self._sized[uid]

    def bound_uneven(self, uid: int) -> bool:
        """Whether node *uid* had an uneven size when its skeleton was bound."""
        size = np.abs(self._bound_size(uid))
        return bool(np.ptp(size) > 1e-4 * max(1.0, float(size.max())))

    def _mirrored_then(self, uid: int, turn: Any) -> Any:
        """Along which of its axes the size of node *uid* was below zero (-1, else 1) where it
        stood at *turn* (3 x 3) over what it hangs from: a matrix says that a place is mirrored,
        never along which axes, so its size now says it where that could be; else all three, as
        a matrix is parted (``MaMatrix.parts``). Two below zero are a half turn too, so they are
        said where the turn it has now is nearer without that."""
        own = np.where(self.setting(uid, self.MOVES[2]) < 0.0, -1.0, 1.0)
        over = np.sign(np.linalg.det(turn))
        if own.prod() * over < 0.0:
            return np.full(3, over)
        if over > 0.0 and (own < 0.0).any():
            now = self.local(uid, {self.MOVES[2]: np.ones((1, 3))})[0][:3, :3]
            return own if (now * turn * own).sum() > (now * turn).sum() else np.ones(3)
        return own

    def mirrored(self, uid: int) -> Any:
        """Along which of its axes the size node *uid* had when its skeleton was bound was below
        zero: -1 there, else 1."""
        return np.where(np.asarray(self._bound_size(uid)) < 0.0, -1.0, 1.0)

    # ------------------------------------------------------------------ motion
    def sampled(self, uid: int, moves: Mapping[str, Mapping[int, Any]], at: Sequence[float]) -> Dict[str, Any]:
        """Node *uid*'s :attr:`MOVES` at each of the times *at* (``(n, 3)`` each), and those of its
        :attr:`PIVOTS` that *moves* moves: its curves in a take, the rest as the node rests."""
        out = {}
        rests = {prop: self.setting(uid, prop) for prop in self.MOVES}
        rests.update((prop, rest) for prop, rest in zip(self.PIVOTS, self.pivots(uid)) if moves.get(prop))
        for prop, rest in rests.items():
            values = np.repeat(np.asarray(rest, dtype=np.float64)[None, :], len(at), axis=0)
            for axis, channel in (moves.get(prop) or {}).items():
                values[:, axis] = channel.sample(at)
            out[prop] = values
        return out

    def frames(self, channels: Iterable[Any], fps: float) -> Any:
        """The times at which straight lines play *channels* as the file does:
        every key, and every frame a curve eases, steps or turns over between."""
        step, at = self.ticks / fps, []
        for channel in channels:
            at.append(channel.times)
            wide = np.flatnonzero(np.diff(channel.times) > step * 1.001) if len(channel.times) > 1 else ()
            for i in wide:
                if channel.values[i] == channel.values[i + 1] and not channel.bends(i):
                    continue
                first, last = channel.times[i] / step, channel.times[i + 1] / step
                between = np.arange(np.floor(first + 1.001), np.ceil(last - 1e-3)) * step
                at.append(np.round(between).astype(channel.times.dtype))
        return np.unique(np.concatenate(at)) if at else np.zeros(0)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

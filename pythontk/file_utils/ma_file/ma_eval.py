# !/usr/bin/python
# coding=utf-8
"""What a ``.ma``'s nodes compute at one frame: where each transform stands, what a
constraint or a math node gives, what a key curve says.

Angles are in radians, lengths in centimeters and times in ticks (6000 a second), as
Maya holds them; :class:`~.ma_text.MaText` holds the file's own units.
"""

import bisect
import json
import math
import re
from contextlib import contextmanager
from typing import Any, Callable, Collection, Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_humanik import MaHumanIk
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.ma_layers import MaLayers
from pythontk.file_utils.ma_file.ma_math import MaCurve, MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_quaternions import MaQuaternions
from pythontk.file_utils.ma_file.ma_ramp import MaStops
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_rivets import MaNurbsRivet, MaRivet
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape
from pythontk.file_utils.ma_file.ma_surface import MaSurface
from pythontk.file_utils.ma_file.ma_time_editor import MaTimeEditor
from pythontk.file_utils.ma_file.ma_text import MaNode, MaNodeTypes, MaText
from pythontk.file_utils.ma_file.ma_turns import MaTurnCurve, MaTurns, TurnFit
from pythontk.file_utils.placed_nodes import AnimationLayer
from pythontk.math_utils.key_curve import CurveKey, KeyCurve


class MaEval:
    """What each plug of a :class:`MaText` holds, at :attr:`frame`."""

    RATES = {
        "game": 15.0, "film": 24.0, "pal": 25.0, "ntsc": 30.0, "show": 48.0, "palf": 50.0, "ntscf": 60.0,
        "23.976fps": 24000 / 1001, "29.97fps": 30000 / 1001, "59.94fps": 60000 / 1001, "29.97df": 30000 / 1001,
        "sec": 1.0, "millisec": 1000.0, "min": 1 / 60, "hour": 1 / 3600,
    }  # fmt: skip
    #: The other rates Maya has a unit for, each the number its word says (``16fps``): it calls
    #: any other illegal as it opens a file, and plays that at 24 (measured in 2025).
    OTHER_RATES = (
        2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 40, 47.952, 75, 80, 90, 100, 119.88, 120, 125, 150, 200, 240, 250, 300, 375, 400, 500,
        600, 750, 1200, 1500, 2000, 3000, 6000, 44100, 48000,
    )  # fmt: skip
    LENGTHS = {
        "mm": 0.1, "millimeter": 0.1, "cm": 1.0, "centimeter": 1.0, "m": 100.0, "meter": 100.0, "km": 1e5, "kilometer": 1e5,
        "in": 2.54, "inch": 2.54, "ft": 30.48, "foot": 30.48, "yd": 91.44, "yard": 91.44, "mi": 160934.4, "mile": 160934.4,
    }  # fmt: skip
    TICKS = 6000.0
    _SCALES: Dict[Tuple[str, ...], Dict[str, float]] = {}  # :meth:`scales`, by the units asked of it
    AXES = "XYZ"
    ELEMENT = re.compile(r"(.*)\[(\d+)\](?:\.(\w+))?$")
    #: The ``fileInfo`` word a file says its up axis by: Maya's own says it nowhere.
    UP = "upAxis"
    #: The plugs that place a transform.
    PLACES = ("translate", "rotate", "scale", "shear", "offsetParentMatrix", "rotatePivot", "scalePivot", "rotateAxis", "inheritsTransform")

    def __init__(self, scene: MaText, fps: Optional[float] = None):
        """
        Parameters:
            scene: The file's text.
            fps: The frames a second to tell times in; by default the file's own. Each
                time stays the same second, as Maya keeps it where it imports a file
                into a scene of another rate.
        """
        self.scene = scene
        self.ticks = self.scales(scene.units)["time"]
        self.fps = self.TICKS / self.ticks
        #: How many of the frames told here one of the file's own lasts.
        self.pace = fps / self.fps if fps else 1.0
        if self.pace != 1.0:
            self.fps, self.ticks = float(fps), self.TICKS / fps
        self.frame = self.saved_frame = 1.0
        #: The key curve the scene's clock runs through, where its Time Warp is on.
        self.warp: Optional[MaNode] = None
        clock = scene.find("time1")
        if clock:
            fed = clock[0].sources.get("timewarpIn_Raw") if self.stored(clock[0], "enableTimewarp") else None
            self.warp = scene.nodes[fed[0]] if fed and scene.nodes[fed[0]].type == "animCurveTT" else None
            self.saved_frame = float(self.stored(clock[0], "outTime" if self.warp is None else "unwarpedTime") or 0.0) / self.ticks
        #: The frame each node is told as it stands at: in a scene that plays, the one all of it is measured at
        #: (:meth:`measured_at`, :meth:`stand`); of a still, the one the file was saved at.
        self.stands_at = self.frame = self.saved_frame
        self._held: Dict[int, Dict[str, Any]] = {}
        self._done: Dict[int, Dict[str, Any]] = {}
        self._keyed_range: Optional[List[float]] = None  # what is keyed, once asked
        self._solved: Dict[int, Dict[int, Dict[str, Any]]] = {}  # each IK handle's pose of its joints
        self._busy: Dict[Tuple[int, str], None] = {}  # what is being worked out, in the order it was asked for
        #: The ids of the nodes found to follow from themselves (:meth:`_closes`), whose place
        #: is no value of the file's: each app gives its own, by the order it works them out in.
        self.loops: Set[int] = set()
        self._curves: Dict[Tuple[int, str], MaCurve] = {}
        self._computes: Dict[str, Optional[Callable]] = {}
        self._limits: Dict[int, Dict[str, Optional[Tuple[Optional[float], Optional[float]]]]] = {}  # :meth:`_ends`, by node id
        self._bounding: Set[int] = set()  # the nodes an end of whose limits is being worked out
        #: ``{(a node, its plug), or what works one out: its number}`` (:meth:`worked_out`).
        self._worked: Dict[Tuple[Any, ...], int] = {}
        self._at: Dict[Tuple[int, str], List[int]] = {}
        self._chains: Optional[Dict[int, Any]] = None
        self._layers: Optional[MaLayers] = None
        self._editor: Optional[MaTimeEditor] = None
        #: ``{node id: (order, angles)}`` of each node that turns another by angles it picks of the two sets that
        #: spell a turn (:meth:`_turned`), as it last did, any offset of its own apart.
        self.picks: Dict[int, Tuple[str, List[float]]] = {}
        #: ``{(node id, what): value}`` of what no frame changes: a text read, a skin's weights.
        self.still: Dict[Tuple[int, str], Any] = {}
        #: ``{(node id, plug): what stands between what a shape of no faces gives there and the points it
        #: is made of}`` (``MaMesh.worn``): the wires say it.
        self.worn: Dict[Tuple[int, str], Any] = {}
        self._clock: Optional[Tuple[Dict[int, List[int]], List[int]]] = None
        self._rounds: Dict[int, Tuple[int, ...]] = {}  # :meth:`by_axis`, by node id
        self._reach: Dict[int, FrozenSet[int]] = {}
        self._behind: Dict[int, FrozenSet[int]] = {}  # :meth:`_behind_of`, by node id
        self._inner: Dict[int, FrozenSet[int]] = {}  # :meth:`_inward`, by node id
        self._tied: Dict[int, List[int]] = {}
        self._runs: Dict[Tuple[int, str], Dict[int, List[float]]] = {}
        self._routes: Dict[int, Dict[str, tuple]] = {}
        #: As `_held`, what no frame changes: what the file states of a plug nothing drives.
        self._rest: Dict[int, Dict[str, Any]] = {}
        #: ``{node id: {plug: value}}`` each node holds whatever drives it (:meth:`standing`).
        self._pose: Mapping[int, Mapping[str, Any]] = {}
        self._solving = True  # a solve sets a channel a key or a wire sets too (:meth:`unsolved`)

    @property
    def up(self) -> str:
        """The scene's up axis, ``"y"`` or ``"z"``: as the file's sender said it, else as
        Maya's own top camera looks down it; ``"y"`` with neither."""
        said = self.scene.file_info.get(self.UP)
        if said in ("y", "z"):
            return said
        tops = [node for node in self.scene.find("|top") if node.shared]
        return "z" if tops and abs(self.number(tops[0], "rotateX")) < math.pi / 4 else "y"

    #: The share of the largest a size comes to under which nothing is measured by it. A rig stands under it as the other
    #: app's singles have it (measured there on a leg by its IK: 16 degrees off at a size of 1e-5 for 1, 0.22 at
    #: 0.001, 0.14 at 0.01 where it stands 20 m out, nothing from 0.1 on).
    SIZED = 0.1
    #: How many frames of all it plays, its first and last among them, a size that no keys say is looked at in to tell
    #: whether it comes near nothing at all: a rig's limbs that stretch do not, and to play a long scene costs.
    LOOKS = 9

    @classmethod
    def measured_at(cls, span: Sequence[float], played: Optional[Mapping[Any, Optional[Sequence[Sequence[float]]]]] = None, sizes: Optional[Callable[[float, List[Any]], Sequence[Sequence[float]]]] = None) -> float:
        """The frame a scene that plays over *span* (its first and last) is measured at, by whoever reads or writes it: where
        each part of it stands, how a rig is held to its source and what a skin is bound by are told there. Its first, but
        where the size of something is next to nothing then, along any axis, for what it comes to (:attr:`SIZED`; a character
        that pops in: nothing under it stands anywhere of its own), the first at which none is so. Never the one the
        scene happens to stand at: a scene says one thing of itself, whenever it is asked. The frames are read one by one
        till that one, so what a size comes to is the largest its keys, a few looks or those frames say; one still nothing
        that something else than keys plays is waited for. Only a scene with no such frame is read to its end: the first at
        which the fewest are next to nothing is its own.

        Parameters:
            span: The scene's first and last frame.
            played: What has a size that plays, each with what the keys of each of its three axes say, none for one that
                stays, where keys alone play it, and with ``None`` where anything else does: that is looked at in
                :attr:`LOOKS` frames first.
            sizes: Says the three of each of those it is given at a whole frame.

        Example:
            >>> sizes = lambda frame, those: [{"pops": (1.0, 1.0, 1.0 if frame > 5 else 1e-5), "breathes": (0.9 + 0.02 * frame,) * 3}[one] for one in those]
            >>> [MaEval.measured_at((1, 9), {one: None}, sizes) for one in ("breathes", "pops")]
            [1.0, 6.0]
        """
        import numpy as np

        def read(frame: int, those: List[Any]) -> Any:
            return np.abs(np.array(sizes(float(frame), those), "f8"))

        first, last = math.floor(span[0]), math.ceil(span[1])
        told = dict(played or {})
        unsaid = [one for one, keys in told.items() if keys is None]
        looks = np.array([read(frame, unsaid) for frame in sorted({first + (last - first) * look // (cls.LOOKS - 1) for look in range(cls.LOOKS)})] if unsaid else ())
        told.update((one, looks[:, at].T.tolist()) for at, one in enumerate(unsaid))
        those = [one for one, axes in told.items() if not all(map(cls._stays_sized, axes))]
        if not those:
            return float(first)
        most, waits, said = np.array([[max(map(abs, axis), default=0.0) for axis in told[one]] for one in those]), np.array([[played[one] is None] for one in those]), []
        for frame in range(first, last + 1):
            said.append(read(frame, those))
            most = np.maximum(most, said[-1])
            if not (said[-1] < cls.SIZED * most).any() and not (waits & (most == 0.0)).any():
                return float(frame)
        return float(first + int((np.array(said) < cls.SIZED * np.max(said, axis=0)).any(axis=2).sum(axis=1).argmin()))

    @classmethod
    def _stays_sized(cls, sizes: Sequence[float]) -> bool:
        """Whether a size that comes to each of *sizes*, none where it stays, is never next to nothing for what it comes
        to (:attr:`SIZED`), nor passes through none: as most are, keyed with the rest, stretching or breathing."""
        least, most = sorted((min(sizes), max(sizes)), key=abs) if len(sizes) else (1.0, 1.0)
        return least * most > 0.0 and abs(least) >= cls.SIZED * abs(most)

    def stand(self, frame: float) -> None:
        """Have each node told as it stands at *frame* (:attr:`stands_at`), and go there."""
        self.stands_at = float(frame)
        self.go(self.stands_at)

    def go(self, frame: float) -> None:
        """Stand at *frame*. What nothing that moves on the way reaches stays worked out."""
        if frame == self.frame:
            return
        if self._clock is None:
            self._clock = self._moving()
        moving, always = self._clock
        low, high = sorted((self.frame, frame))
        going = set(always)
        for at in range(math.floor(low), math.ceil(high)):
            going.update(moving.get(at, ()))
        self.frame = frame
        for uid in set().union(*map(self._reached, going)):
            self._held.pop(uid, None)
            self.picks.pop(uid, None)
            self._limits.pop(uid, None)  # a limit something drives
            self._done.pop(uid, None)
            self._solved.pop(uid, None)

    @contextmanager
    def standing(self, pose: Mapping[int, Mapping[str, Any]]) -> Iterator[None]:
        """Work out with each node of *pose* (``{node id: {plug: value}}``) holding what it
        says there, whatever drives the plug: the scene as it stood when the pose was read,
        with all that has been made since reading it. So what holds one node from another
        (a constraint's offset) is measured as the two stood, not as a solver made since
        would have them."""
        was, self._pose = self._pose, pose
        self.forget()
        try:
            yield
        finally:
            self._pose = was
            self.forget()

    def driven(self, nodes: Iterable[MaNode]) -> Dict[int, Dict[str, Any]]:
        """``{node id: {plug: its value now}}`` (a pose: :meth:`standing`) of each channel of
        *nodes* and all they hang under that no key sets and something else does alone, a wire or
        an IK's solve (which would bend its chain anew from a parent left where its own channels
        stand it); of three one wire gives, by the name of the three too, which that wire is read by."""
        out: Dict[int, Dict[str, Any]] = {}
        going = list(nodes)
        while going:
            node = going.pop()
            if node.id in out or not self.scene.is_a(node, "transform"):
                continue
            plugs = [f"{what}{axis}" for what in self.LIMITED for axis in self.AXES]
            solved = [plug for plug in plugs if self.source(node, plug) is None and not self._parted(node) and self._posed(node, plug) is not None]
            held = {plug: self.get(node, plug) for plug in plugs if plug in solved or self.driven_alone(node, plug)}
            three = {what: [held.get(f"{what}{axis}") for axis in self.AXES] for what in self.LIMITED if what in node.sources}
            held.update({what: tuple(each) for what, each in three.items() if None not in each})  # a key on one is over the wire
            out[node.id] = {**held, **{plug: self.own_apart(node, plug) for plug in self.layers.over.get(node.id, ())}}
            going += [self.scene.nodes[uid] for uid in node.parents]
        return out

    def driven_alone(self, node: MaNode, plug: str) -> bool:
        """Whether something else than a key sets *plug* of *node*, which holds nothing of its
        own there."""
        return self.source(node, plug) is not None and self.keyed(node, plug) is None and self.mixed(node, plug) is None

    @contextmanager
    def unsolved(self) -> Iterator[None]:
        """Work out with each channel a key or a wire sets holding what that says, though a
        solve sets it too (an IK's keyed joints; each joint of one taken in part), and with no
        network moving a node by its offset parent matrix (:meth:`stacked`): the scene as its own channels stand it,
        as a landing that keys each channel as its file does stands it."""
        was, self._solving = self._solving, False
        self.forget()
        try:
            yield
        finally:
            self._solving = was
            self.forget()

    def forget(self, wires: bool = False) -> None:
        """Work everything out again: a value changed, or what is wired to what (*wires*)."""
        self._held.clear()
        self.picks.clear()
        self._rest.clear()
        self.loops.clear()
        self._limits.clear()
        self._keyed_range = None
        self._done.clear()
        self._solved.clear()
        self._at.clear()
        if wires:
            self._clock, self._chains, self._layers, self._editor = None, None, None, None
            self._curves.clear()  # one may play a turn with two others (:meth:`_turn_of`)
            self._reach.clear()
            self._behind.clear()
            self._inner.clear()
            self._routes.clear()
            self._rounds.clear()
            self.worn.clear()

    def _moving(self) -> Tuple[Dict[int, List[int]], List[int]]:
        """``({frame: the curves that move between it and the next}, what may move at any)``."""
        moving: Dict[int, List[int]] = {}
        always: List[int] = []
        for node in self.scene.nodes.values():
            frames, ever = self._stirring(node)
            if ever:
                always.append(node.id)
            for frame in frames:
                moving.setdefault(frame, []).append(node.id)
        return moving, always

    def _stirring(self, node: MaNode) -> Tuple[Collection[int], bool]:
        """``(the frames between each of which and the next the scene plays something from *node*, whether it
        may at any)``: its time, a key curve, the Time Editor. Nothing of any other node, which plays what
        it is given."""
        if node.type == "time":
            return (), True
        if node.type == MaTimeEditor.PLAYS:
            return self.editor.moves(), False
        if not node.is_time_curve:
            return (), False
        frames, endless = self.moves(node)
        fed = node.sources.get("input")
        return ((), True) if endless or (fed and self.scene.nodes[fed[0]].type != "time") else (frames, False)

    def _is_player(self, uid: int) -> bool:
        """Whether the scene plays from the node *uid*."""
        frames, ever = self._stirring(self.scene.nodes[uid])
        return ever or bool(frames)

    def moves(self, curve: MaNode) -> Tuple[Set[int], bool]:
        """What :meth:`MaCurve.moves` says of the key curve *curve* on the frames told; one the
        scene's clock runs through a warp to may change at any."""
        frames, endless = self.curve(curve).moves(self.fps)
        return frames, endless or self.warp is not None

    def plays(self, node: MaNode) -> bool:
        """Whether anything the scene plays reaches *node*."""
        return any(map(self._is_player, self._behind_of(node.id)))

    def stirs(self, node: MaNode, first: float, last: float) -> Tuple[List[int], List[float]]:
        """``(the whole frames from *first* to *last* on either side of which something the scene plays
        changes what *node* says, the frames a key of that is at)``, however far from it that is:
        a curve of its own, of what it hangs in or reads, of a matrix, a weight or a goal on the
        way. None of a node that stands still."""
        by = self._players(self._behind_of(node.id))
        within = range(math.ceil(first), math.floor(last) + 1)
        moving = [self._stirring(self.scene.nodes[uid]) for uid in by]
        if not any(always for _frames, always in moving):
            within = sorted({at for frames, _always in moving for frame in frames for at in (frame, frame + 1)}.intersection(within))
        curves = [self.scene.nodes[uid] for uid in by if self.scene.nodes[uid].is_time_curve]
        keys = sorted({round(x * self.fps, 6) for curve in curves for x in self.curve(curve).xs})
        return list(within), keys[bisect.bisect_left(keys, first) : bisect.bisect_right(keys, last)]

    #: What a transform's size, or how its turn is made, is told by.
    MADE = ("scale", "shear", "rotateOrder", "inheritsTransform", "segmentScaleCompensate", "offsetParentMatrix")
    #: What a constraint that mixes turns reads of a target or of its own node that has no part in the turn.
    PLACED = ("targetTranslate", "targetRotatePivot", "targetRotateTranslate", "targetScale", "targetInverseScale", "constraintTranslate", "constraintRotatePivot", "constraintRotateTranslate")

    def turned_by(self, node: MaNode) -> Optional[Tuple[List[MaNode], List[MaNode]]]:
        """``(the key curves of angles that turn *node*, those of another kind that have a part in it, as a
        weight's)``: *node* mixes turns, or parts a matrix. None unless between two changes of the others it
        turns no further than the first do, all together (times :meth:`sways`): each turns something the
        node reads, or that hangs in, evenly sized, alone or by a constraint of one target.
        None then where a place turns it (an aim, an IK), a layer, a mix of angles, a formula."""
        nodes, angles, others, seen = self.scene.nodes, {}, {}, set()

        def feeds(at: MaNode) -> Iterator[Tuple[str, MaNode, str]]:
            """``(the plug, without its axis, what is wired to it, by which of its own)`` of what plays there."""
            return ((MaText.leaf(into).rstrip("XYZ"), nodes[uid], MaText.leaf(own)) for into, (uid, own) in at.sources.items() if uid != at.id and self.plays(nodes[uid]))

        def even(size: Sequence[float], shear: Sequence[float]) -> bool:
            return max(map(abs, size)) - min(map(abs, size)) <= 1e-6 * max(map(abs, size)) and max(map(abs, shear)) < 1e-6

        def keyed(curve: MaNode) -> bool:
            if self.in_time(curve):
                (angles if curve.type == "animCurveTA" else others)[curve.id] = curve
            return self.in_time(curve)

        def spun(at: MaNode) -> bool:
            """Whether the transform *at* turns by its own channels so."""
            if at.id in self._solves():
                return False
            for name, by, own in feeds(at):
                if name in ("rotate", "rotateAxis", "jointOrient"):
                    if not (keyed(by) or name == "rotate" and own.startswith("constraintRotate") and follows(at, by)):
                        return False
                elif name in ("rotateOrder", self.LAID):
                    return False
            return True

        def follows(at: MaNode, by: MaNode) -> bool:
            """Whether *at* turns as the constraint *by*, of one target, says, each angle of it."""
            whole = at.sources.get("rotate") == (by.id, "constraintRotate") or all(at.sources.get(f"rotate{axis}") == (by.id, f"constraintRotate{axis}") for axis in self.AXES)
            weighed = any(name == "targetWeight" or name not in self.PLACED and keyed(of) for name, of, _own in feeds(by))
            return whole and not weighed and len(self._targets(by)) == 1 and self.number(at, "rotateOrder") == self.number(by, "constraintRotateOrder") and mixes(by)

        def stands(at: MaNode) -> bool:
            """Whether all that turns the transform *at*, above it too, does so, and is evenly sized."""
            if at.id in seen:
                return True
            seen.add(at.id)
            sized = even(self.three(at, "scale"), self.three(at, "shear")) and not any(name in self.MADE or name == "inverseScale" and by.id not in at.parents for name, by, _own in feeds(at))
            return sized and spun(at) and hangs(at)

        def hangs(at: MaNode) -> bool:
            return rigid(at, "offsetParentMatrix") and all(stands(nodes[uid]) for uid in at.parents)

        def rigid(at: MaNode, plug: str) -> bool:
            """Whether the matrix *plug* of *at* is of what :meth:`stands`, or stands still, evenly sized."""
            by, own = self.source(at, plug) or (None, "")
            if by is None or not self.plays(by):
                return even(*MaMatrix.parts(self.matrix(at, plug))[:2])
            if by.type == "inverseMatrix":
                return rigid(by, "inputMatrix")
            if by.type == "multMatrix":
                return all(rigid(by, f"matrixIn[{i}]") for i in self.indices(by, "matrixIn"))
            if not self.scene.is_a(by, "transform") or self.scene.is_a(by, "constraint"):
                return False
            return hangs(by) if own.startswith("parent") else stands(by)

        def mixes(by: MaNode) -> bool:
            """Whether the constraint *by* takes the turns of such alone, by weights that are keyed."""
            if by.id in seen:
                return True
            seen.add(by.id)
            for name, of, _own in feeds(by):
                if keyed(of) or name in (*self.PLACED, "targetParentMatrix", "constraintParentInverseMatrix"):
                    continue
                reads = name in ("targetRotate", "targetRotateOrder", "targetJointOrient") and spun(of)  # a target
                if not reads and (name not in ("constraintRotateOrder", "constraintJointOrient", "inverseScale") or any(into in (*self.MADE, "jointOrient") for into, _by, _it in feeds(of))):
                    return False
            return rigid(by, "constraintParentInverseMatrix") and all(rigid(by, f"target[{i}].targetParentMatrix") for i in self.indices(by, "target"))

        tells = mixes(node) if node.type in ("orientConstraint", "parentConstraint") else node.type == "decomposeMatrix" and rigid(node, "inputMatrix") and not any(name == "inputRotateOrder" for name, _by, _own in feeds(node))
        return ([*angles.values()], [*others.values()]) if tells else None

    def sways(self, node: MaNode) -> float:
        """How far *node*, which mixes turns, turns now, at most, for each radian all it mixes do, by still
        weights: as far, of one. The nearer the sum of an *average* is to none, or two are to half a turn
        apart, where the short way becomes the long, the further; and the sides of an *average* change
        where the angles its targets hang by do (:meth:`side`)."""
        targets = self._targets(node) if self.scene.is_a(node, "constraint") else []
        if len(targets) < 2:
            return 1.0
        sides, way, held, by = [self.side(node, at) for _share, at in targets], int(self.number(node, "interpType", 1)), None, 1.0
        if min(share for share, _at in targets) < 0.0:
            return math.inf
        if way == 1:
            held = [sum(share * side[axis] for (share, _at), side in zip(targets, sides)) for axis in range(4)]
            least = min([math.hypot(*held), *(MaMatrix.room(MaMatrix.picked(self._over_target(node, at))) / 2.0 for _share, at in targets)])
            return math.pi / 2.0 / least if least > 0.0 else math.inf
        for (share, _at), side in zip(targets, sides):
            if held is not None:
                near = min(abs(MaMatrix.dot(held[:3], side[:3]) + held[3] * side[3]), 1.0)
                near = min(near, math.sqrt(1.0 - near * near)) / 2.0 if way == 3 else near
                if near <= 0.0:
                    return math.inf
                by *= math.pi / 2.0 / near
            held = side if held is None else MaMatrix.slerp(held, side, share, far=way == 3)
        return by

    #: The plugs an aim constraint reads where its ends stand by: its targets, its own node, its up object.
    ENDS = ("targetTranslate", "targetParentMatrix", "constraintTranslate", "constraintParentInverseMatrix", "worldUpMatrix")
    #: What the plugs of a transform that say how it draws, and no more, begin with.
    DRAWN = ("visibility", "lodVisibility", "drawOverride", "override")

    def carried_by(self, node: MaNode) -> Optional[List[MaNode]]:
        """The key curves that move the ends of the *node*, an ``aimConstraint`` (:attr:`ENDS`), where all
        that plays there is places: what an end hangs in is never turned or sized, so each curve moves it
        along one line, by as much as it says. The way the aim points and its up (:meth:`pointed`) are then
        at any time a sum: what each curve says, times what never changes, and one more that never does.
        None where anything else plays a part: a turn or a size above an end, a weight, a constraint, a
        solve, a formula, a limit."""
        nodes, curves, seen = self.scene.nodes, {}, set()

        def fits(at: MaNode, plug: str, free: bool) -> bool:
            """Whether *plug* of *at* never changes; or, *free*, by such curves alone, which *curves* gains."""
            leaf = MaText.leaf(plug)
            name = leaf.rstrip("XYZ")
            if (at.id, name, free) in seen or not self.plays(at):
                return True
            seen.add((at.id, name, free))
            if free and at.type == "animCurveTL" and self.in_time(at):
                curves[at.id] = at
                return True
            if not self.scene.is_a(at, "transform") or self.scene.is_a(at, "constraint") or at.id in self._solves() or self.limits(at) or self.LAID in at.sources:
                return False
            fed = [(MaText.leaf(into).rstrip("XYZ"), *by) for into, by in at.sources.items()]
            if name.startswith(("parent", "world")):  # its own offset parent matrix is of the one, and all that places it of the other
                fed = [wire for wire in fed if (wire[0] in ("offsetParentMatrix", "inheritsTransform") if name.startswith("parent") else not wire[0].startswith(self.DRAWN))]
                fed += [("offsetParentMatrix", above, "worldMatrix") for above in at.parents]
            elif "w" in (self.scene.row(at, leaf) or ("", "", ""))[2]:
                fed = [wire for wire in fed if wire[0] == name]
            else:  # worked out from others
                return False
            return all([fits(nodes[uid], own, free and into in ("translate", "offsetParentMatrix")) for into, uid, own in fed])

        fed = [(nodes[uid], own, MaText.leaf(into).rstrip("XYZ") in self.ENDS) for into, (uid, own) in node.sources.items() if uid != node.id]
        return list(curves.values()) if all([fits(*wire) for wire in fed]) else None

    def _players(self, among: Collection[int]) -> List[int]:
        """The ids of those of the nodes *among* the scene plays from, as Maya takes them: its time, then
        each curve that moves in the order the file states them."""
        held = set(filter(self._is_player, among))
        ordered = held if len(held) < 2 else (uid for uid in self.scene.nodes if uid in held)
        return sorted(ordered, key=lambda uid: self.scene.nodes[uid].type != "time")

    def follows(self, node: MaNode) -> FrozenSet[int]:
        """The ids of the nodes whose values follow from *node*'s, its own with them."""
        return self._reached(node.id)

    def loop(self, node: MaNode, alone: bool = False) -> bool:
        """Whether where *node* stands is worked out through a loop (:attr:`loops`), or, *alone*,
        whether it is a part of one, at a frame stood at so far."""
        self.world(node)
        return node.id in self.loops or not alone and not self.loops.isdisjoint(self._behind_of(node.id))

    def _reached(self, uid: int) -> FrozenSet[int]:
        """The nodes whose values follow from the node *uid*'s."""
        held = self._reach.get(uid)
        if held is None:
            held = self._reach[uid] = frozenset(self._walk(uid))
        return held

    def _walk(self, uid: int, shut: Collection[int] = ()) -> Set[int]:
        """The nodes whose values follow from the node *uid*'s by a way through none of *shut*."""
        nodes, seen, going = self.scene.nodes, {uid}, [uid]
        if self._chains is None:
            self._solves()
        while going:
            at = nodes[going.pop()]
            near = list(self._tied.get(at.id, ()))
            if self.scene.is_a(at, "dagNode"):
                near += at.children
            near += [end for _own, end in self._readers(at)]
            for other in near:
                if other not in seen and other not in shut:
                    seen.add(other)
                    going.append(other)
        return seen

    def _behind_of(self, uid: int) -> FrozenSet[int]:
        """The nodes whose values the node *uid*'s follow from, its own with them: :meth:`_reached`, asked from
        the other end. So what plays into one node costs what stands behind it, not all the scene plays."""
        held = self._behind.get(uid)
        if held is None:
            held = self._behind[uid] = frozenset(self._walk_back(uid))
        return held

    def _walk_back(self, uid: int, shut: Collection[int] = ()) -> Set[int]:
        """The nodes whose values the node *uid*'s follow from by a way through none of *shut*:
        each that :meth:`_walk` finds it from."""
        nodes, seen, going = self.scene.nodes, {uid}, [uid]
        if self._chains is None:
            self._solves()
        while going:
            at = nodes[going.pop()]
            near = list(self._tied.get(at.id, ()))
            near += [above for above in at.parents if self.scene.is_a(nodes[above], "dagNode")]
            near += [by for plug, (by, own) in at.sources.items() if self._goes_on(nodes[by], own, at, plug)]
            for other in near:
                if other not in seen:
                    seen.add(other)
                    if other not in shut:
                        going.append(other)
        return seen

    #: The plugs that only name what is wired into them: the members of a set, what a clip moves.
    NAMED = ("SetMembers[", "rosterItems[", "targetAttribute[")

    def _readers(self, node: MaNode) -> Iterator[Tuple[str, int]]:
        """Each plug of *node* a value goes on from, with the id of the node that reads it."""
        for own, ends in node.outs.items():
            for uid, plug in ends:
                if self._goes_on(node, own, self.scene.nodes[uid], plug):
                    yield own, uid

    def _goes_on(self, node: MaNode, own: str, reader: MaNode, plug: str) -> bool:
        """Whether a value goes on from the plug *own* of *node* by its wire to the *plug* of *reader*."""
        if (self.scene.row(node, MaText.leaf(own)) or ("", ""))[1] == "message" or node.type == "time" and reader.is_time_curve:
            return False
        return not any(names in plug for names in self.NAMED)

    # ---------------------------------------------------------------- reading
    @classmethod
    def rate(cls, fps: float) -> Tuple[str, float]:
        """The unit Maya has for *fps* frames a second, the nearest where it has none: its word,
        and how many it is."""
        held = {**cls.RATES, **{f"{count:g}fps": float(count) for count in cls.OTHER_RATES}}
        return min(held.items(), key=lambda unit: abs(math.log(unit[1] / fps)))

    @classmethod
    def scales(cls, units: Mapping[str, str]) -> Dict[str, float]:
        """What one of each of *units* is, as Maya holds it, by the kind of attribute."""
        key = units["linear"], units["angle"], units["time"]
        held = cls._SCALES.get(key)
        if held is None:
            rate = units["time"]
            fps = cls.RATES.get(rate) or float(rate.replace("fps", "").replace("df", "") or 24)
            angle = 1.0 if units["angle"].startswith("rad") else math.pi / 180
            held = cls._SCALES[key] = {"distance": cls.LENGTHS.get(units["linear"], 1.0), "angle": angle, "time": cls.TICKS / fps}
        return held

    def unit(self, node: MaNode, attr: str) -> float:
        """What one of the units *node* is stated in is, as Maya holds it, for *attr*."""
        return self.scales(node.units).get((self.scene.row(node, attr) or ("", ""))[1], 1.0)

    #: What one of each number a reader is told is, as Maya holds it: a length is told in
    #: centimeters and an angle in degrees, whatever the file is stated in. Maya's networks
    #: compute on what it holds (measured in 2025: a matrix's numbers and a length's bounds are
    #: centimeters in a file in inches, and a ``unitConversion`` stands wherever a plain number
    #: is to be one), so in any other unit a constant beside a plug means another length.
    TOLD = {"distance": 1.0, "angle": math.pi / 180}

    def told(self, node: MaNode, attr: str) -> float:
        """What one of the units *attr* of *node* is told in is, as Maya holds it (:attr:`TOLD`)."""
        kind = (self.scene.row(node, attr) or ("", ""))[1]
        return self.TOLD[kind] if kind in self.TOLD else self.unit(node, attr)

    def stored(self, node: MaNode, plug: str) -> Any:
        """What the file says *plug* holds, else its default (which the table keeps in
        centimeters and degrees)."""
        value = node.values.get(plug)
        attr = MaText.leaf(plug)
        if value is None:
            row = self.scene.row(node, attr)
            if row is None:
                return None
            value = self._ran(node, plug) if node.bulk else None
            if value is not None:
                return value * self.unit(node, attr)
            kids = self.scene.children_of(node, attr)
            if kids:
                stem = f"{plug}." if plug.endswith("]") else MaText.stem(plug)
                return tuple(self.stored(node, stem + kid) for kid in kids)
            value = row[4]
            if value is None:
                return list(MaMatrix.IDENTITY) if row[1] == "matrix" else None
            if isinstance(value, (int, float)):
                return value * {"angle": math.pi / 180, "time": self.ticks * self.pace}.get(row[1], 1.0)
            return value
        if isinstance(value, tuple) and value and value[0] == "xform":
            return self._xform(value[1])
        if isinstance(value, float):
            return value * self.unit(node, attr)
        return value

    def store(self, node: MaNode, plug: str, number: Any) -> None:
        """Have the file say *plug* of *node* holds *number*, as Maya holds it (:meth:`stored`): in the unit
        that plug has, if any, and the file is stated in; whole where it counts; a matrix as it is. Whatever
        writes a number it worked out into a scene's own text says it so."""
        attr = MaText.leaf(plug)
        kind = (self.scene.row(node, attr) or ("", ""))[1]
        if kind in ("matrix", "t:Matrix"):
            self.scene.put(node, plug, *number, kind="matrix")
        elif kind in self.COUNTED:
            whole = int(RigExpr.MEANS["round"](number))
            self.scene.put(node, plug, bool(whole) if kind == "Boolean" else whole)
        else:
            self.scene.put(node, plug, number / self.unit(node, attr))

    @staticmethod
    def _xform(words: Sequence[str]) -> Matrix:
        """A ``matrix "xform"`` value: scale, rotate (radians) and its order, translate,
        shear, each pivot with its move, the two orients, and one over the parent's scale, where
        that is set aside (measured in Maya 2025, as the rest)."""
        numbers = [MaEval.plain(word) for word in words]
        at, taken = 0, []
        for count in (3, 3, 1, 3, 3, 3, 3, 3, 3, 4, 4, 3, 1):
            taken.append(numbers[at : at + count])
            at += count
        scale, rotate, order, move, shear, scale_pivot, scale_move, rotate_pivot, rotate_move, axis, orient, above, compensate = taken
        still, none = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
        steps = [
            MaMatrix.translation([-v for v in scale_pivot or still]), MaMatrix.scaling(scale), MaMatrix.shearing(shear or still),
            MaMatrix.translation(scale_pivot or still), MaMatrix.translation(scale_move or still),
            MaMatrix.translation([-v for v in rotate_pivot or still]), MaMatrix.from_quaternion(axis or none),
            MaMatrix.rotation(rotate, int(order[0])), MaMatrix.from_quaternion(orient or none),
            MaMatrix.translation(rotate_pivot or still), MaMatrix.translation(rotate_move or still),
        ]  # fmt: skip
        if compensate and compensate[0]:
            steps.append(MaMatrix.scaling(above))
        return MaMatrix.product(*steps, MaMatrix.translation(move))

    def source(self, node: MaNode, plug: str) -> Optional[Tuple[MaNode, str]]:
        """What drives *plug*: the plug wired to it, or the like child of the one
        wired to its compound; nothing one gives a compound a part of which has a wire of its own,
        which that part plays by (measured in Maya 2025, whatever compound and whichever came first)."""
        wired = node.sources.get(plug)
        if wired is not None:
            if len(node.sources) > 1 and any(part in node.sources for part in self.parts(node, plug)):
                return None
            return self.scene.nodes[wired[0]], wired[1]
        if node.type == "unitConversion" and plug.startswith("input["):  # a part of what goes in, as its output's is asked
            whole = self.source(node, "input")
            kids = self.scene.children_of(whole[0], MaText.leaf(whole[1])) if whole else []
            at = int(plug[len("input[") : -1])
            if whole and whole[0].type == node.type:  # which names none itself
                return whole[0], f"{whole[1]}[{at}]"
            return (whole[0], MaText.stem(whole[1]) + kids[at]) if at < len(kids) else None
        if plug.endswith("]") or not node.sources:
            return None
        attr = MaText.leaf(plug)
        row = self.scene.row(node, attr)
        if row is None or not row[3]:
            return None
        head = plug[: -len(attr)]
        for above in (head + row[3], head[:-1]):  # ``translate``; ``input3D[0]``
            wired = node.sources.get(above)
            if wired is None:
                continue
            source = self.scene.nodes[wired[0]]
            kids = self.scene.children_of(source, MaText.leaf(wired[1]))
            at = self.scene.children_of(node, row[3]).index(attr)
            if at >= len(kids):  # it names none: a conversion's output, which takes on what goes in, or a plug-in's own
                return source, f"{wired[1]}[{at}]"
            stem = f"{wired[1]}." if wired[1].endswith("]") else MaText.stem(wired[1])
            return source, stem + kids[at]
        return None

    def driver(self, node: MaNode, plug: str) -> Optional[Tuple[MaNode, str, float]]:
        """``(the node, its plug, what it is times on the way)`` of what drives *plug*, past the
        conversions on the wire (:meth:`given_by`); ``None`` for nothing."""
        passed: List[MaNode] = []
        fed = self.given_by(self.source(node, plug), passed=passed)
        return None if fed is None else (*fed, math.prod(self.number(by, "conversionFactor", 1.0) for by in passed))

    def given_by(self, end: Optional[Tuple[MaNode, str]], kinds: Collection[str] = ("unitConversion",), passed: Optional[List[MaNode]] = None) -> Optional[Tuple[MaNode, str]]:
        """What gives *end*, a node and its plug, past the nodes of *kinds* on the wire, which Maya puts there where
        its two ends count in different units; ``None`` where nothing feeds them, or they feed themselves.

        Parameters:
            passed: Gains each node passed, the nearest to *end* first.
        """
        passed = [] if passed is None else passed
        while end is not None and end[0].type in kinds:
            if end[0] in passed:
                return None
            passed.append(end[0])
            end = self.source(end[0], end[1].replace("output", "input"))
        return end

    def get(self, node: MaNode, plug: str) -> Any:
        """The value of *plug* (canonical) at this frame."""
        if self._pose:
            said = self._pose.get(node.id)
            if said is not None and plug in said:
                return said[plug]
        if node.id in self._bounding and plug in self.HELD:
            return self._bare(node, plug)
        held = self._held.get(node.id)
        if held is not None and plug in held:
            return held[plug]
        held = self._rest.get(node.id)
        if held is not None and plug in held:
            return held[plug]
        key = (node.id, plug)
        if key in self._busy:
            self._closes(key)
            return self.stored(node, plug)  # what the file was saved with
        self._busy[key] = None
        bounding = self._bounding
        if plug in self.LIMITS and plug in node.sources:  # by what a limit goes by, its own node's channels read as they are set (:meth:`_bare`)
            self._bounding = bounding | {node.id}
            for uid in self._inward(node):  # who asked for one between before had those as their limits hold them
                for held in (self._held, self._rest, self._done):
                    held.pop(uid, None)
        try:
            if len(self._busy) > self.DEEP:
                self._work_out_behind(node, plug)
            value = self._value(node, plug)
            if plug in self.HELD:
                value = self._limited(node, plug, value)
                if self._at_rest(node, plug):
                    self._rests(node, plug, value)
                if self._solving and plug.startswith("translate") and self.LAID in node.sources:
                    value = self._laid(node, plug, value)
        finally:
            self._busy.pop(key, None)
            self._bounding = bounding
        self._held.setdefault(node.id, {})[plug] = value
        return value

    def _work_out_behind(self, node: MaNode, plug: str) -> None:
        """Work out what *plug* of *node* follows from (:meth:`_follows`), the farthest first, so that a network of any
        length is read by recursion no deeper than :attr:`DEEP`. Of plugs that follow from one another only the one
        they are come into by is asked for, and none that *node* itself is asked for by: a round is worked out as by
        recursion alone (:meth:`_closes`). So the plugs are gone through as Tarjan does to find such rounds."""
        start = self._followed(node, plug)
        place, first = {start: 0}, {start: 0.0}  # each met, by its turn; the first of those it comes round to
        way, open_ = [(start, node, plug, iter(self._follows(node, plug)))], [start]
        while way:
            key, at, own, behind = way[-1]
            for by, gives in behind:
                if any(gives in held.get(by.id, ()) for held in (self._pose, self._held, self._rest)):
                    continue
                fed = self._followed(by, gives)
                if fed in self._busy or (by.id, gives) in self._busy:  # asked for already, by what asks for this
                    first[key] = -1.0
                elif fed in place:
                    first[key] = min(first[key], first[fed])
                else:
                    place[fed] = first[fed] = len(place)
                    way.append((fed, by, gives, iter(self._follows(by, gives))))
                    open_.append(fed)
                    break
            else:
                way.pop()
                if way and first[key] == place[key]:
                    self.get(at, own)
                    while first[key] != math.inf:
                        first[open_.pop()] = math.inf
                if way:
                    above = way[-1][0]
                    first[above] = min(first[above], first[key])

    def _followed(self, node: MaNode, plug: str) -> Tuple[int, str]:
        """What *plug* of *node* is worked out with: all the node gives, where it computes that, else the plug alone."""
        source, kids, *_said = self._routes.get(node.id, {}).get(plug) or self._route(node, plug)
        return node.id, "" if source is None and not kids and self._computing(node) is not None else plug

    def _follows(self, node: MaNode, plug: str) -> List[Tuple[MaNode, str]]:
        """The plugs that *plug* of *node* is worked out from, by the wires and the tree: all its node reads, where it
        is one the node computes."""
        source, kids, attr, channel, in_dag, _counted = self._routes.get(node.id, {}).get(plug) or self._route(node, plug)
        if source is not None or kids:
            return [source] if source is not None else [(node, kid) for kid in kids]
        if self._computing(node) is not None:
            return [fed for fed in (self.source(node, into) for into in node.sources) if fed is not None]
        what = attr.replace("InverseMatrix", "Matrix").replace("inverseMatrix", "matrix")
        if channel or not in_dag or what not in ("matrix", "xformMatrix", "worldMatrix", "parentMatrix"):
            return []
        made = [] if what == "parentMatrix" else [(node, part) for part in self.PLACE[self.scene.is_a(node, "joint")]]
        if what in ("worldMatrix", "parentMatrix"):
            made.append((node, "offsetParentMatrix"))
            if node.parents and self.stored(node, "inheritsTransform"):
                way = self.scene.chains(node.id)[int(plug[len(attr) + 1 : -1]) if plug.endswith("]") else 0]
                made.append((self.scene.nodes[way[-2]], f"worldMatrix[{self.scene.chains(way[-2]).index(way[:-1])}]"))
        return made

    def _bare(self, node: MaNode, plug: str) -> Any:
        """The channel *plug* of *node*, or the three of a family, as it is set, past any limit of
        its own: what one of those that goes by it reads, however many nodes between (measured in
        Maya 2025, however it evaluates). Held nowhere."""
        key = (node.id, f"{plug} as it is set")  # apart from the channel, which may be what asks
        if key in self._busy:
            self._closes(key)
            return self.stored(node, plug)
        self._busy[key] = None
        try:
            return self._value(node, plug)
        finally:
            del self._busy[key]
            self._rest.get(node.id, {}).pop(plug, None)

    def _closes(self, key: Tuple[int, str]) -> None:
        """Hold in :attr:`loops` the nodes *key* (a plug, or all a node gives) is worked out
        through, where it is asked for by what it is worked out from. No loop are a node that
        asks for a plug of its own, which the file states, whatever stands between (how a motion path
        rolls by where on it one is), and a solver for the joints it poses, as they rest."""
        node, plug = self.scene.nodes.get(key[0]), key[1]  # one taken out by now has none
        if plug and node is not None and self.source(node, plug) is None and not self.scene.is_a(node, "dagNode") and "w" in (self.scene.row(node, plug) or ("", "", ""))[2]:
            return
        through = {key}
        for asked in reversed(self._busy):  # the last asked for first: most ask for their own
            if asked == key:
                break
            through.add(asked)
        nodes = {uid for uid, _plug in through}
        solve = (self._chains or {}).get(key[0])  # one that is asked while the chains are looked for poses none yet
        if len(nodes) > 1 and (solve is None or (solve.handle.id, "") not in through):
            self.loops |= nodes

    #: What of a transform the surface it is laid on is wired into, by a ``geometryConstraint``.
    LAID = "geometry"

    def laid_by(self, node: MaNode) -> Optional[MaNode]:
        """The ``geometryConstraint`` that lays the transform *node* on a surface; ``None``
        where none does."""
        held = node.sources.get(self.LAID)
        held = None if held is None else self.scene.nodes[held[0]]
        return held if held is not None and held.type == "geometryConstraint" else None

    def by_axis(self, node: MaNode) -> Tuple[int, ...]:
        """The axes (each its place in XYZ) along which Maya lays *node* on its surface one after
        another, as the file wires its channels; none where it lays its place whole.

        Measured in Maya 2025. A constraint that places the node reads it too, and Maya plays such
        a round from where the first thing the file plays comes into it. That is the constraint:
        each channel it gives then comes, and is laid, by itself. It is the node (a key of its own
        stated before the keys of what it follows): the place is whole by then. Whole it is as well
        where the surface moves, or what the node hangs in; where one wire gives the three
        channels, or one of the round reads the three as one, as an aim does; and, whatever else,
        at the frame a file is opened at. A key on one of the channels is followed, whether it was
        made before the constraint or after, wherever Maya plays the scene or bakes it; one matrix
        asked for with the evaluation manager off (as a headless run starts) may be from before."""
        held = self._rounds.get(node.id)
        if held is None:
            held = self._rounds[node.id] = tuple(map(self._PLACE.index, self._laid_apart(node)))
        return held

    def _laid_apart(self, node: MaNode) -> List[str]:
        """The channels :meth:`by_axis` tells of."""
        by, wired = self.laid_by(node), [plug for plug in node.sources if plug in self._PLACE]
        if by is None or not wired or "translate" in node.sources or self.scene.is_a(node, "ikHandle"):
            return []
        nodes, turning = self.scene.nodes, self._round_of(node)
        stands = {uid for uid, _plug in by.sources.values()} - {by.id, node.id} | set(node.parents) | {at[0] for plug, at in node.sources.items() if plug.startswith("offsetParentMatrix")}
        if any(own == "translate" and uid in turning for own, uid in self._readers(node)) or any(self.plays(nodes[uid]) for uid in stands):
            return []
        feeds = {node.sources[plug][0] for plug in wired}
        if not any(uid != by.id and self.scene.is_a(nodes[uid], "constraint") and feeds & self._walk(uid, {node.id}) for uid in turning):
            return []
        first = next(iter(self._players(self._behind_of(node.id))), None)
        return [] if first is None or first in self._walk_back(node.id, turning) else wired

    def ahead(self, node: MaNode) -> List[int]:
        """The ids of the curves the file plays into *node* by a way past the constraints that
        place it, which has Maya lay it whole where such a one is stated first (:meth:`by_axis`)."""
        return [uid for uid in self._players(self._walk_back(node.id, self._round_of(node))) if self.scene.nodes[uid].type != "time"]

    _PLACE = ("translateX", "translateY", "translateZ")

    def _round_of(self, node: MaNode) -> Set[int]:
        """The nodes that follow from where *node* stands and that it follows from in turn: those
        under it, and what reads a plug of it that something gives, or that Maya works out."""
        going = set(node.children)
        for own, uid in self._readers(node):
            leaf = MaText.leaf(own)
            row = self.scene.row(node, leaf)
            if (row and "w" not in row[2] and not leaf.startswith("parent")) or any(plug.startswith(own) or own.startswith(plug) for plug in node.sources):
                going.add(uid)
        behind = set().union(*(self._walk(uid, {node.id}) for uid in going - {node.id}))
        return behind & self._behind_of(node.id)

    def _laid(self, node: MaNode, plug: str, value: Any) -> Any:
        """*value* of *node*'s own ``translate``, or of one of its three, as what lays the node
        on a surface leaves it: the channel stays the node's own, key and all, and the node
        reads as it stands (measured in Maya 2025: past its limits too)."""
        by = self.laid_by(node)
        stands = self._made(by).get("constraintGeometry") if by is not None else None
        return value if stands is None else tuple(stands) if plug == "translate" else stands[self.AXES.index(plug[-1])]

    def own_move(self, node: MaNode) -> List[float]:
        """*node*'s ``translate`` by its own channels, as its limits hold them, whatever lays it
        on a surface."""
        plugs = [f"translate{axis}" for axis in self.AXES]
        return [float(self._limited(node, plug, self._value(node, plug)) or 0.0) for plug in plugs]

    #: What a transform's limits hold, by the word each limit is named with.
    LIMITED = {"translate": "Trans", "rotate": "Rot", "scale": "Scale"}

    #: ``{an attribute that is an end of a transform's own limits, or its switch: (the channel it
    #: holds, which end, whether it is the switch)}``, the parts a graph names it by
    #: (``RigGraph.limit_on``).
    LIMITS: Dict[str, Tuple[str, int, bool]] = {
        f"{end}{word}{axis}Limit{switch}": (f"{family}.{axis.lower()}", at, bool(switch))
        for family, word in LIMITED.items()
        for axis in "XYZ"
        for at, end in enumerate(("min", "max"))
        for switch in ("", "Enable")
    }

    def limits_play(self, node: MaNode) -> Dict[str, int]:
        """``{one of LIMITS: what sets it}`` of each of *node* that keys or a rig set, one number
        for two that are set alike (:meth:`worked_out`)."""
        return {name: self.worked_out(*fed) for name, fed in node.sources.items() if name in self.LIMITS}

    def worked_out(self, uid: int, plug: str) -> int:
        """What the *plug* of node *uid* gives, as a number: the same one for two nodes that work it
        out alike, curves or nodes of math of one kind that hold the same numbers and read the same."""
        node, told = self.scene.nodes[uid], self._worked
        if (uid, plug) not in told:
            says: Tuple[Any, ...] = uid, plug
            told[uid, plug] = told.setdefault(says, len(told))  # itself, where it comes to read itself
            if not node.default and not self.scene.is_a(node, "dagNode"):
                held = [(at, repr(value)) for at, value in node.values.items()]
                held += [(at, repr([(first, last, list(words)) for first, last, words in runs])) for at, runs in node.bulk.items()]
                says = node.type, plug, tuple(sorted(held)), tuple(sorted((into, self.worked_out(*fed)) for into, fed in node.sources.items()))
                told[uid, plug] = told.setdefault(says, len(told))
        return told[uid, plug]

    def limits(self, node: MaNode) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """``{channel: (the least, the most)}`` of each of *node*'s own channels a limit in
        force holds now (``translateX``; an angle in radians), ``None`` where that side has none.
        An axis a joint keeps from its IK is held at what it says of its own (:meth:`kept`)."""
        ends = ((plug, self._ends(node, plug)) for plug in self.SIDES)
        return {plug: sides for plug, sides in ends if sides is not None}

    #: ``{a channel limits hold: its least and its most}``.
    SIDES = {f"{family}{axis}": (f"min{word}{axis}Limit", f"max{word}{axis}Limit") for family, word in LIMITED.items() for axis in "XYZ"}
    #: Each of them, and each family of three: what a limit may hold, by its whole name.
    HELD = frozenset((*LIMITED, *SIDES))

    def _ends(self, node: MaNode, plug: str) -> Optional[Tuple[Optional[float], Optional[float]]]:
        """:meth:`limits` of the one channel *plug* of *node*; ``None`` where none holds it. Each is
        worked out by itself: an end may go by a channel of the very node (:meth:`_bare`)."""
        held = self._limits.setdefault(node.id, {})
        if plug not in held:
            sides = None
            if self.scene.is_a(node, "transform"):
                sides = tuple(self.number(node, end) if self.get(node, f"{end}Enable") else None for end in self.SIDES[plug])
                sides = None if sides == (None, None) else sides
                if plug in self.kept(node):
                    own = self.between(float(self.own(node, plug) or 0.0), sides)
                    sides = own, own
            held[plug] = sides
        return held[plug]

    def _inward(self, node: MaNode) -> FrozenSet[int]:
        """The nodes that stand between *node* and its own limits: that follow from it, and an end follows from."""
        held = self._inner.get(node.id)
        if held is None:
            going, behind = [node.sources[end][0] for ends in self.SIDES.values() for side in ends for end in (side, f"{side}Enable") if end in node.sources], set()
            while going:
                uid = going.pop()
                if uid not in behind and uid != node.id:
                    behind.add(uid)
                    going += [by for by, _plug in self.scene.nodes[uid].sources.values()]
            held = self._inner[node.id] = self._reached(node.id) & behind if behind else frozenset()
        return held

    def limits_ever(self, node: MaNode) -> Dict[str, Tuple[Optional[float], Optional[float]]]:
        """:meth:`limits`, and each side that is off now which something puts in force as the scene
        plays (:meth:`limits_play`)."""
        held = dict(self.limits(node))
        for name in self.limits_play(node):
            channel, end, switch = self.LIMITS[name]
            plug = channel[:-2] + channel[-1].upper()
            if switch and held.get(plug, (None, None))[end] is None:
                sides = list(held.get(plug, (None, None)))
                sides[end] = self.number(node, name[: -len("Enable")])
                held[plug] = tuple(sides)
        return held

    #: Whether a solver may turn a joint about an axis, by the channel that turns it so.
    FREE = {f"rotate{axis}": f"jointType{axis}" for axis in "XYZ"}

    def kept(self, node: MaNode) -> Tuple[str, ...]:
        """The channels of :attr:`FREE` the joint *node* keeps from the IK that turns it: the
        solve folds the chain past them as past a limit, and each holds what it says of its own
        (measured in Maya 2025, in a file opened: a handle reads them once)."""
        off = [plug for plug, free in self.FREE.items() if free in node.values and not self.get(node, free)]
        solve = self.ik_of(node) if off else None
        return tuple(off) if solve is not None and solve.kind in solve.KEEPS else ()

    def _limited(self, node: MaNode, plug: str, value: Any) -> Any:
        """*value* of channel *plug*, or the three of a family, as *node*'s limits hold it:
        Maya's channel is never past them, whatever sets it (a key, a wire, a constraint)."""
        if value is None:
            return value
        if plug in self.LIMITED:
            return tuple(self.between(v, self._ends(node, f"{plug}{axis}")) for v, axis in zip(value, "XYZ"))
        return self.between(value, self._ends(node, plug))

    @staticmethod
    def between(value: Any, sides: Optional[Tuple[Optional[float], Optional[float]]]) -> Any:
        """*value* held between *sides*, ``None`` a side with no limit (:meth:`limits`)."""
        if sides is None or value is None:
            return value
        least, most = sides
        value = value if least is None else max(float(value), least)
        return value if most is None else min(float(value), most)

    #: The channels a solve sets.
    POSED = frozenset(f"{family}{axis}" for family in ("rotate", "translate") for axis in "XYZ")

    def _route(self, node: MaNode, plug: str) -> tuple:
        """Where *plug*'s value comes from, which no frame changes: ``(what drives it, the
        plugs of its children, its attribute, whether that is a joint's channel, whether
        the node stands in the scene, the kind of whole number it holds, if one)``."""
        attr = MaText.leaf(plug)
        kind = (self.scene.row(node, attr) or ("", ""))[1]
        route = (self.source(node, plug), self.parts(node, plug), attr, attr in self.POSED, self.scene.is_a(node, "dagNode"), kind if kind in self.COUNTED else "")
        self._routes.setdefault(node.id, {})[plug] = route
        return route

    def parts(self, node: MaNode, plug: str) -> Tuple[str, ...]:
        """The plugs the compound *plug* of *node* is made of; none of a plain one."""
        stem = f"{plug}." if plug.endswith("]") else MaText.stem(plug)
        return tuple(stem + kid for kid in self.scene.children_of(node, MaText.leaf(plug)))

    def _value(self, node: MaNode, plug: str) -> Any:
        routes = self._routes.get(node.id)
        source, kids, attr, channel, in_dag, counted = (routes and routes.get(plug)) or self._route(node, plug)
        if source is not None and channel and self._solving:  # a solve sets a channel a key or a wire holds too
            posed = self._posed(node, plug)
            if posed is not None:
                return posed
        if source is not None:
            value = self.get(*source)
            if value is not None and (plug not in node.values or self._known(*source)):
                if counted and type(value) in (float, int):
                    value = RigExpr.MEANS["round"](value) if value % 1.0 else value
                    value = float(value != 0.0) if counted == "Boolean" else value
                return self._rests(node, plug, value) if self._at_rest(*source) else value
        if kids and (plug not in node.values or source is None and plug in node.sources):  # the last: wired in part too
            value = tuple([self.get(node, kid) for kid in kids])
            return self._rests(node, plug, value) if all([self._at_rest(node, kid) for kid in kids]) else value
        if source is None:
            posed = self._posed(node, plug) if channel and (self._solving or not self._parted(node)) else None
            if posed is not None:
                return posed
            # A dial is never what its node gives, which may go by one through another (:meth:`_closes`).
            made = {} if attr in self.DIALS.get(node.type, ()) else self._made(node)
            if plug in made:
                return made[plug]
            if in_dag:
                stands = self._dag(node, attr, plug)
                if stands is not None:
                    return stands
            if not (channel and node.id in self._solves()):
                # An input: what a node gives (which its compute may not have reached) is none.
                if self._computes.get(node.type) is None or "w" in (self.scene.row(node, attr) or ("", "", "w"))[2]:
                    return self._rests(node, plug, self.stored(node, plug))
        return self.stored(node, plug)

    #: What holds whole numbers: Maya rounds what is wired into one (measured in 2025), a half
    #: away from nothing, so a switch is on from a half on, either side of it.
    COUNTED = frozenset(("Int", "Long", "Short", "Byte", "Char", "enum", "Boolean"))
    NUMBERS = COUNTED | {"Double", "Float", "distance", "angle", "time"}

    def _at_rest(self, node: MaNode, plug: str) -> bool:
        held = self._rest.get(node.id)
        return held is not None and plug in held

    def _rests(self, node: MaNode, plug: str, value: Any) -> Any:
        if not (plug.startswith("translate") and self.LAID in node.sources):  # follows from what the node is laid on
            self._rest.setdefault(node.id, {})[plug] = value
        return value

    def _posed(self, node: MaNode, plug: str) -> Optional[float]:
        """What an IK handle gives a joint's channel, ``None`` where none does. Maya solves it as
        it opens the file, whatever turn the file says the joint was left at."""
        solve = self._solves().get(node.id)
        while solve is not None:
            # Worked out here, a pole's constraint that reads its chain's place would solve it with no
            # pole, and a limit that reads how far the handle is would hold it nowhere.
            if node in solve.joints and plug[:-1] not in solve.gives(node):  # one beneath it still can: a spline's stands the first joint
                solve = solve.beneath.get(node.id)
                continue
            if node not in solve.joints and not solve.snaps:
                return None
            key = (solve.handle.id, "")
            if key in self._busy:
                return None
            if solve.handle.id not in self._solved:
                self._busy[key] = None
                try:
                    self._solved[solve.handle.id] = solve.pose()
                finally:
                    self._busy.pop(key, None)
            if node.id in self._solved[solve.handle.id]:
                return self._solved[solve.handle.id][node.id].get(plug)
            solve = solve.beneath.get(node.id)
        return None

    def _parted(self, node: MaNode) -> bool:
        """Whether *node* is a joint whose IK can give it a part of its solve (``MaIk.in_part``):
        what its channels say is its own, whether or not a key says it."""
        solve = self._solves().get(node.id)
        return solve is not None and node in solve.joints and solve.in_part

    def own(self, node: MaNode, plug: str) -> Any:
        """What *node*'s *plug* holds of its own, no solve counted: what drives it, or what
        the file says (an IK's joint's, its turn ``ikBlend`` mixes the solve with)."""
        source = self.source(node, plug)
        value = self.get(*source) if source is not None else None
        return self.stored(node, plug) if value is None else value

    def ik_of(self, node: MaNode) -> Optional[Any]:
        """The IK (``MaIk``) that turns the joint *node*; ``None`` where none does."""
        return next((solve for solve in (self._solves().get(node.id),) if solve is not None and node in solve.joints), None)

    def solve_of(self, handle: MaNode) -> Optional[Any]:
        """What the IK handle *handle* solves (``MaIk``); ``None`` where that is no chain."""
        return self._solves().get(handle.id)

    def _solves(self) -> Dict[int, Any]:
        """``{joint id: the IK that poses it}``, its end's and its handle's with them."""
        if self._chains is None:
            self._chains = MaIk.chains(self)
            tied: Dict[int, Dict[int, None]] = {}
            solves = list(dict.fromkeys(self._chains.values()))  # one solve, by each of its joints
            for solve in solves:
                solves += [under for under in dict.fromkeys(solve.beneath.values()) if under not in solves]
                members = dict.fromkeys([solve.handle.id, *(joint.id for joint in solve.joints), *([solve.end.id] if solve.end else [])])
                for uid in members:
                    tied.setdefault(uid, {}).update(members)
                for member in (solve.end, solve.handle):
                    if member:
                        self._chains.setdefault(member.id, solve)
            self._tied = {uid: list(held) for uid, held in tied.items()}
        return self._chains

    def _made(self, node: MaNode) -> Dict[str, Any]:
        """``{output plug: value}`` of a node that computes."""
        made = self._done.get(node.id)
        if made is not None:
            return made
        compute, run = self._computing(node), (node.id, "")
        if compute is None:
            return {}
        if run in self._busy:
            self._closes(run)
            return {}
        self._busy[run] = None
        try:
            off = (node.type == "follicle" or self.scene.is_a(node, "constraint")) and not self.lets(node)
            made = self._done[node.id] = {} if off else compute(node) or {}
        finally:
            self._busy.pop(run, None)
        return made

    def _computing(self, node: MaNode) -> Optional[Callable]:
        """What works out what a node of *node*'s type gives; ``None`` where nothing here does."""
        if node.type not in self._computes:
            kinds = reversed(self.scene.types.chain(node.type))
            ruled = self._of_function if node.type in MaFunctions.KINDS else self._of_quaternion if node.type in MaQuaternions.INPUTS else None
            self._computes[node.type] = next((getattr(self, f"_of_{k}") for k in kinds if hasattr(self, f"_of_{k}")), ruled)
        return self._computes[node.type]

    def by_rule(self, node: MaNode) -> bool:
        """Whether each number *node* gives follows from what its rule reads and nothing else
        (:class:`MaFunctions`)."""
        return self._computing(node) == self._of_function

    def computes(self, node: MaNode) -> bool:
        """Whether this reader works out what *node* gives; else its saved value stands. Of the
        nodes of the tree a constraint alone gives what its own channels do not say."""
        made = self._made(node)
        if node.type in self.ON_SHAPE and not made:
            return not self.lets(node)
        return self._computes.get(node.type) is not None or self.scene.is_a(node, "dagNode") and not self.scene.is_a(node, "constraint")

    def works_out(self, node: MaNode, plug: str) -> bool:
        """Whether *plug* is among what this reader works out of *node*, where that is one it
        works anything out of (:meth:`computes`), or is a setting of it: else it holds a bare
        default."""
        made, attr = self._made(node), MaText.leaf(plug)
        if node.type == MaTimeEditor.PLAYS:
            return plug in made
        # A part of it goes on by a capital, or by a bare axis (``output3Dx``).
        if plug in made or any(name.startswith(plug) and (not name[len(plug)].islower() or name[len(plug) :] in ("x", "y", "z")) for name in made):
            return True
        if any(part in made for part in self.scene.children_of(node, attr)):  # ``allCoordinates``, its parts by names of their own
            return True
        if self._measures(node, attr):
            return self._dag(node, attr, plug) is not None
        return not made or self._known(node, plug) or "w" in (self.scene.row(node, attr) or ("", "", ""))[2]

    def makes(self, node: MaNode, plug: str) -> bool:
        """Whether *node* works *plug* out itself, though it may be one that can be set too (a
        ``holdMatrix``'s): any other holds what is set there, or wired in."""
        row = self.scene.row(node, MaText.leaf(plug))
        return plug in self._made(node) or row is not None and "w" not in row[2]

    def _measures(self, node: MaNode, attr: str) -> bool:
        """Whether *attr* is a number a node of the tree tells of itself, which nothing sets
        and no file states: how large it is, how many spans a curve has."""
        row = None if attr in node.added or not self.scene.is_a(node, "dagNode") else self.scene.row(node, attr)
        return row is not None and "w" not in row[2] and row[1].lstrip("23") in self.NUMBERS

    def _known(self, node: MaNode, plug: str) -> bool:
        """Whether *plug*'s value is worked out or stated, and no bare default."""
        return plug in node.values or self.source(node, plug) is not None or plug in self._made(node) or self.scene.is_a(node, "dagNode")

    def shaped(self, node: MaNode, what: str, make: Callable[[], Any]) -> Any:
        """What *make* works out of the shape *node* as it stands now, once for all that ask
        for its *what* at one frame."""
        held = self._held.setdefault(node.id, {})
        if what not in held:
            held[what] = make()
        return held[what]

    def three(self, node: MaNode, plug: str) -> List[float]:
        return [float(v or 0.0) for v in self.get(node, plug) or (0.0, 0.0, 0.0)]

    def number(self, node: MaNode, plug: str, default: float = 0.0) -> float:
        value = self.get(node, plug)
        return default if value is None else float(value)

    def matrix(self, node: MaNode, plug: str) -> Matrix:
        value = self.get(node, plug)
        return value if isinstance(value, list) else MaMatrix.IDENTITY

    def indices(self, node: MaNode, plug: str) -> List[int]:
        """The elements array *plug* holds, a list of the caller's own."""
        key = (node.id, plug)
        if key not in self._at:
            head, found = f"{plug}[", set()
            for held in (node.values, node.sources):
                for name in held:
                    if name.startswith(head):
                        index = name[len(head) : name.index("]", len(head))]
                        if index.isdigit():
                            found.add(int(index))
            for name, runs in node.bulk.items():
                if name.startswith(f"{plug}[*]"):
                    for first, last, _words in runs:
                        found.update(range(first, last + 1))
            self._at[key] = sorted(found)
        return list(self._at[key])

    # ------------------------------------------------------------- transforms
    #: What a transform's own place is made of, and a joint's.
    PLACE = (
        ("translate", "rotate", "scale", "shear", "rotateAxis", "scalePivot", "scalePivotTranslate", "rotatePivot", "rotatePivotTranslate"),
        ("translate", "rotate", "scale", "shear", "rotateAxis", "jointOrient", "inverseScale"),
    )  # fmt: skip

    def jointed(self, joint: MaNode, turn: Sequence[float], move: Sequence[float], size: Optional[Sequence[float]] = None) -> List[float]:
        """The own matrix of *joint* turned by *turn* (its ``rotate``, as a matrix) at *move*,
        *size* in place of its ``scale``."""
        steps = [
            MaMatrix.scaling(self.three(joint, "scale") if size is None else size), MaMatrix.shearing(self.three(joint, "shear")),
            MaMatrix.rotation(self.three(joint, "rotateAxis")), turn, MaMatrix.rotation(self.three(joint, "jointOrient")),
        ]  # fmt: skip
        if self.get(joint, "segmentScaleCompensate"):
            steps.append(MaMatrix.scaling(self.three(joint, "inverseScale"), back=True))
        return MaMatrix.product(*steps, MaMatrix.translation(move))

    def local(self, node: MaNode, given: Optional[Mapping[str, Sequence[float]]] = None) -> Matrix:
        """``matrix``: a transform's own place, its ``offsetParentMatrix`` apart; with
        *given* in place of what it holds of ``translate``, ``rotate`` and ``scale``."""
        if not self.scene.is_a(node, "transform"):
            return list(MaMatrix.IDENTITY)
        move, angles, size = ((given or {}).get(what) or self.three(node, what) for what in ("translate", "rotate", "scale"))
        turn = MaMatrix.rotation(angles, int(self.number(node, "rotateOrder")))
        if self.scene.is_a(node, "joint"):
            return self.jointed(node, turn, move, size)
        scale, shear = MaMatrix.scaling(size), MaMatrix.shearing(self.three(node, "shear"))
        axis = MaMatrix.rotation(self.three(node, "rotateAxis"))
        scale_pivot, pivot = self.three(node, "scalePivot"), self.three(node, "rotatePivot")
        # A transform whose type holds a joint orient (HumanIK's effector) turns by it after its
        # own turn, about its pivot (measured in Maya 2025).
        oriented = [MaMatrix.rotation(self.three(node, "jointOrient"))] if self.oriented(node) else []
        return MaMatrix.product(
            MaMatrix.translation([-v for v in scale_pivot]), scale, shear,
            MaMatrix.translation([a + b - c for a, b, c in zip(scale_pivot, self.three(node, "scalePivotTranslate"), pivot)]), axis, turn, *oriented,
            MaMatrix.translation([a + b + c for a, b, c in zip(pivot, self.three(node, "rotatePivotTranslate"), move)]),
        )  # fmt: skip

    def keyed(self, node: MaNode, plug: str) -> Optional[MaNode]:
        """The key curve that alone sets *plug* as the scene plays, with keys on it: none that
        something but the clock tells the time (a time warp, a driven key)."""
        fed = self.driver(node, plug)
        alone = fed is not None and fed[2] == 1.0 and self.in_time(fed[0]) and bool(self.curve(fed[0]).xs)
        return fed[0] if alone else None

    def in_time(self, node: MaNode) -> bool:
        """Whether *node* is a key curve that plays by the scene's own clock."""
        fed = self.source(node, "input") if node.is_time_curve else None
        return node.is_time_curve and (fed is None or fed[0].type == "time")

    @property
    def keyed_range(self) -> Optional[Tuple[float, float]]:
        """The first and the last frame something is keyed at that plays by the scene's own clock,
        a clip of its Time Editor with it; ``None`` where nothing is. A curve waits that feeds
        nothing, or the editor's bin alone, and one a Time Warp plays is where the warp's own keys are."""
        if self._keyed_range is None:

            def plays(node: MaNode) -> bool:
                return node is self.warp or any(self.scene.nodes[uid].type != MaTimeEditor.WAITS for uid, _into in node.outs.get("output", ()))

            playing = [self.curve(node).xs for node in self.scene.nodes.values() if self.in_time(node) and plays(node) and not self.warped(node)]
            clips = self.editor.moves()  # a frame wider at each end
            ends = [float(at) * self.fps for times in playing if len(times) for at in (times[0], times[-1])] + ([clips[1], clips[-2]] if len(clips) > 1 else [])
            self._keyed_range = [min(ends), max(ends)] if ends else []
        return tuple(self._keyed_range) or None

    def plays_quaternion(self, node: MaNode) -> bool:
        """Whether *node*'s own keys turn it as one quaternion (``MaTurns``), and nothing needs
        its angles: Maya reads those keys as XYZ, so on a node of another order they make no
        such turn, and a rig may set, read or limit one angle by itself (:meth:`spells`)."""
        curve, source = self.keyed(*(self.mixed(node, "rotateX") or (node, "rotateX"))), self.source(node, "rotateX")
        curves = self.editor.curves((node.id, "rotateX")) if source is not None and source[0].type == MaTimeEditor.PLAYS else [curve]
        if None in curves or not curves or int(self.number(node, "rotateOrder")):
            return False
        turns = list(map(self.curve, curves))
        if not all(isinstance(turn, MaTurnCurve) and all(own.xs for own in turn.turns.curves) for turn in turns):
            return False
        return not self.spells(node)

    #: What places a node whole, beside a constraint: no source of one channel of its own.
    PLACERS = ("pairBlend", "motionPath", "decomposeMatrix", "HIKState2SK")

    def slides(self, node: MaNode) -> bool:
        """Whether something plays *node*'s own translate, a channel at a time: a curve or a
        wire, and not what places it whole (a constraint, a mix with one, :attr:`PLACERS`);
        or reads one of its channels by itself (:meth:`_reads_one`), or limits one."""
        sources = [self.source(node, f"translate{axis}") for axis in "XYZ"]
        plays = (held[0] for axis, held in zip("XYZ", sources) if held is not None and not self.holds(node, f"translate{axis}"))
        return self._limits_one(node, "translate") or self._reads_one(node, "translate") or any(one.type not in self.PLACERS and not self.scene.is_a(one, "constraint") for one in plays)

    def _reads_one(self, node: MaNode, what: str) -> bool:
        """Whether something reads one channel of *node*'s *what* by itself, but what reads it
        whole (a constraint, :attr:`WHOLE_READERS`)."""
        ends = [self.scene.nodes[uid] for axis in "XYZ" for uid, _into in node.outs.get(f"{what}{axis}", ())]
        return any(end.type not in self.WHOLE_READERS and not self.scene.is_a(end, "constraint") for end in ends)

    def _limits_one(self, node: MaNode, what: str) -> bool:
        return any(plug.startswith(what) for plug in self.limits(node))

    #: What reads a node's place or turn whole, a channel at a time, beside a constraint.
    WHOLE_READERS = ("ikEffector", "pairBlend", "composeMatrix", MaTimeEditor.GIVES, MaTimeEditor.PLAYS)

    def spells(self, node: MaNode) -> bool:
        """Whether a rig sets or reads one angle of *node*'s own turn by itself (a wire to or
        from its ``rotateY``), or limits one: what plays it must then hold each apart, as Maya does.
        A key alone does not, nor what turns or reads it whole (a constraint, a mix with one,
        :attr:`PLACERS`, :attr:`WHOLE_READERS`); and one of those turning it rules it out, unless
        it leaves the node an angle, as a constraint that skips one does."""
        wired, whole = False, 0
        for axis in "XYZ":
            held = self.source(node, f"rotate{axis}")
            if held is None or self.is_motion(held[0].type):
                continue
            if held[0].type in self.PLACERS or self.scene.is_a(held[0], "constraint"):
                whole += 1
            wired = True
        if whole:
            return whole < 3
        return wired or self._limits_one(node, "rotate") or self._reads_one(node, "rotate")

    #: What a writer gives the one key that holds a joint's own turn where an IK takes a part
    #: of it, or the place of a node laid on a surface that moves (``MaRigBuilder._hold``):
    #: Maya turns a channel nothing sets by the whole solve, and looks for the surface from
    #: where it last left one, so the node wanders (measured in Maya 2025).
    #: The key says a value the node rests at, and no motion (:meth:`holds`).
    HOLDS = "holdsTurn"
    #: What a writer gives a joint whose one rest it split between a rotate axis and an orient
    #: (``MaRigBuilder.again``): a bone holds the two as one (:meth:`whole`).
    WHOLE = "restsWhole"
    #: What a writer says on each curve of a turn it told of such a joint's axes: those of its rest
    #: as one that are keyed, by their letters. The rest follow, and are no keys while they hold (:meth:`as_keyed`).
    KEYED_AXES = "keyedAxes"
    #: What a writer gives the expression that works out constraints of another app that Maya
    #: has none of (``MaRigBuilder._build_stack``), or the ``network`` node that keeps those
    #: that move nothing (``_build_idle``): each, by that app's own words, as JSON. And what it
    #: gives a transform whose own limits that app holds as constraints: all of them but the numbers.
    STACK = "constraintStack"
    #: What it gives the product that moves a node so: the still frame the node's own channels
    #: count from beneath, 16 numbers its offset parent matrix held (:meth:`counts_from`).
    STACK_FRAME = "constraintFrame"
    #: What such a ``network`` node is linked to: the node they are on, and each they read.
    KEPT_ON, KEPT_READS = "constraintOwner", "constraintTargets"

    def constraints_of(self, node: MaNode) -> Optional[List[Dict[str, Any]]]:
        """The constraints of another app's *node* keeps (:attr:`STACK`), which may be none
        (it says how much a bone takes of its parent); ``None`` where it keeps none, or was
        given anything else by that name."""
        said = self.get(node, self.STACK) if self.STACK in node.added else None
        try:
            held = json.loads(said) if isinstance(said, str) else None
        except ValueError:
            return None
        return held if isinstance(held, list) and all(isinstance(one, dict) and one.get("type") for one in held) else None

    @staticmethod
    def strength_of(constraint: Mapping[str, Any], index: int) -> str:
        """What a node that keeps constraints (:attr:`STACK`) calls the number that says how
        strongly the one at *index*, *constraint*, acts: as Maya calls a constraint's weight."""
        return f"{MaEval._kept_as(constraint)}W{index}"

    @staticmethod
    def _kept_as(constraint: Mapping[str, Any]) -> str:
        """What an attribute is called that holds a number of *constraint*, before which it is: its
        name, in letters every code page has."""
        said = re.sub(r"\W", "_", str(constraint.get("name") or constraint["type"]), flags=re.ASCII)
        return said if said[:1].isalpha() else f"c{said}"

    @classmethod
    def numbers_kept(cls, constraints: Sequence[Mapping[str, Any]]) -> Dict[str, Tuple[str, str]]:
        """``{role of its source: (what a node that keeps *constraints* calls it, the graph's own word for it)}`` of each
        number of them a source says: how strongly each acts (:meth:`strength_of`), then each setting
        (``RigGraph.settings_said``)."""
        out = {f"I{k}": (cls.strength_of(one, k), f"w{k}") for k, one in enumerate(constraints)}
        for one in constraints:
            for name, at, role in RigGraph.settings_said(one):
                word = f"{name}{'' if at is None else at}_{role[1:]}"
                out[role] = f"{cls._kept_as(one)}_{word}", word
        return out

    #: What a writer gives an aim constraint whose source says which way its up turns where it
    #: aims along its own world up (three numbers, a direction of the world): Maya, which has
    #: no way there to turn it, takes the least turn from what its node hangs under.
    ALIGNED = "alignedUp"

    def stacked(self, node: MaNode) -> Optional[MaNode]:
        """The node that moves the transform *node* from where its own channels stand it, by
        its offset parent matrix; ``None`` where none does."""
        fed = self.source(node, "offsetParentMatrix")
        return None if fed is None else fed[0]

    def counts_from(self, node: MaNode) -> Optional[Matrix]:
        """The still frame the own channels of a :meth:`stacked` *node* count from, as what
        moves it says (:attr:`STACK_FRAME`); ``None`` for none."""
        fed = self.stacked(node)
        said = self.scene.array_of(fed, self.STACK_FRAME) if fed is not None and self.STACK_FRAME in fed.added else None
        return list(map(float, said)) if said is not None and len(said) == 16 else None

    def holds(self, node: MaNode, plug: str) -> bool:
        """Whether what sets *plug* is the one key a writer holds it by (:attr:`HOLDS`): keyed
        since, it is a motion as any other."""
        curve = self.keyed(node, plug)
        return curve is not None and self.HOLDS in curve.added and len(self.curve(curve).xs) == 1

    def whole(self, joint: MaNode) -> Optional[Matrix]:
        """The rotate axis of *joint* where the joint rests at that and its orient as one
        (:attr:`WHOLE`); ``None`` for any other, and for one more than its own keys turn (a
        wire, a layer): its channels are about the axes between the two, as those of
        its keys are (:meth:`whole_curves`)."""
        return MaMatrix.rotation(self.three(joint, "rotateAxis")) if self.WHOLE in joint.added and not self.unlike(joint) else None

    def unlike(self, joint: MaNode) -> str:
        """What turns *joint* as no keys of a turn told in other axes do, in a word or two; "" for nothing."""
        fed = [(plug, self.keyed(joint, plug)) for plug in ("rotateX", "rotateY", "rotateZ") if self.source(joint, plug)]
        if any(keys is None for _plug, keys in fed):
            return "more than its own keys"
        past = {(curve.infinity, curve.xs[0], curve.xs[-1]) for curve in (self.curve(keys) for _plug, keys in fed) if len(curve.xs) > 1}
        if any(any(ends) for ends, *_span in past) and (len(past) > 1 or not set(next(iter(past))[0]) <= {0, 3, 5}):
            return "keys that go on past their ends apart"
        return ""

    def whole_curves(self, joint: MaNode) -> List[KeyCurve]:
        """How its own keys turn *joint*, which rests as one (:meth:`whole`), from that rest:
        X, Y and Z in degrees, on frames, at those keys and at as few more as that takes
        (``TurnFit``); ``None`` for one that is none of its keys (:attr:`KEYED_AXES`). Nothing
        of any other joint, or where all that is keyed is held."""
        axis, plugs = self.whole(joint), ("rotateX", "rotateY", "rotateZ")
        moves = axis is not None and any(self.source(joint, plug) and not self.holds(joint, plug) for plug in plugs)
        return self.as_keyed(self.turned_curves(joint, axis), (self.keyed(joint, plug) for plug in plugs)) if moves else []

    def as_keyed(self, turned: Sequence[KeyCurve], held: Iterable[Any]) -> List[Optional[KeyCurve]]:
        """*turned*, X, Y and Z of a turn as :meth:`turned_curves` tells it of a rest as one, with ``None``
        for each that the key curves among *held*, which play it, say is not keyed (:attr:`KEYED_AXES`),
        while it holds."""
        said = next((str(node.values.get(self.KEYED_AXES)) for node in held if isinstance(node, MaNode) and self.KEYED_AXES in node.added), "XYZ")
        return [
            curve if letter in said or max(values) - min(values) > 1e-4 else None
            for letter, curve in zip("XYZ", turned)
            for values in [[key.value for key in curve.keys]]
        ]

    def turned_curves(self, joint: MaNode, axis: Matrix, curves: Optional[Mapping[str, KeyCurve]] = None, way: int = 0, stands: Optional[Sequence[float]] = None) -> List[KeyCurve]:
        """The curves of the turn *curves* give *joint*, ``{plug: degrees on frames}``, its own
        keys' by default, as its axes turned by *axis* before them have it: X, Y and Z, one that
        *curves* leaves out holding what the joint does, or, of curves told of other axes than its
        own, what it *stands* at (radians) in those. *way*: the ``rotationInterpolation``
        they play together by, which plays the turn so whatever axes it is told in."""
        import numpy as np

        degrees, order, plugs = math.degrees(1.0), int(self.number(joint, "rotateOrder")), ("rotateX", "rotateY", "rotateZ")
        if curves is None:
            curves = {plug: self.key_curve(keys, self.fps, degrees) for plug in plugs for keys in [self.keyed(joint, plug)] if keys is not None}
        stands = [float(self.own(joint, plug) or 0.0) for plug in plugs] if stands is None else stands
        held = [curves.get(plug) or KeyCurve([CurveKey(0.0, value * degrees)]) for plug, value in zip(plugs, stands)]
        moving = [curve for curve in curves.values() if len(curve.keys) > 1] or list(curves.values())
        turn, keys = np.array([MaMatrix.quaternion(axis)], "f8"), TurnFit.keys_of(moving)
        angles = lambda at: np.radians(np.stack([curve.values_at(at) for curve in held], -1))  # noqa: E731
        times = [time for time, _kind in keys]
        plays = MaTurns.of(times, angles(times), [kind for _time, kind in keys]).turns if way else lambda at: TurnFit.of_angles(angles(at), order)
        fit = TurnFit(plays, keys, order=0 if way else order).past((TurnFit.back(turn), turn))
        first = MaMatrix.product(axis, MaMatrix.rotation(angles(times[:1])[0].tolist(), order), MaMatrix.inverse(axis))
        ends = moving[0].pre_infinity, moving[0].post_infinity
        told = way and fit.own()
        return [curve.with_infinity(*ends) for curve in (told[1] if told else fit.angles(near=np.degrees(MaMatrix.euler(first, order))))]

    def turns_kept(self, rows: Iterable[Mapping[str, Any]]) -> Iterator[Tuple[MaNode, Matrix, Dict[str, Mapping[str, Any]]]]:
        """``(joint, the rotate axis it rests at, {plug: its row})`` of each turn among *rows*, keys
        that play nothing (``MaClip.curves``), of a joint that rests as one (:meth:`whole`)."""
        found: Dict[int, Dict[str, Mapping[str, Any]]] = {}
        for row in rows:
            if row["plug"] in ("rotateX", "rotateY", "rotateZ") and "plays" not in row and self.WHOLE in row["node"].added:
                found.setdefault(row["node"].id, {})[row["plug"]] = row
        for held in found.values():
            joint = next(iter(held.values()))["node"]
            axis = self.whole(joint)
            if axis is not None:
                yield joint, axis, held

    def turned_whole(self, joint: MaNode, angles: Sequence[float]) -> List[float]:
        """*angles* (radians) of *joint*, whose channels turn it between its rotate axis and its
        orient, from its rest as one (:meth:`whole`): themselves where it has none such."""
        axis = self.whole(joint)
        if axis is None:
            return list(angles)
        order = int(self.number(joint, "rotateOrder"))
        return MaMatrix.euler(MaMatrix.product(axis, MaMatrix.rotation(angles, order), MaMatrix.inverse(axis)), order)

    def given(self, node: MaNode) -> Dict[str, Any]:
        """The rows (``MaText``'s) of what *node* was given: each attribute added to it,
        and of a transform or joint of another type, each its type holds beyond theirs
        (``MaNodeTypes.own``: a HumanIK effector's reach) that the file sets or keys, but
        what places it; and each setting of Maya's own (:meth:`settings`). None that
        something else says (:meth:`_said_elsewhere`). What lands as a node's own property,
        with its keys, wherever the file is read."""
        rows = {**node.added, **self.settings(node)}
        for name in self.MIXES.values():  # how much of a constraint it takes: the constraint's to say
            if name in rows and any(self.scene.nodes[uid].type == "pairBlend" for uid, _into in node.outs.get(name, ())):
                del rows[name]
        placing = {name for names in self.PLACE for name in names}
        own, elsewhere = MaNodeTypes.get().own(node.type), self._said_elsewhere(node)
        for name, row in own.items():
            parts = (name, *(kid for kid, kid_row in own.items() if kid_row[3] == name))
            given = any(part in node.values and part not in elsewhere or self.keyed(node, part) is not None for part in parts)
            if given and "w" in row[2] and name not in placing and (row[3] or "") not in placing:
                rows.setdefault(name, row)
        return rows

    #: What of a node a conversion states by other means, or Maya keeps of its own accord: no
    #: setting (:meth:`settings`). A shape's outline is its geometry, a camera's lens its lens.
    STATED = frozenset(
        (
            *PLACE[0], *PLACE[1], "rotateOrder", "visibility", "inheritsTransform", "offsetParentMatrix", "rotateQuaternion",
            "segmentScaleCompensate", "radius", "intermediateObject", "identification", "geometry",
            "caching", "frozen", "nodeState", "blackBox", "showManipDefault", "jointOrientType", "layerRenderable", "layerOverrideColor",
            "tweak", "relativeTweak", "uvPivot", "uvPivotX", "uvPivotY", "currentUVSet", "currentColorSet", "displayColors", "displayColorChannel",
            "vertexColorSource", "normalType", "vertexNormalMethod", "smoothShading", "userTrg", "tweakSize", "localPosition", "localScale", "aiTranslator",
            "aiRenderCurve", "aiCurveWidth", "aiCurveShader", "aiUserOptions",
            "renderable", "cameraAperture", "horizontalFilmAperture", "verticalFilmAperture", "filmOffset", "horizontalFilmOffset",
            "verticalFilmOffset", "focalLength", "nearClipPlane", "farClipPlane", "fStop", "focusDistance", "depthOfField", "orthographic",
            "orthographicWidth", "imageName", "depthName", "maskName", "homeCommand",
            # what a clip of the Time Editor holds (``MaClips``)
            "message", "animation", "source", "sourceValue", "sourcePath", "target", "start", "duration", "initialClipStart", "initialClipDuration",
            "initialClipAbsoluteDuration", "rosters", "blendShapeSource", "isHistoricallyInteresting", "binMembership",
        )
    )  # fmt: skip
    #: What Maya sets of a shape it makes, beside what its type declares.
    MADE = {"visibleInReflections": True, "visibleInRefractions": True}
    #: The values of a setting that a conversion states by other means: a camera's fit to one
    #: side of its film (*Fill* and *Overscan* choose one by the image's shape).
    NATIVE = {"filmFit": (1, 2)}
    #: What sets how its members draw, for them.
    LAYERS = frozenset(("displayLayer", "renderLayer"))
    #: The transforms a rig's record says whole, what is wired into them with it: an IK (its
    #: pole, its twist, how much of it is taken), a constraint (its weights).
    RECORDED = ("constraint", "ikHandle", "ikEffector")
    #: HumanIK's nodes: each is of one character's network, which is read and stated whole.
    HUMAN_IK = (
        "HIKState2SK", "HIKState2FK", "HIKState2Effector", "HIKSolverNode", "HIKEffector2State", "HIKFK2State",
        "HIKPinning2State", "HIKProperty2State", "HIKEffectorFromCharacter", "HIKCharacterNode", "HIKControlSetNode",
        "keyingGroup",  # its controls' keying groups, which its record holds; one of no character's moves nothing
    )  # fmt: skip
    #: A limit, or one of its axes, and the switch that puts it in force.
    LIMIT = re.compile(r"(?P<end>m(?:in|ax)(?:Trans|Rot|Scale))[XYZ]?Limit(?P<switch>Enable)?$")

    def settings(self, node: MaNode) -> Dict[str, Any]:
        """The rows of what the file sets of *node*'s own attributes, a transform's, a
        joint's or a shape's, that no other app has a word for: a control's color, a limit, a
        renderer's say of a mesh. By its type's declaration, whatever Maya or a plug-in
        declares (``MaNodeTypes``): each a person sets, that holds other than Maya makes it
        with (:attr:`MADE`), but what a conversion states by other means (:attr:`STATED`)
        and a limit that is off. One a rig works out is told too, with what it holds now, where
        the rig's records say the rest of it by its name (:meth:`crosses`)."""
        rows, out = self.scene.types.rows(node.type), {}
        elsewhere = self._said_elsewhere(node)
        for name in (*node.values, *node.sources):
            if name not in rows or name in elsewhere:
                continue
            row = rows[name]
            while (rows.get(row[3]) or (None, None))[1] in MaText.VECTORS:
                name, row = row[3], rows[row[3]]  # one number of a vector: the vector
            if name in out or name in node.added or not self.settable(name, row):
                continue
            moves = any(part in node.sources for part in (name, *self.scene.children_of(node, name)))  # whatever it holds now
            if not moves and (self._as_made(self.get(node, name), self.MADE.get(name, row[4])) or self.get(node, name) in self.NATIVE.get(name, ())):
                continue
            limit = self.LIMIT.match(name)
            if limit and not limit["switch"] and not any(self.get(node, f"{limit['end']}{axis}LimitEnable") for axis in "XYZ"):
                continue
            out[name] = row
        return out

    def _said_elsewhere(self, node: MaNode) -> Set[str]:
        """The attributes of *node*'s own type that are wired and no value of its: neither
        keyed, nor said by a rig by name (:meth:`crosses`). What sets one says it: its IK's
        or its constraint's record, a layer, a character; or it is a limit a rig works out."""
        rows = self.scene.types.rows(node.type)
        return {name for name in node.sources if name in rows and self.keyed(node, name) is None and not self.crosses(node, name)}

    def is_setting(self, node: MaNode, name: str) -> bool:
        """Whether the type of *node* has a setting called *name* that a person sets
        (:meth:`settings`): one another app holds by that name is that setting."""
        row = self.scene.types.rows(node.type).get(name)
        return row is not None and self.settable(name, row)

    @classmethod
    def settable(cls, name: str, row: Sequence[Any]) -> bool:
        """Whether the attribute *name* of *row*, one its node's type declares, is of a kind a
        person sets, and none a conversion states by other means (:attr:`STATED`)."""
        plain = row[1] not in ("message", "compound", "matrix") and (row[1][:2] != "t:" or row[1] == "t:String")
        return name not in cls.STATED and "w" in row[2] and not {"a", "h", "n"} & set(row[2]) and plain

    def set_apart(self, node: MaNode, plug: str) -> bool:
        """Whether what sets *plug* is said by itself, so it is no value of the node's and no
        rig's: a layer the node is in, or its HumanIK character (which turns the aligned pose
        of its controls on)."""
        source = self.source(node, plug)
        return source is not None and (source[0].type in self.LAYERS or source[0].type in self.HUMAN_IK)

    def crosses(self, node: MaNode, plug: str) -> bool:
        """Whether a rig that works out *plug*, one number of *node*, or reads it, says so by
        its name in another app: an attribute added to the node, or a setting only Maya has
        (:meth:`settings`), but a limit, which another app's own holds, and what a record of
        its own says (:attr:`RECORDED`, :meth:`set_apart`)."""
        row = self.scene.row(node, plug)
        if row is None or row[1] in ("message", "compound", "matrix", *MaText.VECTORS) or row[1][:2] == "t:":
            return False
        if self.set_apart(node, plug) or any(self.scene.is_a(node, kind) for kind in self.RECORDED):
            return False
        whole = self.scene.row(node, row[3]) if row[3] else None
        if whole is not None and whole[1] not in MaText.VECTORS:
            whole = None
        name = row[3] if whole is not None else plug
        return plug in node.added or self.settable(name, whole or row) and not self.LIMIT.match(name)

    @classmethod
    def _as_made(cls, held: Any, made: Any) -> bool:
        """Whether *held* is nothing, or what a node is *made* with to a rounding (Maya writes
        the joints of a handle the turn it found them at, a hair from none)."""
        if isinstance(held, (list, tuple)) and isinstance(made, (list, tuple)) and len(held) == len(made):
            return all(cls._as_made(a, b) for a, b in zip(held, made))
        if isinstance(held, float) and isinstance(made, (int, float)):
            return math.isclose(held, made, rel_tol=1e-6, abs_tol=1e-6)
        return held is None or held == "" or held == made

    def oriented(self, node: MaNode) -> bool:
        """Whether *node* is a transform other than a joint whose type holds a joint orient
        (``MaNodeTypes``: HumanIK's effector), which Maya composes after its turn."""
        return not self.scene.is_a(node, "joint") and MaNodeTypes.get().oriented(node.type)

    #: How deep a chain, of the tree or of wires, may be and be climbed by recursion.
    DEEP = 100

    def _place(self, node: MaNode, which: Optional[int]) -> int:
        """Which of its places *node* is told at: *which*, else the one it is read at (``MaNode.way``), its first as a rule."""
        return which if which is not None else self.scene.chains(node.id).index(list(node.way)) if node.way else 0

    def world(self, node: MaNode, which: Optional[int] = None) -> Matrix:
        """``worldMatrix[which]``, one element an instance: by default of the place *node* is read at."""
        which = self._place(node, which)
        held, key = self._held.setdefault(node.id, {}), f"worldMatrix[{which}]"
        if key not in held:
            if len(self.scene.chains(node.id)[0]) > self.DEEP:
                self._stand(node, which)
            above = self.under(node, which)
            held[key] = MaMatrix.mul(self.matrix(node, "matrix"), above) if self.scene.is_a(node, "transform") else above
        return held[key]

    def _stand(self, node: MaNode, which: int) -> None:
        """Work out where what *node* hangs under stands, from the top down."""
        chains, wait = self.scene.chains(node.id), []
        chain, at = chains[which] if which < len(chains) else chains[0], node
        for depth in range(len(chain) - 1, 0, -1):
            if self.scene.is_a(at, "transform") and not self.get(at, "inheritsTransform"):
                break
            at = self.scene.nodes[chain[depth - 1]]
            way = self.scene.chains(at.id).index(chain[:depth])
            if f"worldMatrix[{way}]" in self._held.get(at.id, ()):
                break
            wait.append((at, way))
        for at, way in reversed(wait):
            self.world(at, way)

    def under(self, node: MaNode, which: Optional[int] = None) -> Matrix:
        """``parentMatrix[which]``: the frame *node*'s own channels count from, what it hangs
        under with its offset parent matrix before it."""
        above = self.above(node, which)
        if not self.scene.is_a(node, "transform"):
            return above
        if self._solving or self.stacked(node) is None:
            return MaMatrix.mul(self.matrix(node, "offsetParentMatrix"), above)
        beneath = self.counts_from(node)  # by its own channels alone (:meth:`unsolved`)
        return above if beneath is None else MaMatrix.mul(beneath, above)

    def above(self, node: MaNode, which: Optional[int] = None) -> Matrix:
        """The world of what *node* hangs under, on its path *which*."""
        if not node.parents or (self.scene.is_a(node, "transform") and not self.get(node, "inheritsTransform")):
            return list(MaMatrix.IDENTITY)
        chains, which = self.scene.chains(node.id), self._place(node, which)
        chain = chains[which] if which < len(chains) else chains[0]
        parent = self.scene.nodes[chain[-2]]
        return self.world(parent, self.scene.chains(parent.id).index(chain[:-1]))

    def past_groups(self, node: MaNode) -> Matrix:
        """What takes what *node* hangs in to the axes of the joint over it: each group between the
        two, which no solve of a chain turns."""
        held: List[Matrix] = []
        while node.parents and not self.scene.is_a(node := self.scene.nodes[node.parents[0]], "joint"):
            held += [self.local(node), self.matrix(node, "offsetParentMatrix")]
        return MaMatrix.product(*held)

    def bone_to(self, node: MaNode) -> List[float]:
        """Where *node* stands in the axes of the joint over it (:meth:`past_groups`): where the bone
        between two joints of a chain ends."""
        return list(MaMatrix.point(self.three(node, "translate"), self.past_groups(node)))

    def _dag(self, node: MaNode, attr: str, plug: str) -> Any:
        which = int(plug.rpartition("[")[2][:-1]) if plug.endswith("]") else 0
        if attr in ("matrix", "xformMatrix"):
            place = self.local(node)
            still = all([self._at_rest(node, made_of) for made_of in self.PLACE[self.scene.is_a(node, "joint")]])
            return self._rests(node, plug, place) if still else place
        if attr == "inverseMatrix":
            return MaMatrix.inverse(self.local(node))
        if attr == "worldMatrix":
            return self.world(node, which)
        if attr == "worldInverseMatrix":
            return MaMatrix.inverse(self.world(node, which))
        if attr == "parentMatrix":
            return self.under(node, which)
        if attr == "parentInverseMatrix":
            return MaMatrix.inverse(self.under(node, which))
        if attr.startswith("worldPosition") and node.type == "locator":
            at = MaMatrix.point(self.three(node, "localPosition"), self.world(node))
            return at[self.AXES.index(attr[-1])] if attr[-1] in self.AXES else at
        if attr.startswith("transMinusRotatePivot"):  # a path's wires hang a node on it by its pivot
            back = [-v for v in self._summed(node, "rotatePivot", "rotatePivotTranslate")]
            return back[self.AXES.index(attr[-1])] if attr[-1] in self.AXES else back
        if attr in ("minValue", "maxValue", "spans", "degree", "form") and self.scene.is_a(node, "nurbsCurve"):
            return self._curve_number(node, attr)
        return None

    def _curve_number(self, node: MaNode, attr: str) -> Optional[float]:
        """What a curve tells of itself: its parameter's ends, its spans, degree and form."""
        curve = MaCurveShape.of(self, node)
        if curve is None:
            return None
        ends = dict(zip(("minValue", "maxValue"), curve.domain))
        return ends[attr] if attr in ends else getattr(curve, attr)

    # ------------------------------------------------------------ constraints
    def _targets(self, node: MaNode) -> List[Tuple[float, str]]:
        """``[(its share, "target[i].")]``, the weightless left out."""
        held = [(self.number(node, f"target[{i}].targetWeight", 1.0), f"target[{i}].") for i in self.indices(node, "target")]
        held = [(weight, at) for weight, at in held if weight]
        total = sum(weight for weight, _at in held) or 1.0
        return [(weight / total, at) for weight, at in held]

    def _spread(self, name: str, values: Sequence[float]) -> Dict[str, float]:
        return {f"{name}{axis}": v for axis, v in zip(self.AXES, values)}

    def _summed(self, node: MaNode, *plugs: str) -> List[float]:
        return [sum(v) for v in zip(*(self.three(node, plug) for plug in plugs))]

    def _target_point(self, node: MaNode, targets) -> List[float]:
        """Where the weighted targets' rotate pivots stand in the world."""
        place = [0.0, 0.0, 0.0]
        for share, at in targets:
            moved = self._summed(node, f"{at}targetTranslate", f"{at}targetRotatePivot", f"{at}targetRotateTranslate")
            point = MaMatrix.point(moved, self.matrix(node, f"{at}targetParentMatrix"))
            place = [a + share * b for a, b in zip(place, point)]
        return place

    # Maya works a constraint's turn out in what the constrained node hangs in, never in the world:
    # the two are one only where that is evenly sized (each law here measured in Maya 2025 over
    # hundreds of setups, under uneven, mirrored and joint parents; ``fixtures/ma_constraint_frames``).

    def _hangs(self, node: MaNode) -> Matrix:
        """What takes a world frame into what the constrained *node* hangs in: its parent's
        inverse, a joint's less the size its own ``inverseScale`` takes off."""
        above = self.matrix(node, "constraintParentInverseMatrix")
        return MaMatrix.mul(above, MaMatrix.scaling(self.three(node, "inverseScale"))) if self.source(node, "inverseScale") else above

    def _own_turn(self, node: MaNode, at: str) -> Matrix:
        """The turn of the target *at* by its own channels, a joint's orient with them."""
        return MaMatrix.mul(
            MaMatrix.rotation(self.three(node, f"{at}targetRotate"), int(self.number(node, f"{at}targetRotateOrder"))),
            MaMatrix.rotation(self.three(node, f"{at}targetJointOrient")),
        )

    def _over_target(self, node: MaNode, at: str) -> Matrix:
        """The turn of what the target *at* hangs in, as what the constrained node hangs in
        sees it: the turn alone of the frame between the two, not of either in the world.
        Whether that is a mirror Maya asks before it takes a joint's ``inverseScale`` off."""
        turn = MaMatrix.parts(MaMatrix.mul(self.matrix(node, f"{at}targetParentMatrix"), self._hangs(node)))[2]
        turned_over = self.source(node, "inverseScale") and math.prod(self.three(node, "inverseScale")) < 0.0
        return MaMatrix.mul(MaMatrix.scaling((-1.0, -1.0, 1.0)), turn) if turned_over else turn

    def keeps_scale(self, node: MaNode) -> bool:
        """Whether a joint takes none of its parent's own scale (*Segment Scale Compensate*)."""
        wired = "inverseScale" in node.sources or any(f"inverseScale{a}" in node.sources for a in self.AXES)
        return self.scene.is_a(node, "joint") and wired and bool(self.get(node, "segmentScaleCompensate"))

    def keeps_whole(self, node: MaNode) -> bool:
        """Whether that is all the size its parent stands at, which a matrix says
        (``MaRigBuilder._size_aside``), and no ``scale`` of a node."""
        held = self.keeps_scale(node) and self.source(node, "inverseScale")
        return bool(held) and held[0].type == "decomposeMatrix"

    def target_turn(self, node: MaNode, at: str) -> Matrix:
        """The turn of the target *at* in what the constrained node hangs in."""
        return MaMatrix.mul(self._own_turn(node, at), self._over_target(node, at))

    def _inside(self, node: MaNode, place: Sequence[float]) -> List[float]:
        """World point *place* as the constrained node's translate."""
        pivot = self._summed(node, "constraintRotatePivot", "constraintRotateTranslate")
        return [a - b for a, b in zip(MaMatrix.point(place, self.matrix(node, "constraintParentInverseMatrix")), pivot)]

    def _turned(self, node: MaNode, turn: Matrix, offset: str = "") -> List[float]:
        """The rotation *turn* in what the node the constraint *node* drives hangs in, the turn its
        *offset* holds with it, as that node's rotate.

        Two sets of angles spell one turn, and what plays over a constraint or is mixed with it
        angle by angle goes by which: without its offset, those nearest the target's own where
        one alone weighs and turns in the node's order, else a ``decomposeMatrix``'s
        (``MaMatrix.picked``); with it, those nearest the two sets added (measured in Maya
        2025, 1692 of 1692). An orient constraint not each of whose angles plays something, as one that
        skips an axis, picks them too."""
        order, at = int(self.number(node, "constraintRotateOrder")), self._spelled_by(node, [at for _share, at in self._targets(node)])
        own = bare = MaMatrix.mul(turn, MaMatrix.inverse(MaMatrix.rotation(self.three(node, "constraintJointOrient"))))
        held = self.three(node, offset) if offset else (0.0, 0.0, 0.0)
        if any(held):
            bare = MaMatrix.mul(MaMatrix.inverse(self._offset_turn(node, offset)), own)
        if at:
            self.picks.pop(node.id, None)
            spelled = MaMatrix.nearest(MaMatrix.euler(bare, order), self.three(node, f"{at}targetRotate"), order, power=1)
        else:
            spelled = self._picked(node, bare, order)
        return MaMatrix.nearest(MaMatrix.euler(own, order), [a + b for a, b in zip(spelled, held)], order, power=1) if any(held) else spelled

    def _spelled_by(self, node: MaNode, targets: Sequence[str]) -> str:
        """The one of *targets* (``"target[0]."``) the constraint *node* weighs whose own angles say how
        it spells its turn (:meth:`_turned`); empty where it picks them."""
        plays = node.type == "parentConstraint" or node.type == "orientConstraint" and ("constraintRotate" in node.outs or all(f"constraintRotate{axis}" in node.outs for axis in "XYZ"))
        alone = plays and len(targets) == 1 and self.number(node, f"{targets[0]}targetRotateOrder") == self.number(node, "constraintRotateOrder")
        return targets[0] if alone else ""

    def picks_angles(self, node: MaNode) -> bool:
        """Whether *node*, which turns another, picks its angles (:attr:`picks`) at any weights."""
        return not self._spelled_by(node, [f"target[{i}]." for i in self.indices(node, "target")])

    def _picked(self, node: MaNode, turn: Matrix, order: int, through: bool = False) -> List[float]:
        """``MaMatrix.picked`` of what *node* turns another by, and keep it (:attr:`picks`)."""
        spelled = MaMatrix.picked(turn, order, through)
        self.picks[node.id] = MaMatrix.ORDERS[order], spelled
        return spelled

    def _offset_turn(self, node: MaNode, attr: str = "offset") -> Matrix:
        """The turn a constraint's offset *attr* gives: Maya reads its angles in the rotate
        order of the node it drives."""
        return MaMatrix.rotation(self.three(node, attr), int(self.number(node, "constraintRotateOrder")))

    def target_frame(self, node: MaNode, at: str) -> Matrix:
        """The world frame a ``parentConstraint``'s target *at* (``"target[0]."``) carries
        the place of its offset in. One that compensates takes its parent's size off twice."""
        moved = self._summed(node, f"{at}targetTranslate", f"{at}targetRotatePivot", f"{at}targetRotateTranslate")
        frame = MaMatrix.mul(MaMatrix.scaling(self.three(node, f"{at}targetScale")), self._own_turn(node, at))
        if self.get(node, f"{at}targetScaleCompensate"):
            off = MaMatrix.scaling(self.three(node, f"{at}targetInverseScale"), back=True)
            frame = MaMatrix.product(frame, off, off)
        return MaMatrix.product(frame, MaMatrix.translation(moved), self.matrix(node, f"{at}targetParentMatrix"))

    def targets_turn(self, node: MaNode) -> Matrix:
        """The turn the weighted targets of the constraint *node* give in what the constrained node hangs
        in (an ``orientConstraint``'s offset apart), mixed by its ``interpType``, each the quaternion
        its angles make (:meth:`side`). *Average*: their normalized mean, each on its own side, so the
        long way around where two stand on opposite ones. Any other: from the first to each after it by
        its share, all the short way around (*shortest*) or all the long (*longest*). *No flip* and
        *cache* go whichever of those two ways ends nearer where the node last stood, so what they
        give hangs on how the scene was played (forward and back stand up to half a turn apart); from
        rest that is the short one. Where none of them weighs anything, no turn."""
        (share, held), *others = [(share, self.side(node, at)) for share, at in self._targets(node)] or [(1.0, MaMatrix.STILL)]
        way = int(self.number(node, "interpType", 1))
        if others and way == 1:
            held = [share * v for v in held]
            for share, side in others:
                held = [a + share * b for a, b in zip(held, side)]
            return MaMatrix.from_quaternion(held) if math.hypot(*held) > self.CANCELS else list(MaMatrix.IDENTITY)
        for share, side in others:
            held = MaMatrix.slerp(held, side, share, far=way == 3)
        return MaMatrix.from_quaternion(held)

    def side(self, node: MaNode, at: str) -> List[float]:
        """:meth:`target_turn` of the target *at* of the constraint *node*, its offset with it,
        as Maya mixes it (``MaMatrix.sided``), what is over the target as seen from
        what the node hangs in (:meth:`_over_target`)."""

        def spun(attr: str, order: str) -> List[float]:
            return MaMatrix.spun(self.three(node, f"{at}{attr}"), int(self.number(node, order)) if order else 0)

        offset = spun("targetOffsetRotate", "constraintRotateOrder") if self.scene.is_a(node, "parentConstraint") else MaMatrix.STILL
        return MaMatrix.sided(offset, spun("targetRotate", f"{at}targetRotateOrder"), spun("targetJointOrient", ""), self._over_target(node, at))

    #: How long the sum of an *average*'s quaternions may be and be none: Maya then turns the
    #: node by nothing in what it hangs in (measured, two on opposite sides at one weight).
    CANCELS = 1e-10

    def _of_parentConstraint(self, node: MaNode) -> Dict[str, Any]:
        targets = self._targets(node)
        if not targets:
            return {
                **self._spread("constraintTranslate", self.three(node, "restTranslate")),
                **self._spread("constraintRotate", self.three(node, "restRotate")),
            }
        place = [0.0, 0.0, 0.0]
        for share, at in targets:
            point = MaMatrix.point(self.three(node, f"{at}targetOffsetTranslate"), self.target_frame(node, at))
            place = [a + share * b for a, b in zip(place, point)]
        return {
            **self._spread("constraintTranslate", self._inside(node, place)),
            **self._spread("constraintRotate", self._turned(node, self.targets_turn(node))),
        }

    def _of_pointConstraint(self, node: MaNode) -> Dict[str, Any]:
        targets = self._targets(node)
        if not targets:
            return self._spread("constraintTranslate", self.three(node, "restTranslate"))
        inside = self._inside(node, self._target_point(node, targets))
        return self._spread("constraintTranslate", [a + b for a, b in zip(inside, self.three(node, "offset"))])

    def _of_poleVectorConstraint(self, node: MaNode) -> Dict[str, Any]:
        """The way from the chain's start to the target, as the handle's parent sees it."""
        targets = self._targets(node)
        if not targets:
            return self._spread("constraintTranslate", self.three(node, "restTranslate"))
        start = MaMatrix.point(self.three(node, "constraintRotatePivot"), self.matrix(node, "pivotSpace"))
        way = [a - b for a, b in zip(self._target_point(node, targets), start)]
        held = [a + b for a, b in zip(way, self.three(node, "offset"))]
        return self._spread("constraintTranslate", MaMatrix.vector(held, self.matrix(node, "constraintParentInverseMatrix")))

    def _of_orientConstraint(self, node: MaNode) -> Dict[str, Any]:
        if not self._targets(node):
            return self._spread("constraintRotate", self.three(node, "restRotate"))
        turn = MaMatrix.mul(self._offset_turn(node), self.targets_turn(node))
        return self._spread("constraintRotate", self._turned(node, turn, "offset"))

    def _of_scaleConstraint(self, node: MaNode) -> Dict[str, Any]:
        """The geometric mean of the targets' sizes by their weights, less its parent's size
        unless it compensates for that. Maya counts the offset once for each target before it
        shares the sum out, and a mirror (its Z's sign) and the offset's sign once for each,
        those of no weight with them (measured)."""
        weights = [(self.number(node, f"target[{i}].targetWeight", 1.0), f"target[{i}].") for i in self.indices(node, "target")]
        whole = sum(weight for weight, _at in weights)
        if not whole:
            return self._spread("constraintScale", self.three(node, "restScale"))

        def size(frame: Matrix) -> List[float]:
            x, y, z = MaMatrix.parts(frame)[0]
            return [abs(x), abs(y), z]

        offset, held, sign = self.three(node, "offset"), [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
        for weight, at in weights:
            own = [a * b for a, b in zip(self.three(node, f"{at}targetScale"), size(self.matrix(node, f"{at}targetParentMatrix")))]
            held = [a + weight * math.log(abs(b) or 1e-12) + math.log(abs(o) or 1e-12) for a, b, o in zip(held, own, offset)]
            sign = [math.copysign(a, a * b * o) for a, b, o in zip(sign, own, offset)]
        inside = [1.0, 1.0, 1.0] if self.get(node, "constraintScaleCompensate") else size(self.matrix(node, "constraintParentInverseMatrix"))
        return self._spread("constraintScale", [s * math.exp(v / whole) * p for s, v, p in zip(sign, held, inside)])

    def scale_offset(self, node: MaNode, by: Sequence[float]) -> List[float]:
        """The ``offset`` that has the ``scaleConstraint`` *node* give *by* times what it does
        with none, at the weights it has now (:meth:`_of_scaleConstraint`)."""
        weights = [self.number(node, f"target[{i}].targetWeight", 1.0) for i in self.indices(node, "target")]
        root = (sum(weights) or 1.0) / len(weights)
        return [math.copysign(abs(v) ** root, v) for v in by]

    def surface_of(self, node: MaNode) -> Optional[Tuple[MaNode, str]]:
        """``(the shape, its plug)`` the ``geometryConstraint`` *node* lays what it drives on:
        that of its heaviest target, the first of several alike, none mixed with another;
        ``None`` where its node state says it has no effect. A weight lets go of nothing: one
        brought to 0 holds on to the surface as that last stood, which is followed here as it
        moves, and only one that stays 0 never held any (each measured in Maya 2025)."""
        ends = []
        for i in self.indices(node, "target"):
            weight, fed = self.number(node, f"target[{i}].targetWeight", 1.0), self.source(node, f"target[{i}].targetWeight")
            if weight > 0.0 or fed is not None and self.source(*fed) is not None:
                ends.append((weight, -i))
        return self.source(node, f"target[{-max(ends)[1]}].targetGeometry") if ends and self.lets(node) else None

    #: The node states a constraint works in: *Normal*, and waiting for it. One it is blocked
    #: by it takes for *Has No Effect* (Maya says so itself). In either of those a file opens
    #: with what it gives at its default: its node stands at nothing, its own keys unplayed
    #: (measured in Maya 2025, each kind).
    WORKS = (0, 3)

    @classmethod
    def works_in(cls, kind: str, state: float) -> bool:
        """Whether a constraint of *kind* works in the node *state* (:attr:`WORKS`), or a ``follicle``,
        which gives nothing where it is *Blocking* alone (measured so); by the whole number Maya
        takes *state* for."""
        state = RigExpr.MEANS["round"](state)
        return state != 2 if kind == "follicle" else state in cls.WORKS

    def lets(self, node: MaNode) -> bool:
        """Whether the node state of *node*, a constraint or a follicle, lets it work (:meth:`works_in`)."""
        return self.works_in(node.type, self.number(node, "nodeState", 0))

    def lays(self, node: MaNode) -> bool:
        """Whether where the ``geometryConstraint`` *node* lays what it drives is worked out
        here: not on a surface only Maya makes (``MaSurface.of``)."""
        on = self.surface_of(node)
        return on is None or MaSurface.of(self, on[0]) is not None

    def _of_geometryConstraint(self, node: MaNode) -> Dict[str, Any]:
        """Where what it drives stands, as that one's own ``translate``: the point it turns
        about, as its own channels place it, on the surface it is laid on where that comes
        nearest (``MaSurface.beside``); then again along each
        of :meth:`by_axis` alone, from where the last left it: what that channel says, and the
        others where they stand, as its limits hold them. Nothing where it lets go, or the
        surface is one only Maya makes."""
        on, held = self.surface_of(node), next((self.scene.nodes[uid] for uid, _plug in node.outs.get("constraintGeometry", ())), None)
        surface = MaSurface.of(self, on[0]) if on is not None and held is not None else None
        if surface is None:
            return {}
        hinge = [0.0, 0.0, 0.0] if self.scene.is_a(held, "joint") else self._summed(held, "rotatePivot", "rotatePivotTranslate")
        above = MaMatrix.mul(self.matrix(held, "offsetParentMatrix"), self.above(held))
        space, into = self.world(on[0]), MaMatrix.inverse(above)
        said = self.own_move(held)

        def laid(move: Sequence[float]) -> List[float]:
            near = surface.beside(MaMatrix.point([a + b for a, b in zip(self._limited(held, "translate", move), hinge)], above), space)
            return [a - b for a, b in zip(MaMatrix.point(near, into), hinge)]

        stands = laid(said)
        for i in self.by_axis(held):
            stands[i] = laid([*stands[:i], said[i], *stands[i + 1 :]])[i]
        return {"constraintGeometry": stands}

    def _of_follicle(self, node: MaNode) -> Dict[str, Any]:
        """Where the mesh has its place of the map (``MaRivet``); nothing where only Maya works
        that out, and the saved values stand."""
        held = MaRivet.stands(self, node)
        if held is None:
            return {}
        angles = MaMatrix.euler(held[1])
        self.picks[node.id] = "xyz", angles
        return {**self._spread("outTranslate", held[0]), **self._spread("outRotate", angles)}

    def _of_pointOnPolyConstraint(self, node: MaNode) -> Dict[str, Any]:
        """As :meth:`_of_follicle`; its offset moves it as a ``pointConstraint``'s does, in what
        it hangs under, and turns it as an ``orientConstraint``'s. It is turned by the mesh's
        normal and the way U runs as its parent sees each, the normal turned round in a mirror
        (measured in Maya 2025). A joint's orient it leaves out: the joint is turned by that too."""
        held = MaRivet.stands(self, node)
        if held is None:
            return {}
        if not held:
            return {**self._spread("constraintTranslate", self.three(node, "restTranslate")), **self._spread("constraintRotate", self.three(node, "restRotate"))}
        place = [a + b for a, b in zip(self._inside(node, held[0]), self.three(node, "offsetTranslate"))]
        seen = MaMatrix.mul(held[1], self.matrix(node, "constraintParentInverseMatrix"))
        run, across, normal = seen[0:3], seen[4:7], seen[8:11]
        side = math.copysign(1.0, MaMatrix.dot(MaMatrix.cross(run, across), normal))
        turn = MaMatrix.mul(self._offset_turn(node, "offsetRotate"), MaMatrix.aimed((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), [side * v for v in normal], run))
        return {**self._spread("constraintTranslate", place), **self._spread("constraintRotate", self._turned(node, turn, "offsetRotate"))}

    def _of_uvPin(self, node: MaNode) -> Dict[str, Any]:
        """What it gives at each of its places on the mesh (``MaRivet.pins``)."""
        return MaRivet.pins(self, node)

    _of_proximityPin = _of_uvPin

    #: The constraints that point an axis of a node, by what each points it by, the role of that in
    #: an ``aim`` of a rig's graph: where a node stands, how a mesh faces, how a curve runs.
    AIMS = {"target": "aimConstraint", "surface": "normalConstraint", "curve": "tangentConstraint"}
    #: Those of them that go by what a shape is where it comes nearest to the node.
    ON_SHAPE = (AIMS["surface"], AIMS["curve"])

    def _of_aimConstraint(self, node: MaNode) -> Dict[str, Any]:
        """An aim at where its targets stand; or the way they face or run (:attr:`ON_SHAPE`),
        nothing where only Maya has the shape. One that points nowhere, its target on the very node, turns
        it by its offset alone, never by its rest (measured in Maya 2025: from 1e-11 cm away)."""
        targets = self._targets(node)
        if not targets:
            return self._spread("constraintRotate", self.three(node, "restRotate"))
        told = self._aim_told(node, targets)
        if told is None:
            return {}
        aim, up = told
        ahead = self.three(node, "aimVector")
        if self._is_nowhere(aim):
            turn = MaMatrix.IDENTITY
        elif self._is_along(aim, up):  # or by no up: the shortest turn
            turn = MaMatrix.between(ahead, aim, MaMatrix.aside(ahead), self.STRAIGHT_BACK)
        else:
            turn = MaMatrix.aimed(ahead, self.three(node, "upVector"), aim, up)
        return self._spread("constraintRotate", self._turned(node, MaMatrix.mul(self._offset_turn(node), turn), "offset"))

    _of_normalConstraint = _of_tangentConstraint = _of_aimConstraint

    #: How near to minus one the cosine of the turn an aim takes is where that is half a turn, about
    #: an axis of the aim's own (``MaMatrix.aside``): to a sine of 5e-6 (measured in Maya 2025).
    STRAIGHT_BACK = 1e-11

    def _aim_told(self, node: MaNode, targets: Sequence[Tuple[float, str]]) -> Optional[Tuple[List[float], List[float]]]:
        """``(the way the aim *node* points what it drives, at its weighted *targets*; its up, nothing
        where it has none)``, in what that hangs in; None where only Maya has a shape it goes by."""
        above = MaMatrix.inverse(self.matrix(node, "constraintParentInverseMatrix"))
        own = MaMatrix.point(self._summed(node, "constraintTranslate", "constraintRotatePivot", "constraintRotateTranslate"), above)

        def along(way: Sequence[float]) -> List[float]:
            """A world *way* told in there as Maya tells one: along the parent's own axes at their size."""
            return [MaMatrix.dot(way, above[row : row + 3]) for row in (0, 4, 8)]

        if node.type in self.ON_SHAPE:
            ways = [self.way_on(node, at, own) for _share, at in targets]
            if None in ways:
                return None
            aim = along([sum(share * way[i] for (share, _at), way in zip(targets, ways)) for i in range(3)])
        else:
            aim = MaMatrix.vector([a - b for a, b in zip(self._target_point(node, targets), own)], self._hangs(node))
        mode = int(self.number(node, "worldUpType"))
        return aim, [0.0] * 3 if mode == 4 else along(self.upward(mode, own, self.three(node, "worldUpVector"), self.matrix(node, "worldUpMatrix")))

    @staticmethod
    def _is_nowhere(aim: Sequence[float]) -> bool:
        """Whether the way *aim* has no length."""
        return MaMatrix.dot(aim, aim) < 1e-20

    @staticmethod
    def _is_along(aim: Sequence[float], up: Sequence[float]) -> bool:
        """Whether the way *aim* lies along *up*, to a sine of 1e-5, or that is none."""
        across = MaMatrix.cross(aim, up)
        return MaMatrix.dot(across, across) <= 1e-10 * MaMatrix.dot(aim, aim) * MaMatrix.dot(up, up)

    def pointed(self, node: MaNode) -> Optional[Tuple[List[float], List[float]]]:
        """``(the way the *node*, an ``aimConstraint``, points its own, as long as its target is far; its up,
        nothing where it has none)``. None where it has no target."""
        targets = self._targets(node)
        return self._aim_told(node, targets) if targets else None

    def steers(self, node: MaNode) -> Optional[Tuple[List[float], List[float], bool]]:
        """``(the way the *node*, an ``aimConstraint``, points its own; a way along which nothing says how
        that stands; whether it lies along that)``: along its up or against it, or, with none, straight
        back. It lies there where Maya tells no two apart (:meth:`_is_along`, :attr:`STRAIGHT_BACK`) and takes
        the shortest turn, and where it points nowhere: its way is nothing then. None where it has no target."""
        return self.steered(node, self.pointed(node))

    def steered(self, node: MaNode, told: Optional[Tuple[List[float], List[float]]]) -> Optional[Tuple[List[float], List[float], bool]]:
        """:meth:`steers` of the *node* where that tells *told* (:meth:`pointed`)."""
        if told is None:
            return None
        aim, up = told
        if self._is_nowhere(aim):
            return [0.0] * 3, up, True
        if any(up):
            lost, blind = self._is_along(aim, up), up if MaMatrix.dot(aim, up) >= 0.0 else [-v for v in up]
        else:
            blind = [-v for v in self.three(node, "aimVector")]
            lost = MaMatrix.opposed([-v for v in blind], aim, self.STRAIGHT_BACK)
        return aim, blind, lost

    def way_on(self, node: MaNode, at: str, place: Sequence[float]) -> Optional[List[float]]:
        """The world way the target *at* (``"target[0]."``) of one of :attr:`ON_SHAPE` gives what
        stands at *place*, as long as Maya weighs it (measured in Maya 2025): how a mesh faces at
        its point nearest there in the mesh's own space, one long there; how a NURBS surface faces at
        its point nearest there in the world, on the side it does in its own space, one long; how a
        curve runs at its point nearest there in the world, as fast as it goes. ``None`` for a shape
        only Maya makes."""
        shape = (self.source(node, f"{at}targetGeometry") or (None,))[0]
        if shape is None:
            return None
        space = self.world(shape)
        if shape.type == "mesh":
            rivet, back = MaRivet.of(self, shape), MaMatrix.inverse(space)
            way = None if rivet is None else rivet.faces(MaMatrix.point(place, back))
            return None if way is None else MaMatrix.vector(way, MaMatrix.transposed(back))
        if shape.type == "nurbsSurface":
            surface = MaNurbsSurface.of(self, shape)
            if surface is None or not surface.sought:
                return None
            side = -1.0 if MaMatrix.dot(MaMatrix.cross(space[0:3], space[4:7]), space[8:11]) < 0.0 else 1.0  # its own space's, in a mirror
            return [side * way for way in MaNurbsRivet(surface.through(space)).faces(place)]
        curve = MaCurveShape.of(self, shape)
        if curve is None:
            return None
        curve = curve.through(space)
        return list(curve.at(curve.nearest(place), slope=True))

    #: What an aim, a motion path or a spline chain turns its up toward, as Maya's
    #: ``worldUpType`` numbers them (:meth:`upward`).
    UPWARD = ("scene", "object", "objectrotation", "vector")

    def upward(self, kind: int, at: Sequence[float], vector: Sequence[float], matrix: Sequence[float]) -> List[float]:
        """The world direction the up control *kind* (:attr:`UPWARD`) gives what stands *at*:
        the scene's own up, the way to an object (its world *matrix*), *vector* as that
        object turns it, or *vector* as it is."""
        by = self.UPWARD[kind]
        if by == "object":
            return [a - b for a, b in zip(matrix[12:15], at)]
        if by == "objectrotation":
            return list(MaMatrix.vector(vector, matrix))
        return list(vector) if by == "vector" else [0.0, float(self.up != "z"), float(self.up == "z")]

    # ----------------------------------------------------------- characters
    def _of_HIKState2SK(self, node: MaNode) -> Dict[str, Any]:
        """What a HumanIK character's solve gives each of its joints (``MaHumanIk``);
        nothing where its solve is one not worked out here, and the saved values stand."""
        return MaHumanIk.of(self, node)

    # --------------------------------------------------------------- matrices
    def _of_multMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"matrixSum": MaMatrix.product(*(self.matrix(node, f"matrixIn[{i}]") for i in self.indices(node, "matrixIn")))}

    def _of_inverseMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"outputMatrix": MaMatrix.inverse(self.matrix(node, "inputMatrix"))}

    def _of_transposeMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"outputMatrix": MaMatrix.transposed(self.matrix(node, "inputMatrix"))}

    def _of_holdMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"outMatrix": self.matrix(node, "inMatrix")}

    def _of_passMatrix(self, node: MaNode) -> Dict[str, Any]:
        by = self.number(node, "inScale", 2.0)  # what Maya makes one with
        return {"outMatrix": [by * v for v in self.matrix(node, "inMatrix")]}

    def _of_addMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"matrixSum": [sum(parts) for parts in zip([0.0] * 16, *(self.matrix(node, f"matrixIn[{i}]") for i in self.indices(node, "matrixIn")))]}

    def _of_decomposeMatrix(self, node: MaNode) -> Dict[str, Any]:
        scale, shear, turn, move = MaMatrix.upright(self.matrix(node, "inputMatrix"))
        angles = MaMatrix.picked(turn)
        return {
            **self._spread("outputTranslate", move),
            **self._spread("outputRotate", self._picked(node, turn, int(self.number(node, "inputRotateOrder")), through=True)),
            **self._spread("outputScale", scale),
            **self._spread("outputShear", shear),
            # As its angles make it, in xyz whatever order it tells them in (measured: 4200 turns).
            **{f"outputQuat{a}": v for a, v in zip("XYZW", MaMatrix.spun(angles))},
        }

    def _of_quaternion(self, node: MaNode) -> Dict[str, Any]:
        kind = node.type
        order = int(self.number(node, MaQuaternions.ORDER[kind])) if kind in MaQuaternions.ORDER else 0
        way = int(self.number(node, "angleInterpolation")) if kind == "quatSlerp" else 0
        held = {name: self.number(node, name) for name in MaQuaternions.reads(kind)}
        still = "".join(a for a in "XYZ" if not held[f"inputQuat{a}"]) if kind == "quatToEuler" else ""
        still = still if len(still) > 1 else ""
        return {attr: RigExpr.value(MaQuaternions.given(kind, attr, order, way, still), held) for attr in MaQuaternions.outputs(kind)}

    def _of_composeMatrix(self, node: MaNode) -> Dict[str, Any]:
        if self.get(node, "useEulerRotation"):
            turn = MaMatrix.rotation(self.three(node, "inputRotate"), int(self.number(node, "inputRotateOrder")))
        else:
            turn = MaMatrix.from_quaternion([self.number(node, f"inputQuat{a}") for a in "XYZW"])
        return {
            "outputMatrix": MaMatrix.product(
                MaMatrix.scaling(self.three(node, "inputScale")), MaMatrix.shearing(self.three(node, "inputShear")), turn,
                MaMatrix.translation(self.three(node, "inputTranslate")),
            )
        }  # fmt: skip

    def _of_fourByFourMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"output": [self.number(node, f"in{r}{c}") for r in range(4) for c in range(4)]}

    def _of_pickMatrix(self, node: MaNode) -> Dict[str, Any]:
        scale, shear, turn, move = MaMatrix.parts(self.matrix(node, "inputMatrix"))
        return {
            "outputMatrix": MaMatrix.product(
                MaMatrix.scaling(scale if self.get(node, "useScale") else (1.0, 1.0, 1.0)),
                MaMatrix.shearing(shear if self.get(node, "useShear") else (0.0, 0.0, 0.0)),
                turn if self.get(node, "useRotate") else MaMatrix.IDENTITY,
                MaMatrix.translation(move if self.get(node, "useTranslate") else (0.0, 0.0, 0.0)),
            )
        }

    def _of_wtAddMatrix(self, node: MaNode) -> Dict[str, Any]:
        out = [0.0] * 16
        for i in self.indices(node, "wtMatrix"):
            weight = self.number(node, f"wtMatrix[{i}].weightIn")
            out = [a + weight * b for a, b in zip(out, self.matrix(node, f"wtMatrix[{i}].matrixIn"))]
        return {"matrixSum": out}

    #: The parts a matrix is mixed by, as a ``blendMatrix`` names each one's own weight.
    MIXED = ("scale", "shear", "rotate", "translate")

    @classmethod
    def _toward(cls, held: Sequence[float], other: Sequence[float], by: Sequence[float]) -> List[float]:
        """*held* with each of its parts (:attr:`MIXED`) *by* that much of the way to *other*'s: a
        mirrored one's told by its z alone (measured in Maya 2025, 144 of 144 by either node)."""
        mine, theirs = MaMatrix.upright(held), MaMatrix.upright(other)

        def mix(which: int) -> List[float]:
            return [p + by[which] * (q - p) for p, q in zip(mine[which], theirs[which])]

        turn = MaMatrix.from_quaternion(MaMatrix.slerp(MaMatrix.spun_of(mine[2]), MaMatrix.spun_of(theirs[2]), by[2]))
        return MaMatrix.product(MaMatrix.scaling(mix(0)), MaMatrix.shearing(mix(1)), turn, MaMatrix.translation(mix(3)))

    def _over_spaces(self, node: MaNode, enabled: str, mixed: Callable[[List[float], List[Tuple[str, List[float], float]]], List[float]]) -> Dict[str, Any]:
        """What a node that lays targets over an input gives: *mixed* of its input and of
        ``(target, its matrix, its weight)``, a target its *enabled* switches off weighing none.
        Each is taken through its ``preSpaceMatrix`` first and the whole through its
        ``postSpaceMatrix``, its envelope held within 0 and 1 (measured over 80 poses, to 1e-5)."""
        pre, envelope = self.matrix(node, "preSpaceMatrix"), min(max(self.number(node, "envelope", 1.0), 0.0), 1.0)
        out, targets = MaMatrix.mul(self.matrix(node, "inputMatrix"), pre), []
        for i in self.indices(node, "target") if self.number(node, "enable", 1.0) else ():
            at = f"target[{i}]."
            weight = envelope * self.number(node, f"{at}weight", 1.0) if self.number(node, at + enabled, 1.0) else 0.0
            targets.append((at, MaMatrix.mul(self.matrix(node, f"{at}targetMatrix"), pre), weight))
        return {"outputMatrix": MaMatrix.mul(mixed(out, targets), self.matrix(node, "postSpaceMatrix"))}

    def _of_blendMatrix(self, node: MaNode) -> Dict[str, Any]:
        def mixed(out: List[float], targets: List[Tuple[str, List[float], float]]) -> List[float]:
            for at, other, weight in targets:
                if weight:
                    out = self._toward(out, other, [weight * self.number(node, f"{at}{part}Weight", 1.0) for part in self.MIXED])
            return list(out)

        return self._over_spaces(node, "useMatrix", mixed)

    def _of_parentMatrix(self, node: MaNode) -> Dict[str, Any]:
        """Its targets' running mean over what is left of its input: of weights that add up to
        more than 1, each its share of them."""

        def mixed(out: List[float], targets: List[Tuple[str, List[float], float]]) -> List[float]:
            taken = max(1.0 - sum(weight for _at, _other, weight in targets), 0.0)
            for at, other, weight in targets:
                taken += weight
                if weight and taken:
                    out = self._toward(out, MaMatrix.mul(self.matrix(node, f"{at}offsetMatrix"), other), [weight / taken] * 4)
            return list(out)

        return self._over_spaces(node, "enableTarget", mixed)

    #: An ``aimMatrix``'s attributes, each by what a matrix expression calls it
    #: (``RigMatrix.AIM``).
    AIMING = {
        "on": "enable", "weight": "envelope", "axis": "primaryInputAxis", "mode": "primaryMode", "vector": "primaryTargetVector",
        "to": "primaryTargetMatrix", "up_axis": "secondaryInputAxis", "up_mode": "secondaryMode", "up_vector": "secondaryTargetVector",
        "up": "secondaryTargetMatrix", "pre": "preSpaceMatrix", "post": "postSpaceMatrix",
    }  # fmt: skip

    def _of_aimMatrix(self, node: MaNode) -> Dict[str, Any]:
        """Its input turned in the input's own space, so its size and shear stay as they are
        (what each word does: ``RigMatrix``; measured over 600 poses, to 1e-6)."""
        held = self.matrix(node, "inputMatrix")
        back, turn = MaMatrix.inverse(held), MaMatrix.STILL

        def way(side: str, mode: int) -> List[float]:
            carried = MaMatrix.point if mode == 1 else MaMatrix.vector  # seen from the input, or as it lies
            return list(carried(carried(self.three(node, f"{side}TargetVector"), self.matrix(node, f"{side}TargetMatrix")), back))

        axis, mode, up_mode = self.three(node, "primaryInputAxis"), int(self.number(node, "primaryMode", 1.0)), int(self.number(node, "secondaryMode"))
        toward = way("primary", mode) if mode else axis
        if MaMatrix.dot(toward, toward) > 1e-20 and MaMatrix.dot(axis, axis) > 1e-20:
            behind = MaMatrix.opposed(axis, toward, 5e-11)  # to a sine of 1e-5 (bisected in Maya 2025)
            turn = MaMatrix.spun_about(MaMatrix.aside(axis), MaMatrix.angle(axis, toward)) if behind else MaMatrix.spun_between(axis, toward, straight=0.0)
            if up_mode:
                stands = [MaMatrix.vector(one, MaMatrix.from_quaternion(turn)) for one in (axis, self.three(node, "secondaryInputAxis"))]
                turn = MaMatrix.turned_by(turn, MaMatrix.rolled(*stands, way("secondary", up_mode)))
        share = self.number(node, "envelope", 1.0) if self.number(node, "enable", 1.0) else 0.0
        taken = MaMatrix.from_quaternion(MaMatrix.slerp(MaMatrix.STILL, turn, share))
        return {"outputMatrix": MaMatrix.product(taken, held, self.matrix(node, "preSpaceMatrix"), self.matrix(node, "postSpaceMatrix"))}

    def _of_rotationFromMatrix(self, node: MaNode) -> Dict[str, Any]:
        return self._spread("output", MaMatrix.euler(MaMatrix.upright(self.matrix(node, "input"))[2]))

    def _of_scaleFromMatrix(self, node: MaNode) -> Dict[str, Any]:
        return self._spread("output", MaMatrix.upright(self.matrix(node, "input"))[0])

    # ------------------------------------------------------------------- math
    def _of_function(self, node: MaNode) -> Dict[str, Any]:
        """A math node, by its rule (:class:`MaFunctions`): nothing where that has no real
        answer (a root of a negative number)."""
        kind, out = node.type, {}
        settings = tuple(int(self.number(node, name)) for name in MaFunctions.SETTINGS.get(kind, ()))
        for attr in MaFunctions.outputs(kind):
            array = MaFunctions.places(kind, attr)
            rule = MaFunctions.given(kind, attr, settings, tuple(sorted(self.indices(node, array))) if array else ())
            if rule is None:
                continue
            said, reads = rule
            held = {name: self.number(node, read) if isinstance(read, str) else self.matrix(node, read[0])[read[1] * 4 + read[2]] for name, read in reads.items()}
            try:
                out[attr] = RigExpr.value(said, held)
            except (ArithmeticError, ValueError):
                out[attr] = 0.0
        return out

    def _of_choice(self, node: MaNode) -> Dict[str, Any]:
        """What it picks, of any type (``MaFunctions`` states a number's rule)."""
        picked = int(RigExpr.MEANS["round"](self.number(node, "selector")))
        return {"output": self.get(node, f"input[{picked}]") if picked in self.indices(node, "input") else 0.0}

    def _of_unitConversion(self, node: MaNode) -> Dict[str, Any]:
        value, by = self.get(node, "input") or 0.0, self.number(node, "conversionFactor", 1.0)
        if not isinstance(value, (tuple, list)):
            return {"output": float(value) * by}
        parts = tuple(part * by for part in value)
        return {"output": parts, **{f"output[{at}]": part for at, part in enumerate(parts)}}  # as :meth:`source` asks

    def _of_timeToUnitConversion(self, node: MaNode) -> Dict[str, Any]:
        """A time as a plain number: what it is in ticks, times what turns those into frames;
        and a plain number as a time."""
        return self._of_unitConversion(node)

    _of_unitToTimeConversion = _of_timeToUnitConversion

    def _of_remapValue(self, node: MaNode) -> Dict[str, Any]:
        """Its input's share of its range, through its ramp, in its output's range, and
        through each of a color's. A ramp the file states no stop of is nothing, so it holds
        its low end (measured in 2025: Maya makes the straight ramp where the node is made,
        and saves it)."""
        low, high = self.number(node, "inputMin"), self.number(node, "inputMax", 1.0)
        to, up = self.number(node, "outputMin"), self.number(node, "outputMax", 1.0)
        t = (self.number(node, "inputValue") - low) / (high - low) if high != low else 0.0
        ramps = {plug: MaStops.of(self, node, *ramp) for plug, ramp in MaStops.GIVES.items()}
        return {plug: to + ramp.at(t) * (up - to) for plug, ramp in ramps.items()}

    def _of_distanceBetween(self, node: MaNode) -> Dict[str, Any]:
        ends = [MaMatrix.point(self.three(node, f"point{i}"), self.matrix(node, f"inMatrix{i}")) for i in (1, 2)]
        return {"distance": math.dist(*ends)}

    def _of_distanceDimShape(self, node: MaNode) -> Dict[str, Any]:
        return {"distance": math.dist(self.three(node, "startPoint"), self.three(node, "endPoint"))}

    #: What Maya calls the attribute it gives a node its own keys and a constraint both move,
    #: by the constraint's type: how much of the constraint the node takes.
    MIXES = {
        "pointConstraint": "blendPoint1", "orientConstraint": "blendOrient1", "parentConstraint": "blendParent1",
        "aimConstraint": "blendAim1", "normalConstraint": "blendNormal1", "tangentConstraint": "blendTangent1",
        "motionPath": "blendMotionPath1", "pointOnPolyConstraint": "blendPointOnPoly1", "follicle": "blendShape",
    }  # fmt: skip
    #: What a node rides by its own channels, by its type: the plugs that give it each axis of its place and of its turn.
    RIDDEN = {
        "motionPath": ("{0}Coordinate", "rotate{1}"), "follicle": ("outTranslate{1}", "outRotate{1}"),
        "pointOnPolyConstraint": ("constraintTranslate{1}", "constraintRotate{1}"),
    }  # fmt: skip

    def ridden(self, node: Optional[MaNode], plug: str, end: Optional[Tuple[MaNode, str]]) -> Optional[Tuple[MaNode, str]]:
        """What *node* (``None``: any) rides (:attr:`RIDDEN`) by *end*, which gives its *plug*, and by
        which plug of that: a place on a path past the ``addDoubleLinear`` Maya puts there, which adds
        what the node's own rotate pivot takes away. ``None`` for anything else that gives it."""
        what, axis = plug[:-1], plug[-1]
        if end is not None and what == "translate" and end[0].type == "addDoubleLinear":
            ends = [self.source(end[0], name) for name in ("input1", "input2")]
            own = [held is not None and held[1] == f"transMinusRotatePivot{axis}" and node in (None, held[0]) for held in ends]
            end = ends[own.index(False)] if sum(own) == 1 else None
        told = self.RIDDEN.get(end[0].type) if end is not None and what in ("translate", "rotate") else None
        return end if told and end[1] == told[what == "rotate"].format(axis.lower(), axis) else None

    #: The numbers of a node outside the scene's tree that a rig's record names by their own
    #: plugs, by its type: where a motion path stands and how it turns there, where the point of a
    #: curve is, and what a length of one runs to; and where a follicle stands on its mesh, a shape's own.
    DIALS = {
        "motionPath": ("uValue", "laps", "frontTwist", "upTwist", "sideTwist", "bankScale", "bankLimit"), "pointOnCurveInfo": ("parameter",),
        "arcLengthDimension": ("uParamValue",), "follicle": ("parameterU", "parameterV"),
    }  # fmt: skip

    def mixed(self, node: MaNode, plug: str) -> Optional[Tuple[MaNode, str]]:
        """``(the pairBlend that sets *plug* of *node*, its input that holds the node's own)``
        where one mixes what the node has of its own there (:meth:`owns`) with what a
        constraint, or what it rides, gives, or gives that alone; or the blend node, no layer's, that adds
        the one to the other (``MaLayers.beside``). ``None`` for any other source. *node* may be the
        lowest blend node of the layers over the two."""
        source = self.source(node, plug)
        if source is not None and source[0].type.startswith(MaLayers.BLEND):
            blend, tail = source[0], source[1][len("output") :]
            return (blend, f"inputB{tail}") if (blend.id, f"inputA{tail}") in self.layers.bases and self.layers.beside(blend) else None
        if source is None or source[0].type != "pairBlend" or not source[1].startswith("out"):
            return None
        mix, own = source[0], f"in{source[1][3:]}1"
        given = self.source(mix, f"{own[:-1]}2")
        alone = given is None and self.number(mix, f"{source[1][3].lower()}{source[1][4:]}Mode") == 1.0 if source[1][3] == "T" else False
        rides = (None, f"{own[2:-2].lower()}{own[-2]}") if node.type.startswith(MaLayers.BLEND) else (node, plug)
        gives = given is not None and (self.gives(given[0]) or self.ridden(*rides, given) is not None)
        return (mix, own) if (alone or gives) and self.owns(mix, own) else None

    def owns(self, node: MaNode, plug: str) -> bool:
        """Whether what *plug* of *node* holds is its own: a number, keys, or what animation
        layers make of those."""
        source = self.source(node, plug)
        while source is not None and source[0].type.startswith(MaLayers.BLEND):
            source = self.source(source[0], f"inputA{source[1][len('output') :]}")
        return source is None or self.is_motion(source[0].type)

    @staticmethod
    def is_motion(kind: str) -> bool:
        """Whether a node of type *kind* plays what is a node's own, and is no rig: keys in time,
        or the clips of the Time Editor."""
        return kind.startswith("animCurveT") or kind == MaTimeEditor.PLAYS

    def beneath(self, blend: MaNode, plug: str) -> float:
        """What is under an animation layer, at the input *plug* of its *blend*: as a node's own
        channels stand it (:meth:`unsolved`), nothing of what a constraint gives, or drives it (``MaLayers.over``)."""
        return self.layers.beneath(blend, plug) if not self._solving and (blend.id, plug) in self.layers.bases else self.number(blend, plug)

    @property
    def layers(self) -> MaLayers:
        """The scene's animation layers."""
        if self._layers is None:
            self._layers = MaLayers(self)
        return self._layers

    @property
    def editor(self) -> MaTimeEditor:
        """What the scene's Time Editor plays."""
        if self._editor is None:
            self._editor = MaTimeEditor(self)
        return self._editor

    def _of_timeEditorInterpolator(self, node: MaNode) -> Dict[str, Any]:
        """What the clips of the Time Editor play on each channel of a node; nothing for one
        that only Maya works out (``MaTimeEditor.why``)."""
        ends = {i: self.source(node, f"targetAttribute[{i}]") for i in self.indices(node, "targetAttribute")}
        channels = {f"output[{i}]": (end[0].id, end[1]) for i, end in ends.items() if end is not None}
        given = {out: self.editor.value(channel, self.frame) if self.editor.among(channel) else self.stored(node, out) for out, channel in channels.items()}
        return {out: value for out, value in given.items() if value is not None}

    def own_apart(self, node: MaNode, plug: str) -> Optional[float]:
        """What *node* holds of its own at *plug*, where a constraint gives what it mixes with:
        beneath the ``pairBlend`` that mixes the two (:meth:`mixed`), or what animation layers
        play over it (``MaLayers.over``), or, where those say no parts of it, what plays with nothing
        given. ``None`` where neither does."""
        mix, over = self.mixed(node, plug), plug in self.layers.over.get(node.id, ())
        if mix is not None and not (over and mix[0].type == "pairBlend"):
            return self.own_mixed(*mix)
        if not over:
            return None
        parts, source = self.layers.of(node, plug), self.source(node, plug)
        none = MaLayers.none(plug)
        if parts:
            return float(AnimationLayer.together(parts, [self.frame], none == 1.0)[0])
        return self.layers.played_apart(node, plug) if mix is not None or source is not None and source[0].type.startswith(MaLayers.BLEND) else none

    def gives(self, node: MaNode) -> bool:
        """Whether *node* gives a turn a node may take a part of over its own: a constraint
        (:attr:`MIXES`), or a driven key (``MaReach``)."""
        return node.type in self.MIXES or node.type.startswith("animCurveU")

    def own_mixed(self, mix: MaNode, own: str) -> float:
        """What a node holds of its own at the input *own* of *mix*
        (:meth:`mixed`): that, or where the constraint sets the channel of a ``pairBlend`` whole, its rest."""
        if mix.type != "pairBlend":
            return self.number(mix, own)
        what, axis = own[2:-2], own[-2]
        whole = int(self.number(mix, "rotateMode" if what == "Rotate" else f"translate{axis}Mode")) == 2
        given = self.source(mix, f"{own[:-1]}2")
        rests = whole and given is not None and given[0].type in self.MIXES and given[0].type not in self.RIDDEN
        return self.number(given[0], f"rest{what}{axis}") if rests else self.number(mix, own)

    def _of_pairBlend(self, node: MaNode) -> Dict[str, Any]:
        share, out = self.number(node, "weight"), {}
        if not self._solving:  # as the node's own channels stand it (:meth:`unsolved`)
            given = {what: self.source(node, f"in{what}2") for what in (f"{word}{a}" for word in ("Translate", "Rotate") for a in self.AXES)}
            if any(held is not None and (self.gives(held[0]) or self.ridden(None, what.lower()[:-1] + what[-1], held)) for what, held in given.items()):
                beside = {what: self.layers.unlayered.get((node.id, f"in{what}1")) for what in given}
                return {f"out{what}": self.own_mixed(node, f"in{what}1") if end is None else self.layers.beneath(*end) for what, end in beside.items()}
        turn = int(self.number(node, "rotateMode"))
        for what in ("Translate", "Rotate"):
            for a in self.AXES:
                how = int(self.number(node, f"translate{a}Mode")) if what == "Translate" else turn
                one, two = self.number(node, f"in{what}{a}1"), self.number(node, f"in{what}{a}2")
                out[f"out{what}{a}"] = {1: one, 2: two}.get(how, one + share * (two - one))
        if turn == 0 and int(self.number(node, "rotInterpolation")):
            order = int(self.number(node, "rotateOrder"))
            ends = [MaMatrix.spun([self.number(node, f"inRotate{a}{i}") for a in self.AXES], order) for i in (1, 2)]
            out.update(self._spread("outRotate", MaMatrix.picked(MaMatrix.from_quaternion(MaMatrix.slerp(*ends, share)), order)))
        return out

    def _of_animLayer(self, node: MaNode) -> Dict[str, Any]:
        """How much an animation layer gives, and how much it leaves of what is below it."""
        kids = [held for held in (self.source(node, f"childrenSolo[{i}]") for i in self.indices(node, "childrenSolo")) if held is not None]
        # As each says it: what a layer gives waits on the one that holds it, this one.
        soloed = any(self.get(*kid) if self.source(*kid) is not None else self.stored(*kid) for kid in kids)
        return MaLayers.weights(lambda plug: self.number(node, plug), soloed)

    def _of_animBlendNodeBase(self, node: MaNode) -> Dict[str, Any]:
        """One animation layer over what is below it."""
        a, b = self.number(node, "weightA", 1.0), self.number(node, "weightB", 1.0)
        multiplies = bool(self.number(node, "accumulationMode") or self.number(node, "interpolateMode"))
        return {"output": MaLayers.blended(node.type, self.beneath(node, "inputA"), self.number(node, "inputB"), a, b, multiplies)}

    def _of_animBlendNodeAdditiveRotation(self, node: MaNode) -> Dict[str, Any]:
        a, b = self.number(node, "weightA", 1.0), self.number(node, "weightB", 1.0)
        mode, order = (int(self.number(node, plug)) for plug in ("accumulationMode", "rotateOrder"))
        below = [self.beneath(node, f"inputA{axis}") for axis in self.AXES]
        return self._spread("output", MaLayers.turned(below, self.three(node, "inputB"), a, b, mode, order))

    def _of_expression(self, node: MaNode) -> Dict[str, Any]:
        key = (node.id, "text")
        if key not in self.still:
            self.still[key] = MaExpression.read(self.stored(node, "internalExpression") or "")
        held = self.still[key]
        if held is None:
            return {}
        inputs = {i: self.number(node, f"input[{i}]") for i in self.indices(node, "input")}
        now = self._now()
        out = held.run(inputs, now / self.ticks / self.pace, now / self.TICKS)
        return {f"output[{i}]": float(v) for i, v in (out or {}).items()}

    # ------------------------------------------------------------- key curves
    #: What an ``animCurve``'s values are, by the last letter of its type.
    GIVES = {"A": "angle", "L": "distance", "T": "time"}

    def shown(self, curve: MaNode) -> float:
        """What one of *curve*'s values is told in, as Maya holds it (:attr:`TOLD`; a time in frames)."""
        return self.ticks if curve.type[10] == "T" else self.TOLD.get(self.GIVES.get(curve.type[10], ""), 1.0)

    def curve(self, node: MaNode) -> MaCurve:
        """The keys of ``animCurve`` *node*, as it plays them: by itself, or with the two it
        makes one turn with (``MaTurnCurve``)."""
        key = node.id, node.type
        if key not in self._curves:
            self._own_curve(node)
            self._turn_of(node)
        return self._curves[key]

    def _turn_of(self, node: MaNode) -> None:
        """Have *node* and the two curves that make one turn with it play that as one quaternion,
        where the three say so (``MaTurns.WAYS``): they drive the X, Y and Z of one angle, of a
        node's or of what mixes one (measured in Maya 2025); any other plays its angle alone."""

        def way(curve: MaNode) -> int:
            return int(self.stored(curve, "rotationInterpolation") or 0) if curve.type == "animCurveTA" else 0

        how = way(node)
        if how not in MaTurns.WAYS:
            return
        for uid, into in node.outs.get("output", ()):
            end = self.scene.nodes[uid]
            head, _dot, leaf = into.rpartition(".")
            row = self.scene.row(end, leaf)
            kids = self.scene.children_of(end, row[3]) if row is not None and row[3] else ()
            fed = [f"{head}.{kid}" if head else kid for kid in kids]
            if head.startswith("animation[") and leaf == "source":  # a clip names what each of its curves is for
                fed = self._clipped(end, head)
            found = [self.source(end, plug) for plug in fed]
            curves = [held[0] for held in found if held is not None]
            if len(found) == len(curves) == 3 and all(way(curve) == how for curve in curves):
                turns = MaTurns([self._own_curve(curve) for curve in curves], how)
                if turns.xs:
                    self._curves.update(((curve.id, curve.type), MaTurnCurve(turns.curves[axis], turns, axis)) for axis, curve in enumerate(curves) if turns.curves[axis].xs)  # one with no keys gives none
                return

    def _clipped(self, clip: MaNode, at: str) -> List[str]:
        """The plugs of the animation source *clip* by which the three angles come of the turn
        its element *at* is of."""
        said = {str(self.stored(clip, f"animation[{i}].target")): f"animation[{i}].source" for i in self.indices(clip, "animation")}
        path, _dot, name = str(self.stored(clip, f"{at}.target")).rpartition(".")
        ends = [said.get(f"{path}.{name[:-1]}{axis}") for axis in self.AXES] if name[-1:] in self.AXES else []
        return ends if None not in ends else []

    def _own_curve(self, node: MaNode) -> MaCurve:
        """The keys of ``animCurve`` *node*, as it plays them by itself: one at no time, or of no value (``MaText.real``), is
        none (``MaCurve.void``)."""
        key = node.id, node.type  # what its keys are worth is its type's
        held = self._curves.get(key)
        if held is None:
            own = self.scales(node.units)
            into, by = (own["time"], self.TICKS) if node.is_time_curve else (1.0, 1.0)  # a whole tick first, for the last bit
            value = own.get(self.GIVES.get(node.type[10], ""), 1.0)
            pairs = [pair for _i, pair in sorted(self.run(node, "keyTimeValue", 2).items())]
            real = [i for i, pair in enumerate(pairs) if all(map(math.isfinite, pair))]
            every = int(self.stored(node, "tangentType") or MaCurve.AUTO)

            def kinds(side: str) -> List[int]:
                said = self.run(node, f"keyTan{side}Type", 1)
                return [int(said[i][0]) if i in said else every for i in real]

            def stated(side: str) -> List[Optional[Tuple[float, float]]]:
                xs, ys = (self.run(node, f"keyTan{side}{a}", 1) for a in "XY")
                return [(xs[i][0], ys[i][0]) if i in xs and i in ys else None for i in real]

            void, pairs = len(pairs) - len(real), [pairs[i] for i in real]
            held = self._curves[key] = MaCurve(
                [x * into / by for x, _y in pairs], [y * value for _x, y in pairs], kinds("In"), kinds("Out"), stated("In"), stated("Out"),
                bool(self.stored(node, "weightedTangents")),
                (int(self.stored(node, "preInfinity") or 0), int(self.stored(node, "postInfinity") or 0)), node.is_time_curve, every,
            )  # fmt: skip
            held.void = void
        return held

    #: How an ``animCurve`` goes on past its keys, as a :class:`KeyCurve` says it; any other holds.
    INFINITY = {1: "linear", 3: "cycle", 4: "cycle_offset", 5: "oscillate"}
    #: A tangent no longer than this has no length of its own.
    NO_REACH = 1e-9

    def warped(self, node: MaNode) -> bool:
        """Whether the key curve *node* plays by the scene's clock through its :attr:`warp`."""
        return self.warp is not None and node is not self.warp and self.in_time(node)

    def played(self, node: MaNode, frames: Iterable[float]) -> Any:
        """What :meth:`curve` of *node*, a key curve that plays by the scene's clock, gives at
        each of *frames*, through the scene's :attr:`warp`."""
        at = [float(frame) / self.fps for frame in frames]
        if self.warped(node):
            at = [ticks / self.TICKS for ticks in self.curve(self.warp).at_each(at)]
        return self.curve(node).at_each(at)

    def key_curve(self, node: MaNode, rate: float, by: float = 1.0) -> KeyCurve:
        """``animCurve`` *node* as a :class:`KeyCurve`, its values as :meth:`curve` holds them
        times *by*: on frames, *rate* of them a second, one over anything else (*rate* 1) on that.
        Of a turn played as a quaternion, the angle as it plays, at its keys and as few more as
        that takes. One :meth:`warped` is as it plays too, a key a frame."""
        made = self._stated_curve(node, rate, by)
        if not self.warped(node):
            return made
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        warp = self._stated_curve(self.warp, rate, rate / self.TICKS)
        goes_on = any(end != "constant" for curve in (made, warp) for end in (curve.pre_infinity, curve.post_infinity))
        return made.retimed(warp, MaTextScene(self.scene, self).span() if goes_on else ())

    def _stated_curve(self, node: MaNode, rate: float, by: float) -> KeyCurve:
        """:meth:`key_curve` by what tells *node* its time, whatever that plays by."""
        held, keys = self.curve(node), []
        if isinstance(held, MaTurnCurve):
            return held.key_curve(rate, self.INFINITY).with_values_mapped(math.radians(1.0) * by)
        breakdowns, drawn = ({i for i, row in self.run(node, array, 1).items() if row[0]} for array in ("keyBreakdown", "keyTickDrawSpecial"))
        into, out = held.tangents()
        last, steps = len(held.xs) - 1, (held.STEP, held.STEP_NEXT)
        ways = {i: held.handles(i) for i in range(last) if held.kinds_out[i] not in steps}

        def handle(i: int, side: int) -> Tuple[float, float]:
            if i - 1 + side in ways:
                dx, dy = ways[i - 1 + side][1 - side]
            else:  # it shapes no span
                vector, other = (out if side else into)[i], i + 2 * side - 1
                span = abs(held.xs[other] - held.xs[i]) if 0 <= other <= last else 1.0
                dx = min(abs(vector[0]) / 3, span) if held.weighted and abs(vector[0]) > self.NO_REACH else span / 3
                dy = dx * held.slope_of(vector)
            return (dx * rate, dy * by) if side else (-dx * rate, -dy * by)

        for i, (x, y) in enumerate(zip(held.xs, held.ys)):
            leaves, enters = held.kinds_out[i], held.kinds_in[i + 1] if i < last else held.LINEAR
            kind = "step" if leaves == held.STEP else "stepnext" if leaves == held.STEP_NEXT else "linear" if leaves == enters == held.LINEAR else "bezier"
            before, after = handle(i, 0), handle(i, 1)
            broken = abs(held.goes_on(into[i]) - held.goes_on(out[i])) > 1e-6
            made = i in breakdowns and i in drawn  # as a writer marks one it had to add (``MaParts.key``)
            keys.append(CurveKey(x * rate, y * by, before, after, kind, broken=broken, breakdown=i in breakdowns and not made, generated=made))
        if not keys and node is self.warp:
            keys = [CurveKey(0.0, 0.0)]  # the clock stands at 0, as Maya's does
        ends = [self.INFINITY.get(int(mode), "constant") for mode in held.infinity]
        if ends[1] == "linear" and last > 0 and keys[-1].interpolation == "bezier" and keys[-2].interpolation == "linear":
            keys[-1].interpolation = "linear"  # on along its span, unless its tangent says otherwise
        made = KeyCurve(keys, weighted=bool(held.weighted), pre_infinity=ends[0], post_infinity=ends[1])
        # Maya goes on past an end by that key's own tangent, whatever its kind.
        for pre, mode, vector in ((True, ends[0], into[:1]), (False, ends[1], out[-1:])):
            if mode == "linear" and last > 0:
                made = made._with_end_slope(pre, held.goes_on(vector[0]) * by / rate)
        return made._with_reach()

    def run(self, node: MaNode, array: str, width: int) -> Dict[int, List[float]]:
        """The elements of numeric *array*, whichever way the file wrote them."""
        out: Dict[int, List[float]] = {}
        for first, _last, words in node.bulk.get(f"{array}[*]", ()):
            words = list(words)
            try:
                numbers = list(map(float, words))
            except ValueError:  # ``yes``, among them
                numbers = [self.plain(word) for word in words]
            out.update(enumerate(map(list, zip(*[iter(numbers)] * width)), first))
        head = f"{array}["
        kids = self.scene.children_of(node, array.rsplit(".", 1)[-1].split("[")[0])
        for name, value in node.values.items():
            if name.startswith(head):
                index, _close, rest = name[len(head) :].partition("]")
                if not rest:
                    out[int(index)] = [self.plain(v) for v in (value if isinstance(value, (tuple, list)) else (value,))]
                elif rest[1:] in kids:
                    out.setdefault(int(index), [0.0] * width)[kids.index(rest[1:])] = self.plain(value)
        return out

    def points(self, node: MaNode, array: str) -> Dict[int, List[float]]:
        """The places or the moves :meth:`run` reads of *array*, in centimeters: a file states a
        shape's in the unit it is saved in, though Maya's table calls most of them bare numbers, and a
        ``polyTweak``'s, which are that, in centimeters whatever it is saved in."""
        held, by = self.run(node, array, 3), 1.0 if node.type == "polyTweak" else self.scales(node.units)["distance"]
        return held if by == 1.0 else {i: [v * by for v in point] for i, point in held.items()}

    def _ran(self, node: MaNode, plug: str) -> Optional[float]:
        """One number of an element the file wrote in a run (``.i1[0:1]``)."""
        hit = self.ELEMENT.match(plug)
        if not hit or f"{hit.group(1)}[*]" not in node.bulk:
            return None
        array, index, kid = hit.group(1), int(hit.group(2)), hit.group(3)
        kids = self.scene.children_of(node, MaText.leaf(array))
        key = (node.id, f"{array}[*]")
        if key not in self._runs:
            self._runs[key] = self.run(node, array, len(kids) or 1)
        held = self._runs[key].get(index)
        if held is None or (kids and kid not in kids):
            return None
        return held[kids.index(kid) if kids else 0]

    @staticmethod
    def plain(word: Any) -> float:
        if isinstance(word, str) and word in MaText.TRUE | MaText.FALSE:
            return float(word in MaText.TRUE)
        return MaText.real(word)

    def _of_animCurve(self, node: MaNode) -> Dict[str, Any]:
        if node.is_time_curve:
            source = self.source(node, "input")
            at = (float(self.get(*source) or 0.0) if source else self.frame * self.ticks if node is self.warp else self._now()) / self.TICKS
            return {"output": self.curve(node).at(at)}
        return {"output": self.curve(node).at(self.number(node, "input"))}

    def _of_time(self, node: MaNode) -> Dict[str, Any]:
        return {"outTime": self._now(), "unwarpedTime": self.frame * self.ticks}

    def _now(self) -> float:
        """What the scene's clock tells, in Maya's ticks: the frame, through its :attr:`warp`."""
        raw = self.frame * self.ticks
        return raw if self.warp is None else self.curve(self.warp).at(raw / self.TICKS)

    # ---------------------------------------------------------------- curves
    def _of_curveInfo(self, node: MaNode) -> Dict[str, Any]:
        source = self.source(node, "inputCurve")
        shape = MaCurveShape.of(self, *source) if source else None
        return {"arcLength": shape.length()} if shape else {}

    def _of_angleDimension(self, node: MaNode) -> Dict[str, Any]:
        middle = self.three(node, "middlePoint")
        one, two = ([a - b for a, b in zip(self.three(node, end), middle)] for end in ("startPoint", "endPoint"))
        across = MaMatrix.cross(one, two)
        return {"angle": math.atan2(math.sqrt(MaMatrix.dot(across, across)), MaMatrix.dot(one, two))}

    def _of_arcLengthDimension(self, node: MaNode) -> Dict[str, Any]:
        """How long the curve it is on is, up to its own parameter."""
        source = self.source(node, "nurbsGeometry")
        shape = MaCurveShape.of(self, *source) if source and self.scene.nodes[source[0].id].type == "nurbsCurve" else None
        return {"arcLength": shape.length(self.number(node, "uParamValue"))} if shape else {}

    def _of_pointOnCurveInfo(self, node: MaNode) -> Dict[str, Any]:
        """Where a curve is at a parameter, how it runs and how it bends there (measured exact in
        Maya 2025): its normal reaches to the middle of the bend, and is nothing where the curve
        runs straight, as all is past its ends. Of one of straight spans Maya picks a normal by
        a rule of its own, which is not given."""
        source = self.source(node, "inputCurve")
        shape = MaCurveShape.of(self, *source) if source else None
        if shape is None:
            return {}
        (low, high), u, nothing = shape.domain, self.number(node, "parameter"), (0.0, 0.0, 0.0)
        u = low + u * (high - low) if self.number(node, "turnOnPercentage") else u
        on = low - 1e-9 <= u <= high + 1e-9
        at, way, bend = (shape.at(u), shape.at(u, slope=True), shape.bend(u)) if on else (nothing,) * 3
        pace, bent = (math.sqrt(MaMatrix.dot(v, v)) for v in (way, bend))
        bent = bent if bent * pace * (high - low) > 1e-2 else 0.0
        reach = [v / bent**2 for v in bend] if bent else nothing
        out = {"position": at, "tangent": way, "normalizedTangent": [v / (pace or 1.0) for v in way]}
        out["curvatureCenter"] = [a + b for a, b in zip(at, reach)] if bent else nothing
        if shape.degree > 1 or not on:
            out.update(normal=reach, normalizedNormal=[v * bent for v in reach])
        return {"curvatureRadius": 1.0 / bent if bent else 0.0, **{name: v for part, held in out.items() for name, v in self._spread(part, held).items()}}

    def _of_nearestPointOnCurve(self, node: MaNode) -> Dict[str, Any]:
        source = self.source(node, "inputCurve")
        shape = MaCurveShape.of(self, *source) if source else None
        if shape is None:
            return {}
        u = shape.nearest(self.three(node, "inPosition"))
        return {"parameter": u, **self._spread("position", shape.at(u))}

    def _of_pointOnSurfaceInfo(self, node: MaNode) -> Dict[str, Any]:
        surface = MaNurbsSurface.read_by(self, node)
        spot = [self.number(node, f"parameter{way}") for way in "UV"]
        return surface.told(spot, bool(self.get(node, "turnOnPercentage"))) if surface is not None else {}

    def _of_closestPointOnSurface(self, node: MaNode) -> Dict[str, Any]:
        surface = MaNurbsSurface.read_by(self, node)
        if surface is None or not surface.sought:
            return {}
        u, v = surface.nearest(self.three(node, "inPosition"))
        return {"parameterU": u, "parameterV": v, **self._spread("position", surface.at(u, v)[0].tolist())}

    def _of_motionPath(self, node: MaNode) -> Dict[str, Any]:
        """Where ``uValue`` stands on the curve, and the turn that follows it there (each
        measured exact in Maya 2025): its front down the curve, its up as its up control
        says, twisted in its own axes about its front, then its up, then its side; and
        banked about its front by how the curve bends toward its side, never past a limit."""
        source = self.source(node, "geometryPath")
        shape = MaCurveShape.of(self, *source) if source else None
        if shape is None:
            return {}
        u = self.number(node, "uValue")
        shared = self.get(node, "fractionMode")
        first, last = (0.0, 1.0) if shared else shape.domain
        u = min(max(u, first), last)  # past an end it holds there, on a closed curve too
        u = shape.along(u) if shared else u
        order = int(self.number(node, "rotateOrder"))
        made = {**{f"{axis.lower()}Coordinate": v for axis, v in zip(self.AXES, shape.at(u))}, "rotateOrder": order}
        if self.get(node, "follow"):
            front, up = int(self.number(node, "frontAxis")), int(self.number(node, "upAxis"))

            def axis(at: int, turned: Any = False) -> List[float]:
                return [(-1.0 if turned else 1.0) * (i == at) for i in range(3)]

            facing = axis(front, self.get(node, "inverseFront")), axis(up, self.get(node, "inverseUp"))
            kind = int(self.number(node, "worldUpType", 3))  # 4: the curve's own normal
            toward = shape.normal(u) if kind == 4 else self.upward(kind, shape.at(u), self.three(node, "worldUpVector"), self.matrix(node, "worldUpMatrix"))
            turn = MaMatrix.aimed(*facing, shape.at(u, slope=True), toward)
            if self.get(node, "bank"):
                side = MaMatrix.cross(*facing)
                most = self.number(node, "bankLimit", math.pi / 2.0)
                bent = MaMatrix.dot(shape.bend(u), MaMatrix.vector(side, turn)) * self.number(node, "bankScale", 1.0)
                turn = MaMatrix.mul(MaMatrix.about(facing[0], most * min(max(bent, -1.0), 1.0)), turn)
            twists = zip(("frontTwist", "upTwist", "sideTwist"), (front, up, 3 - front - up))
            turn = MaMatrix.product(*(MaMatrix.about(axis(at), self.number(node, name)) for name, at in twists), turn)
            turn = [0.0 if abs(v) < 1e-14 else v for v in turn]  # an axis square to another is, there: a half turn goes by it
            made.update(self._spread("rotate", self._picked(node, turn, order, through=True)))
        return made

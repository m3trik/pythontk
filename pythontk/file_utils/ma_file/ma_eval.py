# !/usr/bin/python
# coding=utf-8
"""What a ``.ma``'s nodes compute at one frame: where each transform stands, what a
constraint or a math node gives, what a key curve says.

Angles are in radians, lengths in centimeters and times in ticks (6000 a second), as
Maya holds them; :class:`~._ma_text.MaText` holds the file's own units.
"""

import math
import re
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_math import MaCurve, MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class MaEval:
    """What each plug of a :class:`MaText` holds, at :attr:`frame`."""

    RATES = {
        "game": 15.0, "film": 24.0, "pal": 25.0, "ntsc": 30.0, "show": 48.0, "palf": 50.0, "ntscf": 60.0,
        "23.976fps": 24000 / 1001, "29.97fps": 30000 / 1001, "59.94fps": 60000 / 1001, "29.97df": 30000 / 1001,
        "sec": 1.0, "millisec": 1000.0, "min": 1 / 60, "hour": 1 / 3600,
    }  # fmt: skip
    LENGTHS = {
        "mm": 0.1, "millimeter": 0.1, "cm": 1.0, "centimeter": 1.0, "m": 100.0, "meter": 100.0, "km": 1e5, "kilometer": 1e5,
        "in": 2.54, "inch": 2.54, "ft": 30.48, "foot": 30.48, "yd": 91.44, "yard": 91.44, "mi": 160934.4, "mile": 160934.4,
    }  # fmt: skip
    TICKS = 6000.0
    AXES = "XYZ"
    ELEMENT = re.compile(r"(.*)\[(\d+)\](?:\.(\w+))?$")
    #: The ``fileInfo`` word a file says its up axis by: Maya's own says it nowhere.
    UP = "upAxis"

    def __init__(self, scene: MaText, fps: Optional[float] = None):
        """
        Parameters:
            scene: The file's text.
            fps: The frames a second to tell times in; by default the file's own. Each
                time stays the same second, as Maya keeps it where it imports a file
                into a scene of another rate.
        """
        self.scene = scene
        self._scales: Dict[Tuple[str, ...], Dict[str, float]] = {}
        own = self.scales(scene.units)
        self.length, self.angle, self.ticks = own["distance"], own["angle"], own["time"]
        self.fps = self.TICKS / self.ticks
        #: How many of the frames told here one of the file's own lasts.
        self.pace = fps / self.fps if fps else 1.0
        if self.pace != 1.0:
            self.fps, self.ticks = float(fps), self.TICKS / fps
        self.frame = self.saved_frame = 1.0
        clock = scene.find("time1")
        if clock:
            self.saved_frame = float(self.stored(clock[0], "outTime") or 0.0) / self.ticks
        self.frame = self.saved_frame
        self._held: Dict[int, Dict[str, Any]] = {}
        self._done: Dict[int, Dict[str, Any]] = {}
        self._busy: set = set()
        self._curves: Dict[int, MaCurve] = {}
        self._computes: Dict[str, Optional[Callable]] = {}
        self._at: Dict[Tuple[int, str], List[int]] = {}
        self._chains: Optional[Dict[int, Any]] = None
        #: ``{(node id, what): value}`` of what no frame changes: a text read, a skin's weights.
        self.still: Dict[Tuple[int, str], Any] = {}
        self._clock: Optional[Tuple[Dict[int, List[int]], List[int]]] = None
        self._reach: Dict[int, FrozenSet[int]] = {}
        self._tied: Dict[int, List[int]] = {}
        self._runs: Dict[Tuple[int, str], Dict[int, List[float]]] = {}
        self._routes: Dict[int, Dict[str, tuple]] = {}
        #: As `_held`, what no frame changes: what the file states of a plug nothing drives.
        self._rest: Dict[int, Dict[str, Any]] = {}

    @property
    def up(self) -> str:
        """The scene's up axis, ``"y"`` or ``"z"``: as the file's sender said it, else as
        Maya's own top camera looks down it; ``"y"`` with neither."""
        said = self.scene.file_info.get(self.UP)
        if said in ("y", "z"):
            return said
        tops = [node for node in self.scene.find("|top") if node.shared]
        return "z" if tops and abs(self.number(tops[0], "rotateX")) < math.pi / 4 else "y"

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
            self._done.pop(uid, None)

    def forget(self, wires: bool = False) -> None:
        """Work everything out again: a value changed, or what is wired to what (*wires*)."""
        self._held.clear()
        self._rest.clear()
        self._done.clear()
        self._at.clear()
        if wires:
            self._clock, self._chains = None, None
            self._reach.clear()
            self._routes.clear()

    def _moving(self) -> Tuple[Dict[int, List[int]], List[int]]:
        """``({frame: the curves that move between it and the next}, what may move at any)``."""
        moving: Dict[int, List[int]] = {}
        always: List[int] = []
        for node in self.scene.nodes.values():
            if node.type == "time":
                always.append(node.id)
            elif node.type.startswith("animCurveT"):
                frames, endless = self.curve(node).moves(self.fps)
                fed = node.sources.get("input")
                if endless or (fed and self.scene.nodes[fed[0]].type != "time"):
                    always.append(node.id)
                    continue
                for frame in frames:
                    moving.setdefault(frame, []).append(node.id)
        return moving, always

    def _reached(self, uid: int) -> FrozenSet[int]:
        """The nodes whose values follow from the node *uid*'s."""
        held = self._reach.get(uid)
        if held is not None:
            return held
        nodes, seen, going = self.scene.nodes, {uid}, [uid]
        if self._chains is None:
            self._solves()
        while going:
            at = nodes[going.pop()]
            near = list(self._tied.get(at.id, ()))
            if self.scene.is_a(at, "dagNode"):
                near += at.children
            for own, ends in at.outs.items():
                if (self.scene.row(at, MaText.leaf(own)) or ("", ""))[1] != "message":
                    near += [end[0] for end in ends if not nodes[end[0]].type.startswith("animCurveT")]
            for other in near:
                if other not in seen:
                    seen.add(other)
                    going.append(other)
        held = self._reach[uid] = frozenset(seen)
        return held

    # ---------------------------------------------------------------- reading
    def scales(self, units: Mapping[str, str]) -> Dict[str, float]:
        """What one of each of *units* is, as Maya holds it, by the kind of attribute."""
        key = tuple(units.values())
        held = self._scales.get(key)
        if held is None:
            rate = units["time"]
            fps = self.RATES.get(rate) or float(rate.replace("fps", "").replace("df", "") or 24)
            angle = 1.0 if units["angle"].startswith("rad") else math.pi / 180
            held = self._scales[key] = {"distance": self.LENGTHS.get(units["linear"], 1.0), "angle": angle, "time": self.TICKS / fps}
        return held

    def unit(self, node: MaNode, attr: str) -> float:
        """What one of the units *node* is stated in is, as Maya holds it, for *attr*."""
        return self.scales(node.units).get((self.scene.row(node, attr) or ("", ""))[1], 1.0)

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

    @staticmethod
    def _xform(words: Sequence[str]) -> Matrix:
        """A ``matrix "xform"`` value: scale, rotate (radians) and its order, shear,
        translate, each pivot with its move, the two orients, the parent's scale."""
        numbers = [float(w in MaText.TRUE) if w in MaText.TRUE | MaText.FALSE else float(w) for w in words]
        at, taken = 0, []
        for count in (3, 3, 1, 3, 3, 3, 3, 3, 3, 4, 4, 3, 1):
            taken.append(numbers[at : at + count])
            at += count
        scale, rotate, order, shear, move, scale_pivot, scale_move, rotate_pivot, rotate_move, axis, orient, above, compensate = taken
        still, none = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)
        steps = [
            MaMatrix.translation([-v for v in scale_pivot or still]), MaMatrix.scaling(scale), MaMatrix.shearing(shear or still),
            MaMatrix.translation(scale_pivot or still), MaMatrix.translation(scale_move or still),
            MaMatrix.translation([-v for v in rotate_pivot or still]), MaMatrix.from_quaternion(axis or none),
            MaMatrix.rotation(rotate, int(order[0])), MaMatrix.from_quaternion(orient or none),
            MaMatrix.translation(rotate_pivot or still), MaMatrix.translation(rotate_move or still),
        ]  # fmt: skip
        if compensate and compensate[0]:
            steps.append(MaMatrix.scaling([1.0 / v if v else 1.0 for v in above]))
        return MaMatrix.product(*steps, MaMatrix.translation(move))

    def source(self, node: MaNode, plug: str) -> Optional[Tuple[MaNode, str]]:
        """What drives *plug*: the plug wired to it, or the like child of the one
        wired to its compound."""
        wired = node.sources.get(plug)
        if wired is not None:
            return self.scene.nodes[wired[0]], wired[1]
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
            if at < len(kids):
                stem = f"{wired[1]}." if wired[1].endswith("]") else MaText.stem(wired[1])
                return source, stem + kids[at]
        return None

    def get(self, node: MaNode, plug: str) -> Any:
        """The value of *plug* (canonical) at this frame."""
        held = self._held.get(node.id)
        if held is not None and plug in held:
            return held[plug]
        held = self._rest.get(node.id)
        if held is not None and plug in held:
            return held[plug]
        key = (node.id, plug)
        if key in self._busy:
            return self.stored(node, plug)  # a loop: what the file was saved with
        self._busy.add(key)
        try:
            value = self._value(node, plug)
        finally:
            self._busy.discard(key)
        self._held.setdefault(node.id, {})[plug] = value
        return value

    def _route(self, node: MaNode, plug: str) -> tuple:
        """Where *plug*'s value comes from, which no frame changes: ``(what drives it, the
        plugs of its children, its attribute, whether that is a joint's channel, whether
        the node stands in the scene)``."""
        attr, stem = MaText.leaf(plug), f"{plug}." if plug.endswith("]") else MaText.stem(plug)
        kids = tuple(stem + kid for kid in self.scene.children_of(node, attr))
        route = (self.source(node, plug), kids, attr, attr[:-1] in ("rotate", "translate"), self.scene.is_a(node, "dagNode"))
        self._routes.setdefault(node.id, {})[plug] = route
        return route

    def _value(self, node: MaNode, plug: str) -> Any:
        routes = self._routes.get(node.id)
        source, kids, attr, channel, in_dag = (routes and routes.get(plug)) or self._route(node, plug)
        if source is not None:
            value = self.get(*source)
            if value is not None and (plug not in node.values or self._known(*source)):
                return self._rests(node, plug, value) if self._at_rest(*source) else value
        if kids and plug not in node.values:
            value = tuple([self.get(node, kid) for kid in kids])
            return self._rests(node, plug, value) if all([self._at_rest(node, kid) for kid in kids]) else value
        if source is None:
            posed = self._posed(node, plug) if channel else None
            if posed is not None:
                return posed
            made = self._made(node)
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

    def _at_rest(self, node: MaNode, plug: str) -> bool:
        held = self._rest.get(node.id)
        return held is not None and plug in held

    def _rests(self, node: MaNode, plug: str, value: Any) -> Any:
        self._rest.setdefault(node.id, {})[plug] = value
        return value

    def _posed(self, node: MaNode, plug: str) -> Optional[float]:
        """What an IK handle gives a joint's channel; ``None`` where none does, or the file
        says it."""
        solve = self._solves().get(node.id)
        if solve is None or (self.frame == self.saved_frame and solve.stated()):
            return None
        key = (solve.handle.id, "")
        if key in self._busy:
            return None
        if solve.handle.id not in self._done:
            self._busy.add(key)
            try:
                self._done[solve.handle.id] = solve.pose()
            finally:
                self._busy.discard(key)
        return self._done[solve.handle.id].get(node.id, {}).get(plug)

    def _solves(self) -> Dict[int, Any]:
        """``{joint id: the IK that poses it}``."""
        if self._chains is None:
            from pythontk.file_utils.ma_file.ma_ik import MaIk

            self._chains = MaIk.chains(self)
            self._tied = {}
            for solve in list(self._chains.values()):
                members = [solve.handle.id, *(joint.id for joint in solve.joints), *([solve.end.id] if solve.end else [])]
                for uid in members:
                    self._tied.setdefault(uid, []).extend(m for m in members if m not in self._tied[uid])
                if solve.end:
                    self._chains.setdefault(solve.end.id, solve)
        return self._chains

    def _made(self, node: MaNode) -> Dict[str, Any]:
        """``{output plug: value}`` of a node that computes."""
        made = self._done.get(node.id)
        if made is not None:
            return made
        if node.type not in self._computes:
            kinds = reversed(self.scene.types.chain(node.type))
            self._computes[node.type] = next((getattr(self, f"_of_{k}") for k in kinds if hasattr(self, f"_of_{k}")), None)
        compute, run = self._computes[node.type], (node.id, "")
        if compute is None or run in self._busy:
            return {}
        self._busy.add(run)
        try:
            made = self._done[node.id] = compute(node) or {}
        finally:
            self._busy.discard(run)
        return made

    def computes(self, node: MaNode) -> bool:
        """Whether this reader works out what *node* gives; else its saved value stands."""
        self._made(node)
        return self._computes.get(node.type) is not None or self.scene.is_a(node, "dagNode")

    def _known(self, node: MaNode, plug: str) -> bool:
        """Whether *plug*'s value is worked out or stated, and no bare default."""
        return plug in node.values or self.source(node, plug) is not None or plug in self._made(node) or self.scene.is_a(node, "dagNode")

    def three(self, node: MaNode, plug: str) -> List[float]:
        return [float(v or 0.0) for v in self.get(node, plug) or (0.0, 0.0, 0.0)]

    def number(self, node: MaNode, plug: str, default: float = 0.0) -> float:
        value = self.get(node, plug)
        return default if value is None else float(value)

    def matrix(self, node: MaNode, plug: str) -> Matrix:
        value = self.get(node, plug)
        return value if isinstance(value, list) else MaMatrix.IDENTITY

    def indices(self, node: MaNode, plug: str) -> List[int]:
        """The elements array *plug* holds."""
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
        return self._at[key]

    # ------------------------------------------------------------- transforms
    #: What a transform's own place is made of, and a joint's.
    PLACE = (
        ("translate", "rotate", "scale", "shear", "rotateAxis", "scalePivot", "scalePivotTranslate", "rotatePivot", "rotatePivotTranslate"),
        ("translate", "rotate", "scale", "shear", "rotateAxis", "jointOrient", "inverseScale"),
    )  # fmt: skip

    def local(self, node: MaNode, given: Optional[Mapping[str, Sequence[float]]] = None) -> Matrix:
        """``matrix``: a transform's own place, its ``offsetParentMatrix`` apart; with
        *given* in place of what it holds of ``translate``, ``rotate`` and ``scale``."""
        if not self.scene.is_a(node, "transform"):
            return list(MaMatrix.IDENTITY)
        move, angles, size = ((given or {}).get(what) or self.three(node, what) for what in ("translate", "rotate", "scale"))
        turn = MaMatrix.rotation(angles, int(self.number(node, "rotateOrder")))
        scale, shear = MaMatrix.scaling(size), MaMatrix.shearing(self.three(node, "shear"))
        axis = MaMatrix.rotation(self.three(node, "rotateAxis"))
        if self.scene.is_a(node, "joint"):
            steps = [scale, shear, axis, turn, MaMatrix.rotation(self.three(node, "jointOrient"))]
            if self.get(node, "segmentScaleCompensate"):
                steps.append(MaMatrix.scaling([1.0 / (v or 1.0) for v in self.three(node, "inverseScale")]))
            return MaMatrix.product(*steps, MaMatrix.translation(move))
        scale_pivot, pivot = self.three(node, "scalePivot"), self.three(node, "rotatePivot")
        return MaMatrix.product(
            MaMatrix.translation([-v for v in scale_pivot]), scale, shear,
            MaMatrix.translation([a + b - c for a, b, c in zip(scale_pivot, self.three(node, "scalePivotTranslate"), pivot)]), axis, turn,
            MaMatrix.translation([a + b + c for a, b, c in zip(pivot, self.three(node, "rotatePivotTranslate"), move)]),
        )  # fmt: skip

    def world(self, node: MaNode, which: int = 0) -> Matrix:
        """``worldMatrix[which]``, one element an instance."""
        held, key = self._held.setdefault(node.id, {}), f"worldMatrix[{which}]"
        if key not in held:
            above = self.above(node, which)
            if self.scene.is_a(node, "transform"):
                above = MaMatrix.product(self.matrix(node, "matrix"), self.matrix(node, "offsetParentMatrix"), above)
            held[key] = above
        return held[key]

    def above(self, node: MaNode, which: int = 0) -> Matrix:
        """``parentMatrix[which]``."""
        if not node.parents or (self.scene.is_a(node, "transform") and not self.get(node, "inheritsTransform")):
            return list(MaMatrix.IDENTITY)
        chains = self.scene.chains(node.id)
        chain = chains[which] if which < len(chains) else chains[0]
        parent = self.scene.nodes[chain[-2]]
        return self.world(parent, self.scene.chains(parent.id).index(chain[:-1]))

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
            return self.above(node, which)
        if attr == "parentInverseMatrix":
            return MaMatrix.inverse(self.above(node, which))
        if attr.startswith("worldPosition") and node.type == "locator":
            at = MaMatrix.point(self.three(node, "localPosition"), self.world(node))
            return at[self.AXES.index(attr[-1])] if attr[-1] in self.AXES else at
        return None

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

    def _target_turn(self, node: MaNode, at: str) -> Matrix:
        return MaMatrix.mul(
            MaMatrix.rotation(self.three(node, f"{at}targetRotate"), int(self.number(node, f"{at}targetRotateOrder"))),
            MaMatrix.rotation(self.three(node, f"{at}targetJointOrient")),
        )

    def _inside(self, node: MaNode, place: Sequence[float]) -> List[float]:
        """World point *place* as the constrained node's translate."""
        pivot = self._summed(node, "constraintRotatePivot", "constraintRotateTranslate")
        return [a - b for a, b in zip(MaMatrix.point(place, self.matrix(node, "constraintParentInverseMatrix")), pivot)]

    def _turned(self, node: MaNode, turn: Matrix) -> List[float]:
        """World rotation *turn* as the constrained node's rotate."""
        inside = MaMatrix.parts(MaMatrix.mul(turn, self.matrix(node, "constraintParentInverseMatrix")))[2]
        inside = MaMatrix.mul(inside, MaMatrix.inverse(MaMatrix.rotation(self.three(node, "constraintJointOrient"))))
        order = int(self.number(node, "constraintRotateOrder"))
        return MaMatrix.nearest(MaMatrix.euler(inside, order), self.three(node, "lastTargetRotate"), order)

    def target_frame(self, node: MaNode, at: str) -> Matrix:
        """The world frame a ``parentConstraint``'s target *at* (``"target[0]."``) carries
        its offset in."""
        moved = self._summed(node, f"{at}targetTranslate", f"{at}targetRotatePivot", f"{at}targetRotateTranslate")
        frame = MaMatrix.mul(MaMatrix.scaling(self.three(node, f"{at}targetScale")), self._target_turn(node, at))
        if self.get(node, f"{at}targetScaleCompensate"):
            frame = MaMatrix.mul(frame, MaMatrix.scaling([1.0 / (v or 1.0) for v in self.three(node, f"{at}targetInverseScale")]))
        return MaMatrix.product(frame, MaMatrix.translation(moved), self.matrix(node, f"{at}targetParentMatrix"))

    def targets_turn(self, node: MaNode) -> Matrix:
        """The world turn the weighted targets of an ``orientConstraint`` give, its offset
        apart."""
        return MaMatrix.blend(
            [
                (share, MaMatrix.parts(MaMatrix.mul(self._target_turn(node, at), self.matrix(node, f"{at}targetParentMatrix")))[2])
                for share, at in self._targets(node)
            ]
        )

    def _of_parentConstraint(self, node: MaNode) -> Dict[str, Any]:
        targets = self._targets(node)
        if not targets:
            return {
                **self._spread("constraintTranslate", self.three(node, "restTranslate")),
                **self._spread("constraintRotate", self.three(node, "restRotate")),
            }
        place, turns = [0.0, 0.0, 0.0], []
        for share, at in targets:
            frame = self.target_frame(node, at)
            point = MaMatrix.point(self.three(node, f"{at}targetOffsetTranslate"), frame)
            place = [a + share * b for a, b in zip(place, point)]
            turns.append((share, MaMatrix.mul(MaMatrix.rotation(self.three(node, f"{at}targetOffsetRotate")), MaMatrix.parts(frame)[2])))
        return {
            **self._spread("constraintTranslate", self._inside(node, place)),
            **self._spread("constraintRotate", self._turned(node, MaMatrix.blend(turns))),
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
        turn = MaMatrix.mul(MaMatrix.rotation(self.three(node, "offset")), self.targets_turn(node))
        return self._spread("constraintRotate", self._turned(node, turn))

    def _of_scaleConstraint(self, node: MaNode) -> Dict[str, Any]:
        targets = self._targets(node)
        if not targets:
            return self._spread("constraintScale", self.three(node, "restScale"))
        held = [0.0, 0.0, 0.0]
        for share, at in targets:
            above = MaMatrix.parts(self.matrix(node, f"{at}targetParentMatrix"))[0]
            own = [a * b for a, b in zip(self.three(node, f"{at}targetScale"), above)]
            held = [a + share * math.log(abs(b) or 1e-12) for a, b in zip(held, own)]
        inside = MaMatrix.parts(self.matrix(node, "constraintParentInverseMatrix"))[0]
        return self._spread("constraintScale", [math.exp(v) * p * o for v, p, o in zip(held, inside, self.three(node, "offset"))])

    def _of_aimConstraint(self, node: MaNode) -> Dict[str, Any]:
        targets = self._targets(node)
        if not targets:
            return self._spread("constraintRotate", self.three(node, "restRotate"))
        above = MaMatrix.inverse(self.matrix(node, "constraintParentInverseMatrix"))
        own = MaMatrix.point(self._summed(node, "constraintTranslate", "constraintRotatePivot", "constraintRotateTranslate"), above)
        aim = [a - b for a, b in zip(self._target_point(node, targets), own)]
        if MaMatrix.dot(aim, aim) < 1e-20:
            return self._spread("constraintRotate", self.three(node, "restRotate"))
        mode, up = int(self.number(node, "worldUpType")), self.three(node, "worldUpVector")
        matrix = self.matrix(node, "worldUpMatrix")
        if mode == 0:
            up = [0.0, 1.0, 0.0]
        elif mode == 1:
            up = [a - b for a, b in zip(matrix[12:15], own)]
        elif mode == 2:
            up = list(MaMatrix.vector(up, matrix))
        elif mode == 4:  # none: the shortest turn in its parent's space
            above = MaMatrix.parts(above)[2]
            swing = MaMatrix.between(self.three(node, "aimVector"), MaMatrix.vector(aim, MaMatrix.inverse(above)))
            return self._spread("constraintRotate", self._turned(node, MaMatrix.product(MaMatrix.rotation(self.three(node, "offset")), swing, above)))
        turn = MaMatrix.aimed(self.three(node, "aimVector"), self.three(node, "upVector"), aim, up)
        return self._spread("constraintRotate", self._turned(node, MaMatrix.mul(MaMatrix.rotation(self.three(node, "offset")), turn)))

    # --------------------------------------------------------------- matrices
    def _of_multMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"matrixSum": MaMatrix.product(*(self.matrix(node, f"matrixIn[{i}]") for i in self.indices(node, "matrixIn")))}

    def _of_inverseMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"outputMatrix": MaMatrix.inverse(self.matrix(node, "inputMatrix"))}

    def _of_transposeMatrix(self, node: MaNode) -> Dict[str, Any]:
        m = self.matrix(node, "inputMatrix")
        return {"outputMatrix": [m[c * 4 + r] for r in range(4) for c in range(4)]}

    def _of_holdMatrix(self, node: MaNode) -> Dict[str, Any]:
        return {"outMatrix": self.matrix(node, "inMatrix")}

    def _of_decomposeMatrix(self, node: MaNode) -> Dict[str, Any]:
        scale, shear, turn, move = MaMatrix.parts(self.matrix(node, "inputMatrix"))
        return {
            **self._spread("outputTranslate", move),
            **self._spread("outputRotate", MaMatrix.euler(turn, int(self.number(node, "inputRotateOrder")))),
            **self._spread("outputScale", scale),
            **self._spread("outputShear", shear),
            **{f"outputQuat{a}": v for a, v in zip("XYZW", MaMatrix.quaternion(turn))},
        }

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

    def _of_blendMatrix(self, node: MaNode) -> Dict[str, Any]:
        out, envelope = self.matrix(node, "inputMatrix"), self.number(node, "envelope", 1.0)
        for i in self.indices(node, "target"):
            at = f"target[{i}]."
            weight = envelope * self.number(node, f"{at}weight", 1.0)
            if not weight or self.get(node, f"{at}useMatrix") in (False, 0.0):
                continue
            mine, other = MaMatrix.parts(out), MaMatrix.parts(self.matrix(node, f"{at}targetMatrix"))
            share = {k: weight * self.number(node, f"{at}{k}Weight", 1.0) for k in ("scale", "shear", "rotate", "translate")}

            def mix(which: int, name: str) -> List[float]:
                return [p + share[name] * (q - p) for p, q in zip(mine[which], other[which])]  # noqa: B023

            out = MaMatrix.product(
                MaMatrix.scaling(mix(0, "scale")), MaMatrix.shearing(mix(1, "shear")), MaMatrix.slerp(mine[2], other[2], share["rotate"]),
                MaMatrix.translation(mix(3, "translate")),
            )  # fmt: skip
        return {"outputMatrix": list(out)}

    def _of_pointMatrixMult(self, node: MaNode) -> Dict[str, Any]:
        move = MaMatrix.vector if self.get(node, "vectorMultiply") else MaMatrix.point
        return self._spread("output", move(self.three(node, "inPoint"), self.matrix(node, "inMatrix")))

    # ------------------------------------------------------------------- math
    def _of_unitConversion(self, node: MaNode) -> Dict[str, Any]:
        value, by = self.get(node, "input") or 0.0, self.number(node, "conversionFactor", 1.0)
        return {"output": tuple(part * by for part in value) if isinstance(value, (tuple, list)) else float(value) * by}

    def _of_multiplyDivide(self, node: MaNode) -> Dict[str, Any]:
        how, out = int(self.number(node, "operation")), {}
        for axis in self.AXES:
            a, b = self.number(node, f"input1{axis}"), self.number(node, f"input2{axis}")
            try:
                value = a if how == 0 else a * b if how == 1 else a / b if how == 2 else a**b
            except (ZeroDivisionError, OverflowError):
                value = 0.0
            out[f"output{axis}"] = value if isinstance(value, float) else 0.0
        return out

    def _of_plusMinusAverage(self, node: MaNode) -> Dict[str, Any]:
        how, out = int(self.number(node, "operation")), {}
        for array, kids, name in (("input1D", ("",), "output1D"), ("input2D", "xy", "output2D"), ("input3D", "xyz", "output3D")):
            for kid in kids:
                leaf = f".{array}{kid}" if kid else ""
                values = [self.number(node, f"{array}[{i}]{leaf}") for i in self.indices(node, array)]
                total = (values[0] - sum(values[1:]) if how == 2 else sum(values)) if values else 0.0
                out[f"{name}{kid}"] = total / len(values) if how == 3 and values else total
        return out

    def _of_addDoubleLinear(self, node: MaNode) -> Dict[str, Any]:
        return {"output": self.number(node, "input1") + self.number(node, "input2")}

    def _of_multDoubleLinear(self, node: MaNode) -> Dict[str, Any]:
        return {"output": self.number(node, "input1") * self.number(node, "input2")}

    def _of_reverse(self, node: MaNode) -> Dict[str, Any]:
        return {f"output{a}": 1.0 - self.number(node, f"input{a}") for a in self.AXES}

    def _of_condition(self, node: MaNode) -> Dict[str, Any]:
        a, b, how = self.number(node, "firstTerm"), self.number(node, "secondTerm"), int(self.number(node, "operation"))
        side = "True" if (a == b, a != b, a > b, a >= b, a < b, a <= b)[how] else "False"
        return {f"outColor{c}": self.number(node, f"colorIf{side}{c}") for c in "RGB"}

    def _of_clamp(self, node: MaNode) -> Dict[str, Any]:
        return {
            f"output{c}": min(max(self.number(node, f"input{c}"), self.number(node, f"min{c}")), self.number(node, f"max{c}"))
            for c in "RGB"
        }

    def _of_blendTwoAttr(self, node: MaNode) -> Dict[str, Any]:
        share, at = self.number(node, "attributesBlender"), self.indices(node, "input")
        a, b = (self.number(node, f"input[{i}]") if i in at else 0.0 for i in (0, 1))
        return {"output": a + share * (b - a)}

    def _of_blendColors(self, node: MaNode) -> Dict[str, Any]:
        share = self.number(node, "blender")
        return {
            f"output{c}": share * self.number(node, f"color1{c}") + (1 - share) * self.number(node, f"color2{c}") for c in "RGB"
        }

    def _of_setRange(self, node: MaNode) -> Dict[str, Any]:
        out = {}
        for a in self.AXES:
            low, high = self.number(node, f"oldMin{a}"), self.number(node, f"oldMax{a}")
            to, up = self.number(node, f"min{a}"), self.number(node, f"max{a}")
            value = min(max(self.number(node, f"value{a}"), low), high)
            out[f"outValue{a}"] = to + (value - low) / (high - low) * (up - to) if high != low else to
        return out

    def _of_remapValue(self, node: MaNode) -> Dict[str, Any]:
        low, high = self.number(node, "inputMin"), self.number(node, "inputMax", 1.0)
        to, up = self.number(node, "outputMin"), self.number(node, "outputMax", 1.0)
        t = (self.number(node, "inputValue") - low) / (high - low) if high != low else 0.0
        stops = sorted(
            tuple(self.number(node, f"value[{i}].value_{k}") for k in ("Position", "FloatValue", "Interp"))
            for i in self.indices(node, "value")
        ) or [(0.0, 0.0, 1.0), (1.0, 1.0, 1.0)]
        value = stops[0][1] if t <= stops[0][0] else stops[-1][1]
        for (x0, y0, how), (x1, y1, _next) in zip(stops, stops[1:]):
            if x0 <= t < x1:
                u = (t - x0) / (x1 - x0)
                u = {0: 0.0, 2: (1 - math.cos(math.pi * u)) / 2}.get(int(how), u)
                value = y0 + u * (y1 - y0)
        return {"outValue": to + value * (up - to)}

    def _of_distanceBetween(self, node: MaNode) -> Dict[str, Any]:
        ends = [MaMatrix.point(self.three(node, f"point{i}"), self.matrix(node, f"inMatrix{i}")) for i in (1, 2)]
        return {"distance": math.dist(*ends)}

    def _of_angleBetween(self, node: MaNode) -> Dict[str, Any]:
        a, b = self.three(node, "vector1"), self.three(node, "vector2")
        size = math.sqrt(MaMatrix.dot(a, a) * MaMatrix.dot(b, b)) or 1.0
        return {"angle": math.acos(min(max(MaMatrix.dot(a, b) / size, -1.0), 1.0))}

    def _of_vectorProduct(self, node: MaNode) -> Dict[str, Any]:
        a, b, how = self.three(node, "input1"), self.three(node, "input2"), int(self.number(node, "operation"))
        m = self.matrix(node, "matrix")
        out = list({0: a, 1: [MaMatrix.dot(a, b)] * 3, 2: MaMatrix.cross(a, b), 3: MaMatrix.vector(a, m), 4: MaMatrix.point(a, m)}.get(how, a))
        if self.get(node, "normalizeOutput"):
            size = math.sqrt(MaMatrix.dot(out, out)) or 1.0
            out = [v / size for v in out]
        return self._spread("output", out)

    def _of_choice(self, node: MaNode) -> Dict[str, Any]:
        return {"output": self.get(node, f"input[{int(self.number(node, 'selector'))}]")}

    def _of_floatMath(self, node: MaNode) -> Dict[str, Any]:
        a, b, how = self.number(node, "floatA"), self.number(node, "floatB"), int(self.number(node, "operation"))
        steps = (a + b, a - b, a * b, a / b if b else 0.0, min(a, b), max(a, b), a**b if a > 0 else 0.0)
        return {"outFloat": steps[how] if how < len(steps) else 0.0}

    def _of_pairBlend(self, node: MaNode) -> Dict[str, Any]:
        share, out = self.number(node, "weight"), {}
        turn = int(self.number(node, "rotateMode"))
        for what in ("Translate", "Rotate"):
            for a in self.AXES:
                how = int(self.number(node, f"translate{a}Mode")) if what == "Translate" else turn
                one, two = self.number(node, f"in{what}{a}1"), self.number(node, f"in{what}{a}2")
                out[f"out{what}{a}"] = {1: one, 2: two}.get(how, one + share * (two - one))
        if turn == 0 and int(self.number(node, "rotInterpolation")):
            order = int(self.number(node, "rotateOrder"))
            ends = [MaMatrix.rotation([self.number(node, f"inRotate{a}{i}") for a in self.AXES], order) for i in (1, 2)]
            out.update(self._spread("outRotate", MaMatrix.euler(MaMatrix.slerp(*ends, share), order)))
        return out

    def _of_blendWeighted(self, node: MaNode) -> Dict[str, Any]:
        weighed = set(self.indices(node, "weight"))
        return {
            "output": sum(
                self.number(node, f"input[{i}]") * (self.number(node, f"weight[{i}]") if i in weighed else 1.0)
                for i in self.indices(node, "input")
            )
        }

    def _of_animBlendNodeBase(self, node: MaNode) -> Dict[str, Any]:
        """One animation layer over what is below it, channel by channel."""
        a, b = self.number(node, "weightA", 1.0), self.number(node, "weightB", 1.0)
        rows, out = self.scene.types.rows(node.type), {}
        for name in rows:
            tail = name[len("output") :]
            if not name.startswith("output") or f"inputA{tail}" not in rows or self.scene.children_of(node, name):
                continue
            one, two = self.number(node, f"inputA{tail}"), self.number(node, f"inputB{tail}")
            if node.type == "animBlendNodeAdditiveScale" and one > 0 and two > 0:
                out[name] = one**a * two**b
            else:
                out[name] = a * one + b * two
        return out

    def _of_expression(self, node: MaNode) -> Dict[str, Any]:
        from pythontk.file_utils.ma_file.ma_expression import MaExpression

        key = (node.id, "text")
        if key not in self.still:
            self.still[key] = MaExpression.read(self.stored(node, "internalExpression") or "")
        held = self.still[key]
        if held is None:
            return {}
        inputs = {i: self.number(node, f"input[{i}]") for i in self.indices(node, "input")}
        out = held.run(inputs, self.frame / self.pace, self.frame / self.fps)
        return {f"output[{i}]": float(v) for i, v in (out or {}).items()}

    # ------------------------------------------------------------- key curves
    #: What an ``animCurve``'s values are, by the last letter of its type.
    GIVES = {"A": "angle", "L": "distance", "T": "time"}

    def shown(self, curve: MaNode) -> float:
        """What one of *curve*'s values is, as the scene's own units show it."""
        return {"A": self.angle, "L": self.length}.get(curve.type[10], 1.0)

    def curve(self, node: MaNode) -> MaCurve:
        """The keys of ``animCurve`` *node*."""
        held = self._curves.get(node.id)
        if held is None:
            own = self.scales(node.units)
            into = own["time"] / self.TICKS if node.type[9] == "T" else 1.0
            value = own.get(self.GIVES.get(node.type[10], ""), 1.0)
            pairs = [pair for _i, pair in sorted(self.run(node, "keyTimeValue", 2).items())]
            count, every = len(pairs), int(self.stored(node, "tangentType") or MaCurve.AUTO)

            def kinds(side: str) -> List[int]:
                said = self.run(node, f"keyTan{side}Type", 1)
                return [int(said[i][0]) if i in said else every for i in range(count)]

            def stated(side: str) -> List[Optional[Tuple[float, float]]]:
                xs, ys = (self.run(node, f"keyTan{side}{a}", 1) for a in "XY")
                return [(xs[i][0], ys[i][0]) if i in xs and i in ys else None for i in range(count)]

            held = self._curves[node.id] = MaCurve(
                [x * into for x, _y in pairs], [y * value for _x, y in pairs], kinds("In"), kinds("Out"), stated("In"), stated("Out"),
                bool(self.stored(node, "weightedTangents")),
                (int(self.stored(node, "preInfinity") or 0), int(self.stored(node, "postInfinity") or 0)),
            )  # fmt: skip
        return held

    def run(self, node: MaNode, array: str, width: int) -> Dict[int, List[float]]:
        """The elements of numeric *array*, whichever way the file wrote them."""
        out: Dict[int, List[float]] = {}
        for first, _last, words in node.bulk.get(f"{array}[*]", ()):
            words = list(words)
            try:
                numbers = list(map(float, words))
            except ValueError:  # ``yes``, among them
                numbers = [self.plain(word) for word in words]
            for at in range(0, len(numbers) - width + 1, width):
                out[first + at // width] = numbers[at : at + width]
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
        return float(word)

    def _of_animCurve(self, node: MaNode) -> Dict[str, Any]:
        if node.type[9] == "T":
            source = self.source(node, "input")
            at = (float(self.get(*source) or 0.0) if source else self.frame * self.ticks) / self.TICKS
        else:
            at = self.number(node, "input")
        return {"output": self.curve(node).at(at)}

    def _of_time(self, node: MaNode) -> Dict[str, Any]:
        return {"outTime": self.frame * self.ticks}

    # ---------------------------------------------------------------- curves
    def _of_curveInfo(self, node: MaNode) -> Dict[str, Any]:
        from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape

        source = self.source(node, "inputCurve")
        shape = MaCurveShape.of(self, *source) if source else None
        return {"arcLength": shape.length()} if shape else {}

    def _of_motionPath(self, node: MaNode) -> Dict[str, Any]:
        """Where ``uValue`` stands on the curve, and the turn that follows it there."""
        from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape

        source = self.source(node, "geometryPath")
        shape = MaCurveShape.of(self, *source) if source else None
        if shape is None:
            return {}
        u = self.number(node, "uValue")
        if self.get(node, "fractionMode"):
            u = shape.along(min(max(u, 0.0), 1.0))
        order = int(self.number(node, "rotateOrder"))
        made = {**{f"{axis.lower()}Coordinate": v for axis, v in zip(self.AXES, shape.at(u))}, "rotateOrder": order}
        if self.get(node, "follow"):
            front, up = int(self.number(node, "frontAxis")), int(self.number(node, "upAxis"))
            world_up = self.three(node, "worldUpVector") if int(self.number(node, "worldUpType", 3)) == 3 else [0.0, 1.0, 0.0]

            def axis(at: int, turned: bool) -> List[float]:
                return [(-1.0 if turned else 1.0) * (i == at) for i in range(3)]

            turn = MaMatrix.aimed(
                axis(front, bool(self.get(node, "inverseFront"))), axis(up, bool(self.get(node, "inverseUp"))), shape.at(u, slope=True), world_up
            )
            made.update(self._spread("rotate", MaMatrix.euler(turn, order)))
        return made

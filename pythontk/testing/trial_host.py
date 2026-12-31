# !/usr/bin/python
# coding=utf-8
"""What a :class:`~pythontk.testing.trial.Trial` needs of the application its tool runs in."""

import copy
import math
from contextlib import contextmanager
from typing import (
    Any,
    Callable,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.geo_utils.shape_check import ShapeLimits

#: What a scene holds, by ``(kind, name)``.
Reading = Dict[Tuple[str, str], Any]


@runtime_checkable
class TrialHost(Protocol):
    """The scenes of one application: their conditions as data, and five things done to them.

    A condition's first value is the plain one. The kinds of a reading a host names itself; those in
    ``PLACES`` hold points, in one unit whatever the scene works in, as a flat run of coordinates.
    """

    #: The conditions paired with one another, each with its values.
    CONDITIONS: Mapping[str, Sequence[str]]
    #: Values that cannot meet, with the reason.
    IMPOSSIBLE: Sequence[Tuple[Mapping[str, str], str]]
    #: Values tried one at a time in an otherwise plain scene: a name of ``CONDITIONS`` or one more.
    ALONE: Mapping[str, Sequence[str]]
    #: Those of ``ALONE`` a quick run leaves out.
    SLOW: Set[Tuple[str, str]]
    #: Those names of ``ALONE`` that give a tool what it may not be able to work on (nothing, a camera):
    #: a ``ValueError`` it raises there is an answer, and one it raises anywhere else is a fault.
    MAY_REFUSE: Set[str]
    #: Values that should not change what a tool makes.
    NEUTRAL: Mapping[str, Sequence[str]]
    #: The scene those are told in: turned and off its pivot, since at rest a wrong frame or unit
    #: changes nothing.
    AWRY: Mapping[str, str]
    #: The kinds of a reading that say where things stand.
    PLACES: Set[str]
    #: What a tool can be asked to keep: from the objects given and the check's limits (``None`` for its
    #: own), before it runs, to what became of it, asked after: an ``Issue`` for each fault, whose code
    #: is the same in every scene, or a sentence.
    CHECKS: Mapping[str, Callable[[List[str], Any], Callable[[], Sequence[Union[str, Issue]]]]]

    def session(self) -> Any:
        """A context the trial runs in: refuses to replace a person's scene, puts settings back."""

    def build(self, scene: Mapping[str, str]) -> List[str]:
        """A new scene of these conditions (every one of ``CONDITIONS`` named), nothing in it to undo.
        Returns the names of the objects a tool is given."""

    def read(self) -> Reading:
        """All that a tool could change. Numbers an undo may round come as arrays of floats, alone or in
        a tuple: two of those are one to within a thousandth, and all else is one only where it is equal."""

    def owned(self, given: Sequence[str]) -> Set[Tuple[str, str]]:
        """The keys of a reading that are the given objects' own, so a tool may change them."""

    def act(self, tool: Callable[[List[Any]], Any], given: Sequence[str]) -> Any:
        """Call *tool* with the objects named in *given*, as a click does: what it leaves to undo, one step,
        many or none, is its own doing. Only an application that keeps no steps makes one of the call."""

    def undo(self) -> None:
        """Undo one step, as a person would once."""


class PureTrialHost:
    """A scene of plain dicts: the trial's default host, and the one its own tests break tools in.

    An object is ``{"at": [x, y, z], "points": [[x, y, z], ...], "locked": bool}``, its lengths in the
    scene's unit. As in an application, a tool is given names alone: a subclass that keeps itself where the
    tool can find it (on its class) is how the tool reaches ``objects``.
    """

    CONDITIONS = {
        "held": ("free", "locked"),
        "data": ("own", "shared"),
        "name": ("unique", "same name"),
        "scale": ("even", "mirrored"),
        "unit": ("cm", "m"),
        "count": ("one", "two"),
    }
    IMPOSSIBLE = (({"data": "shared", "scale": "mirrored"}, "a shared mesh here has no scale of its own"),)
    ALONE = {"given": ("nothing", "a name that is gone"), "mesh": ("dense",)}
    SLOW = {("mesh", "dense")}
    MAY_REFUSE = {"given"}
    NEUTRAL = {"unit": ("m",), "name": ("same name",)}
    AWRY = {"scale": "mirrored"}
    PLACES = {"points"}
    _CM = {"cm": 1.0, "m": 100.0}

    def __init__(self):
        self.objects: Dict[str, dict] = {}
        self.unit = "cm"
        self.steps: List[dict] = []
        self.CHECKS = {"shape": self._keeps_shape}

    @contextmanager
    def session(self) -> Iterator[None]:
        yield

    def _box(self, x: float, mirrored: bool = False, points: int = 8) -> dict:
        per = 1.0 / self._CM[self.unit]
        side = -1 if mirrored else 1
        corners = [[side * (i & 1), i >> 1 & 1, i >> 2] for i in range(points)]
        return {"at": [x * per, per, 0.0], "points": [[v * per for v in p] for p in corners], "locked": False}

    def build(self, scene: Mapping[str, str]) -> List[str]:
        self.unit = scene["unit"]
        box = self._box(3, scene["scale"] == "mirrored", 4000 if scene.get("mesh") == "dense" else 8)
        box["locked"] = scene["held"] == "locked"
        self.objects = {"bystander": self._box(20), "box": box}
        given = ["box"]
        if scene["data"] == "shared":
            self.objects["twin"] = {"at": [-9 * box["at"][1], 0.0, 0.0], "points": box["points"], "locked": False}
        if scene["name"] == "same name":
            self.objects["other|box"] = self._box(-5)
        if scene["count"] == "two":
            self.objects["more"] = self._box(12)
            given.append("more")
        self.steps = []
        return {"nothing": [], "a name that is gone": ["gone"]}.get(scene.get("given", ""), given)

    def read(self) -> Reading:
        cm = self._CM[self.unit]
        reading: Reading = {}
        for name, held in self.objects.items():
            reading["object", name] = (tuple(round(v * cm, 3) for v in held["at"]), held["locked"])
            reading["points", name] = tuple(
                round((a + v) * cm, 3) for point in held["points"] for a, v in zip(held["at"], point)
            )
        return reading

    def owned(self, given: Sequence[str]) -> Set[Tuple[str, str]]:
        names = {name for name in given if name in self.objects}
        shared = {
            name for name, held in self.objects.items() if any(held["points"] is self.objects[n]["points"] for n in names)
        }
        return {("object", name) for name in names} | {("points", name) for name in names | shared}

    def act(self, tool: Callable[[List[Any]], Any], given: Sequence[str]) -> Any:
        self.steps.append(copy.deepcopy(self.objects))
        return tool(list(given))

    def undo(self) -> None:
        self.objects = self.steps.pop()

    def _keeps_shape(self, given: List[str], limits: Optional[ShapeLimits] = None) -> Callable[[], List[str]]:
        """The points of each object, none farther off than ``limits.stray`` percent of its size (of
        *limits* that alone is read here); not at all when ``None``."""
        before = {name: copy.deepcopy(self.objects[name]["points"]) for name in given if name in self.objects}
        most = 0.0 if limits is None else math.inf if limits.stray is None else limits.stray / 100

        def after() -> List[str]:
            gone = [f"{name} is gone" for name in before if name not in self.objects]
            return gone + [
                f"{name} has another shape"
                for name, points in before.items()
                if name in self.objects and self._far(self.objects[name]["points"], points) > most * self._size(points)
            ]

        return after

    @staticmethod
    def _size(points: List[List[float]]) -> float:
        return math.dist(*([edge(axis) for axis in zip(*points)] for edge in (min, max)))

    @staticmethod
    def _far(some: List[List[float]], others: List[List[float]]) -> float:
        if len(some) != len(others):
            return math.inf
        return max((abs(a - b) for one, other in zip(some, others) for a, b in zip(one, other)), default=0)

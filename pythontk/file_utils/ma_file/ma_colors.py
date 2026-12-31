# !/usr/bin/python
# coding=utf-8
"""The color a node of a ``.ma`` is drawn in (:class:`MaColors`): what tells the controls of a rig apart."""

import ctypes
import math
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

from pythontk.core_utils.aces_view import AcesView
from pythontk.core_utils.color import Color
from pythontk.file_utils.ma_file.ma_text import MaNode

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval

Shown = Tuple[float, ...]


class PlayedColor(NamedTuple):
    """How a color plays (:meth:`MaColors.plays`): the number of one of *colors*, by a formula.

    Attributes:
        formula: What the number is, in Python's words, of the names *reads* gives; ``""`` where no
            choice among colors plays it.
        reads: ``{name: (the node, its plug)}``: each a setting that is keyed or driven, a display
            layer's own where the layer says it.
        colors: What each number is, a number between two the nearer, up from half way.
        lit: The settings it plays by that no choice among colors tells: an RGB that moves.
    """

    formula: str
    reads: Dict[str, Tuple[MaNode, str]]
    colors: Tuple[Optional[Shown], ...]
    lit: Tuple[str, ...] = ()


class MaColors:
    """What Maya draws a control in, worked out from the file, and the settings that say a color.

    A color here is what the screen shows: three sRGB numbers, 0 to 1, whatever the setting that gives
    it. That is what two apps can agree on: an index is a place in a table, and an RGB of Maya's is light,
    which the scene's own view turns into what is seen.

    The law, measured in Maya 2025 (``tests/fixtures/ma_colors``):

    - The *Drawing Override* in force that is nearest says it all, up from the shape through its transform and
      each group or joint above. One that is on with no color of its own (index 0) says there is none, and
      nothing farther is asked; one that is off is passed over. A display layer is the override of each
      node it draws.
    - Where that says none, the *Wireframe Color* (the object color) of what is drawn, its shape's or the
      joint's, and no other's.
    - An override that draws a *Template* or a *Reference* draws it in Maya's own gray or black, whatever its color.
    - An index is a color of the screen: Maya undoes its view for it. An RGB is light in the rendering
      space, seen through the view.

    What a color from elsewhere is written as (:meth:`give`): the drawing override of the shape, by RGB, which
    is what a rigger sets, and what every group's gives way to; on a joint that draws itself, its
    wireframe color, for a joint's override would color all it holds. Not the wireframe color for both: any
    group's override hides it. Nor the nearest index: it would be another color. One shape drawn at several
    places in several colors has each on the transform over it (:meth:`give_place`), as Maya has no other
    place for it.

    A node that says of its color just that, to the digit, says nothing the color does not (:meth:`plain`):
    what holds the color need keep none of it. So it is written by digits that come back the same from what
    holds it, in as many bits as that has (:meth:`written`).

    Example:
        >>> colors = MaColors(MaEval(text))
        >>> colors.of(text.find("handShape")[0])   # index 6
        (0.0, 0.0, 1.0)
        >>> colors.give(text.find("footShape")[0], (0.9, 0.1, 0.1))
    """

    #: Maya's own colors by their index, as made (a person's are a preference of theirs, in no file); 0 is
    #: no color. The last eight are the *User Defined* ones the wireframe color's index counts from.
    PALETTE: Tuple[Optional[Shown], ...] = (
        None, (0.0, 0.0, 0.0), (0.25, 0.25, 0.25), (0.6, 0.6, 0.6), (0.608, 0.0, 0.157), (0.0, 0.016, 0.376), (0.0, 0.0, 1.0), (0.0, 0.275, 0.098),
        (0.149, 0.0, 0.263), (0.784, 0.0, 0.784), (0.541, 0.282, 0.2), (0.247, 0.137, 0.122), (0.6, 0.149, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
        (0.0, 0.255, 0.6), (1.0, 1.0, 1.0), (1.0, 1.0, 0.0), (0.392, 0.863, 1.0), (0.263, 1.0, 0.639), (1.0, 0.69, 0.69), (0.894, 0.675, 0.475),
        (1.0, 1.0, 0.388), (0.0, 0.6, 0.329),
        (0.8549, 0.56863, 0.42745), (0.87843, 0.78431, 0.30588), (0.63529, 0.81176, 0.27843), (0.23137, 0.75686, 0.58039),
        (0.2549, 0.81961, 0.72549), (0.22745, 0.61569, 0.80784), (0.61176, 0.41961, 0.80784), (0.80784, 0.34902, 0.6549),
    )  # fmt: skip
    #: The first of the wireframe color's own.
    USER = 24
    #: The settings of an override: whether it is in force, whether it is by RGB, its index, its RGB.
    ENABLED, BY_RGB, INDEX, RGB = "overrideEnabled", "overrideRGBColors", "overrideColor", "overrideColorRGB"
    OVERRIDE = (ENABLED, BY_RGB, INDEX, RGB)
    #: How it draws what it is on: by its color, but as a template or a reference.
    DISPLAY = "overrideDisplayType"
    #: All else an override says of how it draws, at what says nothing.
    PLAIN = {DISPLAY: 0, "overrideLevelOfDetail": 0, "overrideShading": 1, "overrideTexturing": 1, "overridePlayback": 1, "overrideVisibility": 1}
    #: The wireframe color: which of the two says it (none, 1, 2), its index, its RGB.
    USED, OBJECT_INDEX, WIRE = "useObjectColor", "objectColor", "wireColorRGB"
    #: Each setting that chooses among colors (:meth:`plays`), and what a display layer calls those it has.
    CHOICES = (ENABLED, BY_RGB, INDEX, DISPLAY, USED, OBJECT_INDEX)
    LAYER = ("enabled", "overrideRGBColors", "color", "displayType")
    #: The views, by what their names begin with: the ACES one, and those that change no number. Any other
    #: is told as Maya's *Un-tone-mapped*, the light itself as sRGB: near, for one that maps tones its own way.
    ACES, AS_IT_IS = "ACES", "Raw"
    #: How near two colors are the same to an eye: half a step of a screen's.
    NEAR = 0.5 / 255.0

    def __init__(self, values: "MaEval"):
        self.text, self.values = values.scene, values
        self._view: Optional[Tuple[str, str]] = None
        self._written: Dict[Any, Shown] = {}  # :meth:`written`, which a rig asks of a few colors, over and over

    # ------------------------------------------------------------------ what a node is drawn in
    def of(self, node: MaNode, way: Sequence[int] = ()) -> Optional[Shown]:
        """What *node*, a shape or a joint, is drawn in at this frame, at the place *way* leads down to
        (``MaText.chains``; the first, of one that has several); ``None`` for no color of its own: as its
        type is by default."""
        values, by = self.values, self.override(node, way)
        if by is not None:
            if values.number(by, self.DISPLAY):
                return None
            held = self._told(by, bool(values.get(by, self.BY_RGB)), self.INDEX, self.RGB, 0)
            if held is not None:
                return held
        return self._own(node)

    def override(self, node: MaNode, way: Sequence[int] = ()) -> Optional[MaNode]:
        """The node whose drawing override says how *node* is drawn: the nearest one in force."""
        return next((at for at in self.above(node, way) if self.values.get(at, self.ENABLED)), None)

    def above(self, node: MaNode, way: Sequence[int] = ()) -> List[MaNode]:
        """*node* and each it hangs under, up from it."""
        return [self.text.nodes[uid] for uid in reversed(way or self.text.chains(node.id)[0])]

    def over(self, node: MaNode, way: Sequence[int] = ()) -> List[MaNode]:
        """What may color *node*, a shape or a joint, from beyond it and the transform it is on: each that
        is over those, and each display layer that draws any."""
        ups = self.above(node, way)
        layers = [self.text.nodes[up.sources["drawOverride"][0]] for up in ups if "drawOverride" in up.sources]
        return [*ups[1 if self.text.is_a(node, "transform") else 2 :], *layers]

    def giver(self, node: MaNode, way: Sequence[int] = ()) -> Optional[MaNode]:
        """Which of those (:meth:`over`) *node* has its color of; ``None`` where that is its own."""
        by = self.override(node, way)
        if by is None or not self._colored(by):
            return None
        layer = by.sources.get("drawOverride")
        held = self.text.nodes[layer[0]] if layer is not None else by
        return held if held in self.over(node, way) else None

    def says(self, node: MaNode, way: Sequence[int] = (), giver: str = "") -> bool:
        """Whether what gave *node* its color may still say it: whether what is over it called *giver* is
        (:meth:`giver`), or, by none, whether it or the transform it is on sets anything of a color."""
        if giver:
            return giver in {over.name for over in self.over(node, way)}
        own = self.above(node, way)[: 1 if self.text.is_a(node, "transform") else 2]
        plugs = (*self.OVERRIDE, self.USED, self.OBJECT_INDEX, self.WIRE)
        return any(part in at.values or part in at.sources for at in own for plug in plugs for part in (plug, *self.text.children_of(at, plug)))

    def plays(self, node: MaNode, way: Sequence[int] = ()) -> Optional[PlayedColor]:
        """How the color of *node* (:meth:`of`) plays, as a choice another app can work out: which
        override is in force and what it says, by whatever keys or drives each of its settings;
        ``None`` where it is one color all along."""
        reads: Dict[str, Tuple[MaNode, str]] = {}
        colors: List[Optional[Shown]] = list(self.PALETTE)
        lit: Dict[int, str] = {}

        # A choice is a color's number (0: none); ``(a setting, a test, what it is, what else)``; or
        # ``(a setting, the first number it counts from, what it is at none)``.
        def read(at: MaNode, plug: str) -> str:
            by = self.values.source(at, plug)
            held = by if by is not None and by[0].type in self.values.LAYERS else (at, plug)  # a layer's own
            name = next((name for name, one in reads.items() if one == held), f"v{len(reads)}")
            reads[name] = held
            return name

        def either(at: MaNode, plug: str, on: Callable[[], Any], off: Callable[[], Any]) -> Any:
            if not self.moves(at, plug):
                return on() if self.values.number(at, plug) else off()
            a, b = on(), off()
            return a if a == b else (read(at, plug), "", a, b)

        def index(at: MaNode, plug: str, first: int, none: Any) -> Any:
            if self.moves(at, plug):
                return (read(at, plug), first, none)
            number = int(self.values.number(at, plug) + first + 0.5)
            return none if number == 0 else number if number < len(self.PALETTE) else 0

        def light(at: MaNode, plug: str) -> int:
            colors.append(self.seen(self.values.three(at, plug)))
            if self.moves(at, plug):
                lit[len(colors) - 1] = plug
            return len(colors) - 1

        def own() -> Any:
            first, second = (lambda: index(node, self.OBJECT_INDEX, self.USER, 0)), (lambda: light(node, self.WIRE))
            if self.moves(node, self.USED):
                used = read(node, self.USED)
                return (used, " >= 0.5", (used, " >= 1.5", second(), first()), 0)
            return {1: first, 2: second}.get(int(self.values.number(node, self.USED)), lambda: 0)()

        def says(at: MaNode) -> Any:
            hue = lambda: either(at, self.BY_RGB, lambda: light(at, self.RGB), lambda: index(at, self.INDEX, 0, own()))  # noqa: E731
            return either(at, self.DISPLAY, lambda: 0, hue)

        asked: List[MaNode] = []  # each that may be in force, from the nearest
        for at in self.above(node, way):
            force = self.moves(at, self.ENABLED)
            if force or self.values.get(at, self.ENABLED):
                asked.append(at)
            if asked and asked[-1] is at and not force:
                break
        choice = own() if not asked or self.moves(asked[-1], self.ENABLED) else says(asked.pop())
        for at in reversed(asked):
            choice = either(at, self.ENABLED, lambda at=at: says(at), lambda choice=choice: choice)

        def told(choice: Any) -> Tuple[str, List[Any]]:
            """The formula of *choice*, and each it may come to."""
            if isinstance(choice, int):
                return str(choice), [choice]
            name, test, *rest = choice
            if isinstance(test, int):
                none, ends = told(rest[0])
                counted = f"({name} + {test})" if test else name
                return (counted if rest[0] == 0 else f"({counted} if {name} >= 0.5 else {none})"), [*ends, name]
            (a, ends), (b, more) = map(told, rest)
            return f"({a} if {name}{test} else {b})", ends + more

        formula, ends = told(choice)
        left = tuple(sorted({lit[end] for end in ends if end in lit}))
        if not left and len({colors[end] if isinstance(end, int) else end for end in ends}) < 2:
            return None
        formula = "" if isinstance(choice, int) else formula
        return PlayedColor(formula, {name: held for name, held in reads.items() if name in re.findall(r"v\d+", formula)}, tuple(colors), left)

    def moves(self, node: MaNode, plug: str) -> bool:
        """Whether keys or a wire set *plug* of *node*, or a number of it: of a display layer, only
        what plays the layer's own."""
        for part in (plug, *self.text.children_of(node, plug)):
            by = self.values.source(node, part)
            if by is not None and (by[0].type not in self.values.LAYERS or self.values.source(*by) is not None):
                return True
        return False

    def _own(self, node: MaNode) -> Optional[Shown]:
        """The wireframe color of *node*, its own."""
        used = int(self.values.number(node, self.USED))
        return self._told(node, used == 2, self.OBJECT_INDEX, self.WIRE, self.USER) if used else None

    def _told(self, node: MaNode, by_rgb: bool, index: str, rgb: str, first: int) -> Optional[Shown]:
        if by_rgb:
            return self.seen(self.values.three(node, rgb))
        return self.indexed(self.values.number(node, index) + first)

    @classmethod
    def indexed(cls, index: float) -> Optional[Shown]:
        """The color of *index*, keyed numbers between two as the nearer, up from half way."""
        at = int(index + 0.5)
        return cls.PALETTE[at] if 0 < at < len(cls.PALETTE) else None

    @classmethod
    def same(cls, a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> bool:
        """Whether *a* and *b* are one color to an eye (:attr:`NEAR`), or both none."""
        return a is b if a is None or b is None else all(abs(x - y) <= cls.NEAR + 1e-6 for x, y in zip(a, b))

    # ------------------------------------------------------------------ an RGB, and what is seen of it
    def seen(self, light: Sequence[float]) -> Shown:
        """What the screen shows of the RGB *light* a node of this file holds, as Maya holds it, in single precision."""
        light = self._single(light)
        view, space = self._viewed()
        if view.startswith(self.ACES):
            return tuple(AcesView.shown(self._in(light, space, "ACEScg")))
        if view.startswith(self.AS_IT_IS):
            return tuple(min(max(float(v), 0.0), 1.0) for v in light)
        return Color.srgb_from_linear([min(v, 1.0) for v in self._in(light, space, self.REC709)])

    def light(self, seen: Sequence[float]) -> Shown:
        """The RGB a node of this file holds to be *seen* so (:meth:`seen`): the nearest there is, where
        its view shows none quite so (through the ACES one, a yellow a shade darker than a pure one)."""
        view, space = self._viewed()
        if view.startswith(self.ACES):
            return tuple(self._in(AcesView.scene(seen), "ACEScg", space))
        if view.startswith(self.AS_IT_IS):
            return tuple(float(v) for v in seen)
        return tuple(self._in(Color.linear_from_srgb(seen), self.REC709, space))

    #: How many times :meth:`written` asks for the next color, one that comes back as none it was written by.
    TRIES = 8

    def written(self, seen: Sequence[float], held: Callable[[Shown], Shown] = tuple) -> Shown:
        """The RGB a color is written as that an app is to hold and tell as *seen*: *held* gives what it tells of a
        color it was given, in the bits it has. It is the :meth:`light` of it by the fewest digits that give
        that very color again: the six an app of single precision is sure of (``MaText.typed``), counted from
        the first of the largest, for what a small one has past those is the error of the large; else the eight
        a file of Maya's has. Where neither does, by six digits of the nearest color that is its own again. So a
        number typed in Maya that the app can show is written as it was typed, and what is written lands and is
        written so once more."""
        key = tuple(seen), held
        if key not in self._written:
            self._written[key] = self._digits(*key)
        return self._written[key]

    def _digits(self, seen: Shown, held: Callable[[Shown], Shown]) -> Shown:
        def six(color: Shown) -> Shown:
            light = self.light(color)
            most = max(map(abs, light))
            return tuple(round(v, 5 - math.floor(math.log10(most))) for v in light) if most else light

        first = six(seen)
        for numbers in (first, tuple(float(f"{v:.8g}") for v in self._single(self.light(seen)))):
            if held(self.seen(numbers)) == seen:
                return numbers
        for _ in range(self.TRIES):
            first, last = six(held(self.seen(first))), first
            if first == last:
                break
        return first

    @staticmethod
    def _single(numbers: Sequence[float]) -> Shown:
        return tuple(ctypes.c_float(v).value for v in numbers)

    REC709 = "scene-linear Rec.709-sRGB"

    def _viewed(self) -> Tuple[str, str]:
        """``(the view the scene is seen through, the space its colors are in)``; one that changes no
        number where Maya manages no color. A file that says neither has what Maya starts with."""
        if self._view is None:
            node = next((node for node in self.text.nodes.values() if node.type == "colorManagementGlobals"), None)
            told = (lambda name: self.values.get(node, name)) if node is not None else {"cmEnabled": True}.get
            view = str(told("viewTransformName") or self.ACES) if told("cmEnabled") else self.AS_IT_IS
            self._view = view, str(told("workingSpaceName") or "ACEScg")
        return self._view

    @staticmethod
    def _in(light: Sequence[float], space: str, to: str) -> List[float]:
        """*light* of *space* in the space *to*; as it is for one that is no known scene-linear one."""
        import numpy as np

        from pythontk.img_utils._img_utils import ImgUtils

        try:
            return [float(v) for v in ImgUtils.convert_scene_linear(np.asarray(light, dtype=float), space, to)]
        except KeyError:
            return [float(v) for v in light]

    # ------------------------------------------------------------------ a color from elsewhere
    def give(self, node: MaNode, seen: Optional[Sequence[float]], way: Sequence[int] = (), held: Callable[[Shown], Shown] = tuple) -> None:
        """Have *node*, a shape or a joint that draws itself, be drawn in the color *seen* at the place
        *way* leads down to, by the numbers it is :meth:`written` as; ``None``: in none of its own, whatever
        is above it says. A display layer that drew it by its own lets go of it, and what played its color
        plays it no more."""
        joint = self.text.is_a(node, "transform")
        if seen is None:
            if self.values.number(node, self.USED) or self.moves(node, self.USED):
                self._put(node, {self.USED: 0})
            if self.of(node, way) is not None or self.plays(node, way) is not None:
                self._put(node, {self.ENABLED: True, self.BY_RGB: 0, self.INDEX: 0})
            return
        by = self.override(node, way) if joint else None
        # A joint's override where what is over it has a color; and none on one that blinks by it.
        wire = joint and (by is None or not self._colored(by)) or self.moves(node, self.ENABLED) and not self.values.get(node, "overrideVisibility")
        self._put(node, self._says(seen, held, wire))

    def plain(self, node: MaNode, seen: Sequence[float], way: Sequence[int] = (), held: Callable[[Shown], Shown] = tuple) -> Tuple[str, ...]:
        """The settings by which *node*, at the place *way* leads down to, says its color, where :meth:`give`
        would set just those, to the digit, on one that says none; ``()`` where the file says more than the
        color *seen* tells: other numbers, or an index; another setting of the override; one that keys, a wire
        or a layer sets, or that is locked; a color of what is over it; or a place beside this one."""
        family = (*self.OVERRIDE, *self.PLAIN, self.USED, self.OBJECT_INDEX, self.WIRE)
        parts = {plug: (plug, *self.text.children_of(node, plug)) for plug in family}
        if "drawOverride" in node.sources or any(part in node.sources or node.flags.get(part) for each in parts.values() for part in each):
            return ()
        if len(self.text.chains(node.id)) > 1 or any(self.moves(at, self.ENABLED) or self.values.get(at, self.ENABLED) and self._colored(at) for at in self.above(node, way)[1:]):
            return ()
        says = self._says(seen, held, self.text.is_a(node, "transform"))
        if {plug for plug, each in parts.items() if any(part in node.values for part in each)} != set(says):
            return ()
        said = {plug: self.values.three(node, plug) if isinstance(value, tuple) else (self.values.number(node, plug),) for plug, value in says.items()}
        return tuple(says) if all(self._single(said[plug]) == self._single(value if isinstance(value, tuple) else (value,)) for plug, value in says.items()) else ()

    def _says(self, seen: Sequence[float], held: Callable[[Shown], Shown], wire: bool = False) -> Dict[str, Any]:
        """The settings that say the color *seen*: of a wireframe color where it is by the *wire*, else of an override."""
        numbers = self.written(seen, held)
        return {self.USED: 2, self.WIRE: numbers} if wire else {self.ENABLED: True, self.BY_RGB: True, self.RGB: numbers}

    def give_place(self, node: MaNode, seen: Optional[Sequence[float]], said: Optional[Dict[str, Any]] = None, held: Callable[[Shown], Shown] = tuple) -> bool:
        """Have what the transform *node* holds be drawn in *seen*, or in none, by its own override, or by
        what *said* does, the shape's: the way to tell a shape's places apart, for what the shape says is said
        of each (:meth:`free`). ``False`` where a display layer has that override, or something blinks by
        it: it stays as it is."""
        if "drawOverride" in node.sources or self.moves(node, self.ENABLED):
            return False
        self._put(node, said or ({self.ENABLED: True, self.BY_RGB: 0, self.INDEX: 0} if seen is None else self._says(seen, held)))
        return True

    def free(self, shape: MaNode) -> Optional[Dict[str, Any]]:
        """Have *shape* say no color of its own, for each of its places to (:meth:`give_place`). Returns
        what it said of one by its override, empty where it said none; ``None``
        where that plays, or says more than a color, and stays."""
        force = self.values.get(shape, self.ENABLED)
        if any(self.moves(shape, plug) for plug in (*self.OVERRIDE, self.USED)) or force and any(self.values.number(shape, plug, value) != value for plug, value in self.PLAIN.items()):
            return None
        said = {}
        if force:
            said = {self.ENABLED: True, self.BY_RGB: bool(self.values.get(shape, self.BY_RGB)), self.INDEX: int(self.values.number(shape, self.INDEX))}
            if said[self.BY_RGB]:
                said[self.RGB] = tuple(self.values.three(shape, self.RGB))
            self._put(shape, {self.ENABLED: False})
        if self.values.number(shape, self.USED):
            self._put(shape, {self.USED: 0})
        return said

    def _colored(self, by: MaNode) -> bool:
        return bool(self.values.get(by, self.BY_RGB) or self.values.number(by, self.INDEX) or self.values.number(by, self.DISPLAY))

    def _put(self, node: MaNode, said: Dict[str, Any]) -> None:
        """Set each plug of *said*, which nothing plays then. An override switched on says a color and no
        more: what else it holds came into force with it."""
        if self.ENABLED in said and "drawOverride" in node.sources:
            self.text.unwire([(node, "drawOverride")])
            self.values.forget(wires=True)
        if said.get(self.ENABLED):
            on = self.values.get(node, self.ENABLED) and not self.moves(node, self.ENABLED)
            rest = {self.DISPLAY: 0} if on else self.PLAIN
            said = {**{plug: value for plug, value in rest.items() if self.values.number(node, plug, value) != value or self.moves(node, plug)}, **said}
        wired = [(node, part) for plug in said for part in (plug, *self.text.children_of(node, plug)) if part in node.sources]
        if wired:
            self.text.unwire(wired)
        for name, value in said.items():
            if isinstance(value, tuple):
                self.text.put(node, name, *value, kind="double3")  # as what rides is, which this takes the place of
            else:
                self.text.put(node, name, value)
        self.values.forget(wires=True)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

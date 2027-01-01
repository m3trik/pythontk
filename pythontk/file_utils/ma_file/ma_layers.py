# !/usr/bin/python
# coding=utf-8
"""Maya's animation layers: how each plays over what is below it, read and written (:class:`MaLayers`)."""

import math
from functools import cached_property
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.file_utils.ma_file.ma_quaternions import MaQuaternions
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.placed_nodes import AnimationLayer
from pythontk.math_utils.key_curve import KeyCurve

#: What a layer, or the scene's own animation under them all, gives a channel: keys, or a number.
Given = Union[KeyCurve, float]


class MaLayers:
    """The animation layers of a scene of text. Maya puts a blend node (``animBlendNode*``) on
    a channel for each layer it is in, which takes what is below it and what the layer gives,
    each as much as the layer's node says.

    The laws (:meth:`weights`, :meth:`blended`, :meth:`turned`) are Maya 2025's, measured
    (``tests/test_ma_measured.py``); ``MaEval`` plays them.

    Example:
        >>> layers = MaLayers(MaEval(scene))
        >>> [layer.name for layer in layers.held.values()]  # from the lowest up
        >>> layers.of(cube, "translateX")  # [(None, its own), (a layer, what that gives), ...]
    """

    #: What Maya calls the layer under them all, which holds the scene's own keys (:meth:`base`).
    BASE = "BaseAnimation"
    #: What the type of every node that puts a layer over a channel is led by.
    BLEND = "animBlendNode"
    #: Blend nodes that give what the layer has, whole, wherever it plays at all.
    CHOOSE = frozenset(("animBlendNodeBoolean", "animBlendNodeEnum"))
    #: Blend nodes of whole numbers, which cut what they give toward zero.
    WHOLE = frozenset(("animBlendNodeAdditiveI16", "animBlendNodeAdditiveI32"))
    TURNS, SIZES = "animBlendNodeAdditiveRotation", "animBlendNodeAdditiveScale"
    #: The blend node of a channel, by its attribute's type; a transform's three turns share one.
    BLENDS = {
        "distance": "animBlendNodeAdditiveDL", "angle": "animBlendNodeAdditiveDA", "Float": "animBlendNodeAdditiveF", "Boolean": "animBlendNodeBoolean",
        "enum": "animBlendNodeEnum", "Short": "animBlendNodeAdditiveI16", "Byte": "animBlendNodeAdditiveI16", "Int": "animBlendNodeAdditiveI32",
        "Long": "animBlendNodeAdditiveI32", "time": "animBlendNodeTime",
    }  # fmt: skip

    #: Every blend node.
    NODES = frozenset(("animBlendNodeBase", "animBlendNodeAdditive", TURNS, SIZES, *BLENDS.values()))

    # ------------------------------------------------------------------ how they play
    @staticmethod
    def weights(said: Callable[[str], float], soloed: bool = False) -> Dict[str, Any]:
        """What a layer's node gives its blend nodes: how much of what is below it
        (``backgroundWeight``), how much of its own (``foregroundWeight``).

        Parameters:
            said: What each attribute of the node holds, by its long name.
            soloed: Whether a layer right under it is played alone."""
        weight, mute = said("weight"), bool(said("mute") or said("parentMute") or said("siblingSolo") and not said("solo"))
        over = bool(said("override"))
        return {
            "childsoloed": soloed,
            "outMute": mute,
            "foregroundWeight": 0.0 if mute else weight * said("parentWeight"),
            "backgroundWeight": 1.0 if mute or not over else 1.0 - weight if said("passthrough") else 0.0,
            "outRotationAccumulationMode": 0 if not said("rotationAccumulationMode") else 2 if over else 1,
        }

    @classmethod
    def blended(cls, kind: str, below: float, own: float, a: float, b: float, multiplies: bool = False) -> float:
        """What a blend node of type *kind* makes of one number: *a* of what is *below*, *b* of
        the layer's *own*; *multiplies*, each to the power of its share."""
        if kind in cls.CHOOSE:
            return own if b else below if a else 0.0
        if multiplies:
            value = math.prod(math.copysign(abs(v) ** by, v) if by else 1.0 for v, by in ((below, a), (own, b)))
        else:
            value = a * below + b * own
        return float(int(value)) if kind in cls.WHOLE else value

    @classmethod
    def turned(cls, below: Sequence[float], own: Sequence[float], a: float, b: float, mode: int, order: int) -> List[float]:
        """The angles (radians, in rotate *order*) a turn's blend node gives by its accumulation
        *mode*: 0, axis by axis; 1, the layer's turn, then the one below, each its share of the
        way; 2, the way from the one below to the layer's."""
        if not mode:
            return [a * one + b * two for one, two in zip(below, own)]
        still = [0.0, 0.0, 0.0, 1.0]

        def made(kind: str, *parts: Sequence[float], at: float = 0.0, way: int = 1) -> List[float]:
            named = dict(zip(MaQuaternions.reads(kind), (*(v for part in parts for v in part), at)))
            return [RigExpr.value(MaQuaternions.given(kind, attr, order, way), named) for attr in MaQuaternions.outputs(kind)]

        one, two = made("eulerToQuat", below), made("eulerToQuat", own)
        if mode == 1:
            held = made("quatProd", made("quatSlerp", still, two, at=b), made("quatSlerp", still, one, at=a))
        elif not a:
            held = made("quatSlerp", still, two, at=b)
        else:
            held = made("quatSlerp", one, two, at=b / (a + b), way=0)
        return made("quatToEuler", held)

    # ------------------------------------------------------------------ what a file holds
    #: What :class:`~pythontk.AnimationLayer` says of a layer by its own words, and what Maya
    #: works out of the layers around it.
    STATED = frozenset(("override", "weight", "lock", "parentWeight", "parentMute", "siblingSolo", "childsoloed"))
    #: What the layer that holds a layer is called, where that is not the scene's base.
    PARENT = "parentLayer"

    def __init__(self, values: Any):
        """
        Parameters:
            values: What the scene's plugs hold (``MaEval``)."""
        self.values, self.scene = values, values.scene
        #: ``{the id of its node: the layer}`` from the lowest up, each before those under it.
        #: One Maya weighs as no other app does (:meth:`_weighs`) is ``None``.
        self.held: Dict[int, Optional[AnimationLayer]] = {}
        self._base = self.base(self.scene)
        nodes = [node for node in self.scene.nodes.values() if node.type == "animLayer"]
        kids = {node.id: self._under(node) for node in nodes}
        under = {kid.id for held in kids.values() for kid in held}
        for root in (node for node in nodes if node.id not in under):
            for top in kids[root.id] if root is self._base else [root]:
                self._read(top, None, kids)

    @staticmethod
    def base(scene: Any) -> Optional[MaNode]:
        """The layer under them all: the first of *scene* that no layer holds, whatever it is called
        (measured in Maya 2025: one of a namespace, and one a person named). A file that is referenced
        brings its own, which comes before the scene's and is under none: of several, the one in the
        fewest namespaces."""
        nodes = {node.id: node for node in scene.nodes.values() if node.type == "animLayer"}
        tops = (node for node in nodes.values() if node.sources.get("parentWeight", (None,))[0] not in nodes)
        return min(tops, key=lambda node: node.name.count(":"), default=None)

    @classmethod
    def says(cls, values: Any, node: MaNode, name: str, value: Any) -> bool:
        """Whether the layer *node* holds *value*, which another app keeps of it as *name*
        (``AnimationLayer.own``): a setting of its own, or the layer it is in."""
        if name != cls.PARENT:
            return values.is_setting(node, name)
        above = values.source(node, "parentWeight")
        return above is not None and MaText.given(above[0]) == value

    def _under(self, node: MaNode) -> List[MaNode]:
        wired = (self.values.source(node, f"childrenLayers[{i}]") for i in self.values.indices(node, "childrenLayers"))
        return [source[0] for source in wired if source is not None]

    def _read(self, node: MaNode, above: Optional[MaNode], kids: Mapping[int, List[MaNode]]) -> None:
        self.held[node.id] = self._told(node, above)
        for kid in kids[node.id]:
            self._read(kid, node, kids)

    def _told(self, node: MaNode, above: Optional[MaNode]) -> Optional[AnimationLayer]:
        """The layer of *node*, which the layer *above* holds, as it plays."""
        values = self.values
        weight = self._weighs(node, above)
        if weight is None:
            return None
        over, mute = bool(values.get(node, "override")), bool(values.get(node, "outMute"))
        how = AnimationLayer.REPLACE if over else AnimationLayer.COMBINE if values.get(node, "scaleAccumulationMode") else AnimationLayer.ADD
        own = {name: values.get(node, name) for name in values.settings(node) if name not in self.STATED}
        if bool(own.pop("mute", False)) != mute:
            own["mute"] = not mute  # one a solo or the layer above mutes, or that is played for all it is muted
        if not over:
            own.pop("scaleAccumulationMode", None)
        if above is not None:
            own[self.PARENT] = MaText.given(above)
            if self._share(weight, self._weight(*self._over(above))) is None and values.source(node, "weight") is None:
                own["weight"] = values.number(node, "weight")  # which what plays of it does not tell
        return AnimationLayer(MaText.given(node), how, weight, mute, bool(values.get(node, "lock")), own)

    def _weighs(self, node: MaNode, above: Optional[MaNode]) -> Optional[Given]:
        """How much of itself *node* gives, all it leaves of what is below it: one share, of the
        layers *above* it too. ``None`` where the two are not the shares of a whole (an override
        lets less of what is below through than it takes the place of), or where more than keys
        set it."""
        own, held = self._weight(node), self._weight(*self._over(above))
        whole = self._times(own, held)
        if whole is not None and self.values.get(node, "override"):
            if (held if self.values.get(node, "passthrough") else whole) != 1.0:
                return None
        return whole

    def _weight(self, *nodes: MaNode) -> Optional[Given]:
        """The weights of the layers *nodes*, one times the other."""
        values, out = self.values, 1.0
        for node in nodes:
            curve = values.keyed(node, "weight")
            if curve is None and values.source(node, "weight") is not None:
                return None
            out = self._times(out, values.number(node, "weight") if curve is None else values.key_curve(curve, values.fps))
        return out

    @staticmethod
    def _times(one: Optional[Given], two: Optional[Given]) -> Optional[Given]:
        """The two multiplied, where that is still keys or a number."""
        if isinstance(one, KeyCurve):
            one, two = two, one
        if one is None or two is None or isinstance(one, KeyCurve):
            return None
        return two.with_values_mapped(one) if isinstance(two, KeyCurve) else one * two

    @classmethod
    def _share(cls, whole: Given, part: Given) -> Optional[Given]:
        """What times *part* is *whole* (:meth:`_times`); ``None`` where no keys and no number is told by the two."""
        if not isinstance(part, KeyCurve):
            return cls._times(1.0 / part, whole) if part else None
        if not isinstance(whole, KeyCurve) or whole.times() != part.times():
            return None
        at = max(range(len(part.keys)), key=lambda i: abs(part.keys[i].value))
        by = whole.keys[at].value / part.keys[at].value if part.keys[at].value else None
        return by if by is not None and all(abs(one.value - by * two.value) < 1e-6 for one, two in zip(whole.keys, part.keys)) else None

    def _over(self, node: Optional[MaNode]) -> List[MaNode]:
        """*node* and each layer that holds it, up to the base."""
        out: List[MaNode] = []
        while node is not None and node is not self._base:
            out.append(node)
            node = self.holder(node)
        return out

    def holder(self, node: MaNode) -> Optional[MaNode]:
        """The layer that holds the layer *node*; ``None`` of the one under them all."""
        held = self.values.source(node, "parentWeight")
        return held[0] if held is not None and held[0].type == "animLayer" else None

    def of(self, node: MaNode, plug: str, by: float = 1.0) -> List[Tuple[Optional[AnimationLayer], Given]]:
        """What the scene's own animation gives *plug* of *node*, and each layer it is in, from
        the lowest up, their values times *by* (``NodeChannel.layers``). Nothing where no layer plays it, or where a
        layer mixes it as :class:`~pythontk.AnimationLayer` has no word for (:meth:`_plain`, :meth:`_shared`).
        Over what a constraint gives (:attr:`over`) its own under them all is what is left of that
        where the two are mixed (:meth:`_taken`), else none (:meth:`none`): all there is of one
        no layer plays, mixed beside others that some do."""
        values, out, shares = self.values, [], False  # whether a layer takes a share of a size's place, as a power
        source = values.source(node, plug)
        while source is not None and source[0].type.startswith(self.BLEND):
            blend, tail = source[0], source[1][len("output") :]
            if (blend.id, f"inputA{tail}") in self.bases and self.beside(blend):
                node, plug = blend, f"inputB{tail}"  # its own, apart from what drives it
                source = values.source(node, plug)
                continue
            layer, given = self._layer_of(blend), self._given(blend, f"inputB{tail}", by)
            if layer is None or given is None or not self._plain(blend, layer, given) or not self._shared(layer.weight):
                return []
            shares |= blend.type == self.SIZES and layer.how == layer.REPLACE and layer.weight != 1.0 and self._powers(blend)
            out.append((layer, given))
            node, plug = blend, f"inputA{tail}"
            source = values.source(node, plug)
        based = (node.id, plug) in self.bases
        if not out and not (based and self._taken(node, plug)):
            return []
        below = self._beneath(node, plug, by) if based else self._given(node, plug, by)
        if below is None or shares and any(given != by for given in (below, *(given for _layer, given in out))):
            return []
        return [(None, below), *reversed(out)]

    #: The constraints layers are told over, by what each gives (:attr:`over`), and so is a number
    #: something else works out (:meth:`_is_given`).
    GIVES = frozenset(("pointConstraint", "orientConstraint", "parentConstraint", "aimConstraint", "normalConstraint", "tangentConstraint", "scaleConstraint"))

    def _giver(self, node: MaNode, plug: str, end: Tuple[Optional[MaNode], str]) -> Optional[MaNode]:
        """What gives *node* its *plug* by *end* and is told of it whole: a constraint
        (:attr:`GIVES`), or what the node rides (``MaEval.ridden``)."""
        if end[0] is None or end[0].type in self.GIVES:
            return end[0]
        rides = self.values.ridden(node, plug, end)
        return None if rides is None else rides[0]

    @classmethod
    def none(cls, plug: str, node: Optional[MaNode] = None) -> float:
        """What *plug* holds that leaves what it is put together with as it is: 1 for a size,
        which layers multiply, of a node or of the blend *node* of one; 0 for any other."""
        return 1.0 if plug.startswith("scale") or node is not None and node.type == cls.SIZES else 0.0

    @cached_property
    def over(self) -> Dict[int, Dict[str, Tuple[Tuple[MaNode, str], Given]]]:
        """``{a node's id: {its plug: (the output that gives it, how much of that is left)}}``:
        each channel a constraint, or what the node rides, gives beneath the layers over it, mixed
        there with the node's own too (:meth:`_taken`), or that own beside it (:meth:`beside`), and with
        them each other that gives the node, by what is taken of it there; and each a driven key, an
        expression, a math node or a wire does. How much is a number or keys, a channel's own; where the
        layers leave one of a constraint's otherwise none of that is told here, nor is a part of a size,
        which Maya takes as a power and no other app does."""
        out: Dict[int, Dict[str, Tuple[Tuple[MaNode, str], Given]]] = {}
        for node in self.scene.nodes.values():
            if not any(self.scene.nodes[uid].type.startswith(self.BLEND) for uid, _plug in node.sources.values()) or not self.scene.is_a(node, "transform"):
                continue
            given: Dict[Any, Dict[str, Any]] = {}
            for plug in (f"{what}{axis}" for what in ("translate", "rotate", "scale") for axis in "XYZ"):
                *layers, end = self._down(node, plug)
                taken, part = self._taken(*self._lowest(layers, node, plug)) or (end, 1.0)
                giver = self._giver(node, plug, taken)
                end, part = (taken, part) if giver is not None else (end, 1.0)  # a number so mixed is told by none
                if giver is not None or layers and end[0] is not None and self._is_given(end):
                    given.setdefault(plug if giver is None else giver.id, {})[plug] = end, self._times(self._left(layers), part), bool(layers)
            for plugs in given.values():
                if any(layered for _end, _left, layered in plugs.values()) and None not in (left for _end, left, _layered in plugs.values()):
                    out.setdefault(node.id, {}).update({plug: (end, left) for plug, (end, left, _layered) in plugs.items()})
        return out

    def _is_given(self, end: Tuple[MaNode, str]) -> bool:
        """Whether *end* is a number something works out, and no part of a place told whole: a
        driven key's, an expression's, another math node's or a matrix's, or one read off another
        node, through whatever Maya puts on a wire to count in its other unit."""
        from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading

        end = self.values.given_by(end, MaRigReading.CONVERSIONS)
        if end is None:
            return False
        node = end[0]
        if node.type in MaRigReading.DRIVEN_KEYS:
            return not node.is_time_curve
        if self.scene.is_a(node, "dagNode"):
            return not node.type.endswith("Constraint") and node.type not in MaRigReading.PLACED
        return node.type in ("time", "expression", *MaRigReading.MATH, *MaRigReading.MATRICES)

    @cached_property
    def bases(self) -> Dict[Tuple[int, str], Tuple[MaNode, str]]:
        """``{(a blend node's id, its input): the channel}`` of each that takes what is given
        beneath the layers told over that channel (:attr:`over`)."""
        found = {}
        for uid, plugs in self.over.items():
            for plug in plugs:
                node = self.scene.nodes[uid]
                *layers, _end = self._down(node, plug)
                blend, into = self._lowest(layers, node, plug)
                found[blend.id, into] = node, plug
        return found

    @cached_property
    def unlayered(self) -> Dict[Tuple[int, str], Tuple[MaNode, str]]:
        """``{(a pairBlend's id, its input): the channel}`` of each that holds what a channel no layer
        plays has of its own, mixed beside others of its node that some do (:attr:`over`)."""
        ends = [end for (uid, plug), end in self.bases.items() if (end[0].id, end[1]) == (uid, plug) and self._taken(*end)]
        return {(mix.id, own): end for end in ends for mix, own in (self.values.mixed(*end),)}

    @staticmethod
    def _lowest(layers: Sequence[Tuple[MaNode, str]], node: MaNode, plug: str) -> Tuple[MaNode, str]:
        """The input that takes what is under the blend nodes *layers* (:meth:`_down`): with none, *plug*
        of *node* itself."""
        return (layers[-1][0], f"inputA{layers[-1][1][len('output') :]}") if layers else (node, plug)

    def _taken(self, blend: MaNode, into: str) -> Optional[Tuple[Tuple[MaNode, str], Optional[Given]]]:
        """``(what gives the ``pairBlend`` wired into *into* of *blend*, how much of that it takes)``,
        where one mixes what a constraint, or what the node rides, gives with the node's own beneath the
        layers (``MaEval.mixed``); ``None`` where none does, or it turns the shortest way."""
        mix, own = self.values.mixed(blend, into) or (None, "")
        given = None if mix is None or mix.type != "pairBlend" else self.values.source(mix, f"{own[:-1]}2")
        if given is None:
            return None
        turns = own.startswith("inRotate")
        mode = int(self.values.number(mix, "rotateMode" if turns else f"translate{own[-2]}Mode"))
        if turns and mode == 0 and int(self.values.number(mix, "rotInterpolation")):
            return None
        if mode:
            return given, float(mode == 2)
        fed = self.values.source(mix, "weight")  # an attribute Maya gives the node for it
        named = fed is not None and self.scene.is_a(fed[0], "dagNode")
        return given, self._given(*(fed if named else (mix, "weight")), 1.0)

    def _beneath(self, blend: MaNode, into: str, by: float = 1.0) -> Optional[Given]:
        """What the node holds of its own, times *by*, beneath what is given at the input *into* of
        *blend* (:attr:`bases`): what a mix leaves of it (:meth:`_taken`), else none (:meth:`none`)."""
        taken = self._taken(blend, into)
        if taken is None or taken[1] == 1.0:
            return self.none(into, blend)
        left = taken[1].with_values_mapped(-1.0, 1.0) if isinstance(taken[1], KeyCurve) else None if taken[1] is None else 1.0 - taken[1]
        return self._times(self._given(*self.values.mixed(blend, into), by), left)

    def beneath(self, blend: MaNode, into: str) -> float:
        """What of its own a node plays beneath what is given at the input *into* of *blend*, now (:meth:`_beneath`)."""
        taken = self._taken(blend, into)
        if taken is None or taken[1] == 1.0:
            return self.none(into, blend)
        mix, own = self.values.mixed(blend, into)
        return (1.0 - (self.values.number(mix, "weight") if taken[1] != 0.0 else 0.0)) * self.values.number(mix, own)

    def _down(self, node: MaNode, plug: str) -> List[Tuple[Optional[MaNode], str]]:
        """The output of each blend node that sets *plug* of *node*, from the highest layer down,
        then what is under them all (``(None, "")`` where nothing is wired there)."""
        out, source = [], self.values.source(node, plug)
        while source is not None and source[0].type.startswith(self.BLEND):
            out.append(source)
            source = self.values.source(source[0], f"inputA{source[1][len('output') :]}")
        return [*out, source or (None, "")]

    def played_apart(self, node: MaNode, plug: str) -> float:
        """What *node* plays of its own at *plug*, with nothing of what is given beneath it (:attr:`over`), now."""
        *layers, _end = self._down(node, plug)
        value, number = self.beneath(*self._lowest(layers, node, plug)), self.values.number
        for blend, out in reversed(layers):
            own, a, b = number(blend, f"inputB{out[len('output') :]}"), number(blend, "weightA", 1.0), number(blend, "weightB", 1.0)
            value = self.blended(blend.type, value, own, a, b, self._powers(blend))
        return value

    def beside(self, blend: MaNode) -> bool:
        """Whether *blend* is no layer's: one that adds what its node holds of its own (its second
        input: ``MaEval.owns``) to a share of what drives it (its first), or multiplies a size by it, as
        ``MaRigBuilder`` writes what no layers of the scene say."""
        values, plain = self.values, blend.type not in (self.TURNS, *self.CHOOSE, *self.WHOLE, self.BLENDS["time"])
        if not plain or values.source(blend, "inputA") is None or values.source(blend, "weightB") is not None or values.number(blend, "weightB", 1.0) != 1.0:
            return False
        return self._powers(blend) == (blend.type == self.SIZES) and values.owns(blend, "inputB")

    def _left(self, layers: Sequence[Tuple[MaNode, str]]) -> Optional[Given]:
        """How much the blend nodes *layers* leave of what is under them."""
        left: Optional[Given] = 1.0
        for blend, out in layers:
            if self.beside(blend):
                share = self._given(blend, "weightA", 1.0)
                left = None if blend.type == self.SIZES and share != 1.0 else self._times(left, share)
                continue
            layer, given = self._layer_of(blend), self._given(blend, f"inputB{out[len('output') :]}", 1.0)
            if layer is None or given is None or not self._plain(blend, layer, given):
                return None
            if blend.type == self.SIZES and not layer.mute and layer.how != layer.COMBINE and (layer.how, layer.weight) != (layer.REPLACE, 1.0):
                return None
            if layer.how == layer.REPLACE and not layer.mute:
                rest = layer.weight.with_values_mapped(-1.0, 1.0) if isinstance(layer.weight, KeyCurve) else 1.0 - layer.weight
                left = self._times(left, rest)
        return left

    @staticmethod
    def _same(one: Optional[Given], two: Optional[Given]) -> bool:
        """Whether two weights are one, keys or a number."""
        if not isinstance(one, KeyCurve) or not isinstance(two, KeyCurve):
            return not isinstance(one, KeyCurve) and not isinstance(two, KeyCurve) and None not in (one, two) and abs(one - two) < 1e-6
        times = one.times()
        return times == two.times() and all(abs(a - b) < 1e-6 for a, b in zip(one.values_at(times), two.values_at(times)))

    def _layer_of(self, blend: MaNode) -> Optional[AnimationLayer]:
        """The layer both weights of *blend* are."""
        ends = [self.values.source(blend, plug) for plug in ("weightA", "weightB")]
        if None in ends or [end[1] for end in ends] != ["backgroundWeight", "foregroundWeight"] or ends[0][0] is not ends[1][0]:
            return None
        return self.held.get(ends[0][0].id)

    def _given(self, node: MaNode, plug: str, by: float) -> Optional[Given]:
        """The keys or the number *plug* holds, where nothing else sets it."""
        curve = self.values.keyed(node, plug)
        if curve is None:
            return self.values.number(node, plug) * by if self.values.source(node, plug) is None else None
        return self.values.key_curve(curve, self.values.fps, by)

    def _plain(self, blend: MaNode, layer: AnimationLayer, given: Given) -> bool:
        """Whether *blend* adds, multiplies or takes the place of one number as *layer* says:
        no whole number (each layer cuts its own), no turn as a turn, and a size only as a
        share the number itself can be taken of. A share of a size's place (:meth:`of`) is
        plain only where every size is one: Maya's is a power, any other app's a part."""
        if blend.type in self.CHOOSE or blend.type in self.WHOLE or blend.type == self.BLENDS["time"]:
            return False
        powers = self._powers(blend)
        if blend.type != self.SIZES:
            return not powers
        if layer.how == layer.REPLACE or not powers:
            return layer.how != layer.COMBINE
        sizes = [key.value for key in given.keys] if isinstance(given, KeyCurve) else [given]
        return layer.how == layer.COMBINE and (layer.weight == 1.0 or min(sizes) > 0.0)

    @staticmethod
    def _shared(weight: Given) -> bool:
        """Whether *weight* stays a share: Maya goes straight on past none or all of a layer where keys
        take it there (it lets no hand), and no other app's layer holds that."""
        low, high = weight.value_bounds() if isinstance(weight, KeyCurve) else (weight, weight)
        return low > -1e-4 and high < 1.0 + 1e-4

    def _powers(self, blend: MaNode) -> bool:
        """Whether *blend* multiplies, each number to the power of its share."""
        return bool(self.values.number(blend, "accumulationMode") or self.values.number(blend, "interpolateMode"))

    # ------------------------------------------------------------------ writing them
    #: What may be said of a layer that has it play otherwise than it does: by itself each is
    #: kept, and all go where what the file says then is another layer (:meth:`write`).
    AROUND = ("mute", "solo", "passthrough", "weight", PARENT)

    @classmethod
    def write(cls, text: MaText, layers: Sequence[AnimationLayer], rows: Mapping[Tuple[MaNode, str], Sequence[Tuple[Optional[AnimationLayer], Given]]]) -> Dict[Optional[AnimationLayer], MaNode]:
        """Play each plug of *rows* through the layers it is in, as Maya's own play it. Returns
        the node of each layer, and of what is under them all (:meth:`_made`).

        Parameters:
            text: The scene.
            layers: The layers from the lowest up. What another app holds of Maya's own
                (``AnimationLayer.own``) is kept where the layers then play as they are told.
            rows: ``{(a node, its plug): [(None, what is under the layers), (a layer, what it
                gives), ...]}`` from the lowest up, in the file's units. A curve that keyed the
                plug goes."""
        from pythontk.file_utils.ma_file.ma_eval import MaEval

        values = MaEval(text)
        # Beneath what a constraint takes a part of, and what drives it by a share they do not leave it.
        mixed = {channel: values.mixed(*channel) for channel in rows}
        mixed = {channel: end for channel, end in mixed.items() if end is not None and not end[0].type.startswith(cls.BLEND)}
        ends = {channel: mixed.get(channel) or cls._own_side(values, *channel, parts) or channel for channel, parts in rows.items()}
        nodes = cls._made(text, layers, rows)
        told = cls(MaEval(text)).held
        if any(told.get(nodes[layer].id) is None or not cls.alike(layer, told[nodes[layer].id]) for layer in layers):
            fed = [text.nodes[uid] for node in nodes.values() for uid, _plug in node.sources.values()]
            text.drop(*(node.id for node in nodes.values()))
            text.drop(*(node.id for node in fed if node.type.startswith("animCurve") and not any(node.outs.values())))  # which keyed a layer's weight
            nodes = cls._made(text, layers, rows, around=False)
        blends: Dict[Tuple[int, str, AnimationLayer], MaNode] = {}
        for (node, plug), parts in rows.items():
            cls._stack(text, node, plug, ends[node, plug], parts, nodes, rows, blends)
        return nodes

    def hand_on(self, end: Tuple[MaNode, str], into: Tuple[MaNode, str], by: float, more: float = 0.0) -> bool:
        """Have the plug *into* play what *end*, one of another node, does, times *by* and *more* added: the
        keys under the layers that is in, and what each of them gives, through the same layers. Whether
        that may be said so: of none :meth:`of` has no word for, nor where a layer multiplies."""
        rows, (*blends, _under) = self.of(*end, by), self._down(*end)
        if not rows or any(self._powers(blend) for blend, _out in blends):
            return False
        nodes: Dict[Optional[AnimationLayer], MaNode] = {layer: self.scene.nodes[uid] for uid, layer in self.held.items() if layer is not None}
        parts = []
        for layer, given in rows:
            add = more if layer is None or layer.how == layer.REPLACE else 0.0
            parts.append((layer, given.with_values_mapped(1.0, add) if isinstance(given, KeyCurve) else given + add))
        self._stack(self.scene, *into, into, parts, nodes, {into: parts}, {})
        return True

    @staticmethod
    def alike(one: AnimationLayer, two: AnimationLayer) -> bool:
        """Whether the two play alike, whatever each is called."""
        return (one.how, one.mute) == (two.how, two.mute) and MaLayers._same(one.weight, two.weight)

    @classmethod
    def _made(cls, text: MaText, layers: Sequence[AnimationLayer], rows: Any, around: bool = True) -> Dict[Optional[AnimationLayer], MaNode]:
        """The node of each of *layers*, and of the scene's own animation under them; what is
        said of the layers *around* one with it, or none of that. A layer another app holds none of, for it
        plays no channel (Maya puts all that a file it imports has in one), holds those said to be in it, by
        its name here."""
        from pythontk.file_utils.ma_file.ma_eval import MaEval

        values = MaEval(text)
        base = cls.base(text) or text.make("animLayer", cls.BASE, None, 'setAttr ".ovrd" yes')
        made: Dict[Union[AnimationLayer, str, None], MaNode] = {None: base}
        named: Dict[str, AnimationLayer] = {}
        for layer in layers:
            own = {name: value for name, value in layer.own.items() if around or name not in cls.AROUND}
            under = own.pop(cls.PARENT, None)
            above = named.get(under)
            if under and under not in made and all(under != one.name for one in layers):
                made[under] = cls._new(text, under, base)
            up = made[under if above is None and under in made else above]
            node = made[layer] = cls._new(text, layer.name, up)
            named.setdefault(layer.name, layer)
            weight = layer.weight if above is None else cls._share(layer.weight, above.weight)
            weight = own.pop("weight", layer.weight) if weight is None else weight
            for name, value in {"mute": layer.mute, "lock": layer.lock, **own}.items():
                if (value or name in own) and not isinstance(value, str) and values.is_setting(node, name):  # else an app's own, which its clip says
                    text.put(node, name, bool(value) if text.row(node, name)[1] == "Boolean" else value)
            if layer.how == layer.REPLACE:
                text.put(node, "ovrd", True)
            if "scaleAccumulationMode" not in own and (layer.how == layer.ADD or layer.how == layer.REPLACE and layer.weight != 1.0 and cls._resizes(layer, rows)):
                text.put(node, "sam", 0)  # a share of a size's place is a part of it, no power
            cls._set(text, node, "weight", weight)
        return made

    @staticmethod
    def _new(text: MaText, name: str, up: MaNode) -> MaNode:
        """A layer called *name* in the layer *up*."""
        node = text.make("animLayer", MaText.spelled(name))
        if node.name != name:
            text.give(node, MaText.GIVEN_NAME, name)
        for out, into in (("sl", "chsl[#]"), ("play", "cdly[#]")):
            text.wire(node, out, up, into)
        for out, into in (("csol", "sslo"), ("fgwt", "pwth"), ("omte", "pmte")):
            text.wire(up, out, node, into)
        return node

    @classmethod
    def _resizes(cls, layer: AnimationLayer, rows: Mapping[Tuple[MaNode, str], Any]) -> bool:
        """Whether *layer* takes a share of the place of any size but one."""
        sizes = (parts for (_node, plug), parts in rows.items() if plug[:-1] == "scale" and any(one is layer for one, _given in parts))
        return any(given != 1.0 for parts in sizes for _one, given in parts)

    @classmethod
    def _stack(cls, text: MaText, node: MaNode, plug: str, end: Tuple[MaNode, str], parts: Any, nodes: Mapping[Optional[AnimationLayer], MaNode], rows: Any, blends: Dict[Tuple[int, str, AnimationLayer], MaNode]) -> None:
        """Set *plug* of *node*, or the *end* what is its own comes in by, by what *parts* give
        it, through a blend node a layer."""
        attr, kids = MaText.leaf(text.canon(node, plug) or plug), ("rotateX", "rotateY", "rotateZ")
        at, into = end  # what the next layer down is wired into
        under = cls._unstacked(text, at, text.canon(at, into) or into)
        for layer, given in reversed(parts):
            if layer is None:
                if under is not None:
                    text.wire(*under, at, into)
                else:
                    cls._set(text, at, into, given, f"{node.name}_{plug}")
                break
            whole = attr in kids and all(any(one is layer for one, _given in rows.get((node, kid), ())) for kid in kids)
            key, tail = (node.id, "rotate" if whole else attr, layer), attr[-1].lower() if whole else ""
            blend = blends.get(key)
            if blend is None:
                blend = blends[key] = cls._blend(text, node, plug, attr, layer, nodes[layer], whole)
            text.wire(node, plug, nodes[layer], "dsm", "-na")
            text.wire(blend, f"o{tail}", at, into)
            cls._set(text, blend, f"ib{tail}", given, f"{blend.name}_inputB{tail.upper()}")
            at, into = blend, f"ia{tail}"

    @classmethod
    def _own_side(cls, values: Any, node: MaNode, plug: str, parts: Sequence[Tuple[Optional[AnimationLayer], Given]]) -> Optional[Tuple[MaNode, str]]:
        """``(the blend node that puts what drives *plug* of *node* over what is its own
        (``MaRigBuilder``), its input that holds that)`` where *parts*, played over the driver itself,
        would say another thing: they leave it no such share (one was muted, or weighed again,
        since), or hold something under them all. ``None`` where they say it."""
        end = values.source(node, plug)
        if end is None or not end[0].type.startswith(cls.BLEND) or values.source(end[0], f"inputA{end[1][len('output') :]}") is None:
            return None
        (_none, base), *layers = parts
        share = values.layers._given(end[0], "weightA", 1.0)
        times = sorted({0.0, *(time for given in (share, base, *(layer.weight for layer, _given in layers)) if isinstance(given, KeyCurve) for time in given.times())})
        if share is not None:  # one that is itself driven no layer says
            left = AnimationLayer.together([(None, 1.0), *((layer, 0.0) for layer, _given in layers)], times)
            if abs(left - AnimationLayer._at(share, times)).max() < 1e-4 and abs(AnimationLayer._at(base, times) - cls.none(plug)).max() < 1e-3:
                return None
        return end[0], f"inputB{end[1][len('output') :]}"

    @classmethod
    def _unstacked(cls, text: MaText, at: MaNode, plug: str) -> Optional[Tuple[MaNode, str]]:
        """Take off *plug* of *at* what played it: its keys, or what added them to what a
        constraint gives or drives it (``MaRigBuilder``). Gives what gives it that, if anything does."""
        wired = at.sources.get(plug)
        if wired is None:
            return None
        held = text.nodes[wired[0]]
        if text.is_a(held, "animCurve") and held.is_time_curve:
            text.drop(held.id)
            return None
        text.unwire([(at, plug)])
        if not held.type.startswith(cls.BLEND):
            return held, wired[1]
        under = held.sources.get("inputA")
        fed = {text.nodes[uid] for name, (uid, _out) in held.sources.items() if name != "inputA"}
        text.drop(held.id)
        text.drop(*(curve.id for curve in fed if text.is_a(curve, "animCurve") and not any(curve.outs.values())))
        return None if under is None else (text.nodes[under[0]], under[1])

    @classmethod
    def _blend(cls, text: MaText, node: MaNode, plug: str, attr: str, layer: AnimationLayer, held: MaNode, whole: bool) -> MaNode:
        """The node that puts *layer*, the node *held*, over *plug*, or over a *whole* turn."""
        size = attr in ("scaleX", "scaleY", "scaleZ") and text.is_a(node, "transform")
        kind = cls.TURNS if whole else cls.SIZES if size else cls.BLENDS.get((text.row(node, attr) or ("", ""))[1], "animBlendNodeAdditive")
        blend = text.make(kind, MaText.spelled(MaText.named_after(f"{{}}_{'rotate' if whole else plug}_{{}}", node.name, held.name)))
        text.wire(blend, "msg", held, "bnds[#]")
        text.wire(held, "bgwt", blend, "wa")
        text.wire(held, "fgwt", blend, "wb")
        if whole:
            text.wire(node, "ro", blend, "ro")
            text.wire(held, "oram", blend, "acm")
        elif size:
            text.wire(held, "sam", blend, "acm")
        return blend

    @staticmethod
    def _set(text: MaText, node: MaNode, plug: str, given: Given, name: str = "") -> None:
        """Key *plug* by *given*, or set it to that."""
        from pythontk.file_utils.ma_file.ma_parts import MaParts

        if not isinstance(given, KeyCurve):
            text.put(node, plug, given)
            return
        times = given.times()
        frames = sorted({*times, *map(float, range(math.ceil(times[0]), math.floor(times[-1]) + 1))})
        values = given.values_at(frames)
        still = max(values) - min(values) <= 1e-9
        MaParts(text).play(node, plug, [] if still else frames, values, name=MaText.spelled(name or f"{node.name}_{plug}"), keys=[given])

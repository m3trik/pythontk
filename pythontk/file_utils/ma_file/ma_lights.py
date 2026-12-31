# !/usr/bin/python
# coding=utf-8
"""What the lights of a Maya scene are, in UsdLux's terms (:class:`MaLights`).

A light is stated once, in UsdLux's terms and meters; this is the one place
that reads a Maya light as a statement. Every factor between Maya's values and
the statement's is the factor table's (``LightFactors``, host ``"maya"``); this
module holds only how Maya and Arnold spell each control, measured on Maya 2025
and MtoA 5.4 in instances the tooling launched:

- Arnold renders in Maya's internal centimeters whatever the working unit,
  so every size here is read in centimeters: a point's or spot's
  ``aiRadius`` (a plain float the transform's scale does not reach), an
  area light's plate (2 cm by its world scale), an Arnold disk's radius
  (1 cm by its world X scale).
- ``aiUseColorTemperature`` replaces the color with the temperature's
  blackbody at its brightest channel, written in the scene's rendering space
  (``LightFactors.kelvin_factor``); ``emitDiffuse`` and ``emitSpecular`` off
  zero Arnold's diffuse and specular.
- A spot's cone is its full angle; Arnold lights ``coneAngle + 2 *
  penumbraAngle`` and shapes the edge by ``dropoff``. The statement holds the
  half angle; the penumbra and dropoff ride ``attrs["maya"]``.

The color is stated in linear Rec.709 through the scene's color management,
unclamped. What a statement cannot hold is said by name.

A sky dome is no light there: it is the world (:meth:`MaLights.dome`, the
transfer's ``world`` section).
"""

import math
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.core_utils.engines.lighting.light_statement import LightStatement
from pythontk.file_utils.ma_file.ma_math import Matrix
from pythontk.file_utils.ma_file.ma_scene import End, Node

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval
    from pythontk.file_utils.ma_file.ma_text import MaNode


class MaLightTable:
    """How Maya and Arnold spell a light, as data: the one statement of it. The reader
    of a Maya file here (:class:`MaLights`) and Maya's own reader of a live scene both
    answer from it, so the two cannot drift."""

    #: The factor table's host.
    HOST = "maya"
    #: The color space the statement's color is in.
    REC709 = "scene-linear Rec.709-sRGB"
    #: Centimeters in a meter: Arnold renders in Maya's internal unit.
    CM = 100.0
    #: How wide a Maya area light is, and how wide an Arnold disk, in its node's own space: centimeters.
    PLATE = 2.0
    #: Arnold's light shapes, which Maya does not count among its own.
    ARNOLD = ("aiAreaLight", "aiSkyDomeLight", "aiMeshLight", "aiPhotometricLight", "aiLightPortal")
    #: The sky dome: the world it lights, not a light (:meth:`MaLights.dome`).
    DOME = "aiSkyDomeLight"
    #: ``aiSkyDomeLight.format`` for a latitude-longitude image: the one panorama
    #: layout a world elsewhere (an equirect environment) reads.
    LATLONG = 2
    #: Lights the statement does not hold yet, and why (a refusal of the
    #: factor table's is its own, ``LightFactors.refusal``).
    UNSTATED: Dict[str, str] = {
        "aiSkyDomeLight": "a sky dome, which the light statement does not hold yet "
        "(a route that lights a world carries it as its world)",
        "aiMeshLight": "a mesh light, which the light statement does not hold",
        "aiLightPortal": "a light portal, which lights nothing itself",
        "ambientLight": "an ambient light, which UsdLux has no light for",
        "volumeLight": "a volume light, which UsdLux has no light for",
    }
    #: Maya's own controls a statement carries in ``attrs["maya"]`` where they
    #: differ from the node's default: the decay Arnold ignores, the spot's
    #: edge (pending the proof), and Arnold's sampling and visibility.
    MAYA_ATTRS: Tuple[str, ...] = (
        "decayRate",
        "penumbraAngle",
        "dropoff",
        "aiSamples",
        "aiVolumeSamples",
        "aiVolume",
        "aiIndirect",
        "aiMaxBounces",
        "aiShadowDensity",
        "aiShadowColor",
        "aiCamera",
        "aiTransmission",
        "aiSss",
        "aiSpread",
        "aiRoundness",
        "aiSoftEdge",
        "aiResolution",
        "aiAov",
    )
    #: ``attrs["maya"]`` key naming the node type where the statement's type
    #: has more than one Maya light (an ``aiAreaLight`` quad states a RectLight).
    NODE_TYPE = "nodeType"
    #: What each statement type builds by default.
    BUILDS: Dict[str, str] = {
        "SphereLight": "pointLight",
        "RectLight": "areaLight",
        "DiskLight": "aiAreaLight",
        "DistantLight": "directionalLight",
    }
    #: An ``aiAreaLight``'s shape (``aiTranslator``) by the type it states.
    AI_AREA_SHAPES: Dict[str, str] = {
        "RectLight": "quad",
        "DiskLight": "disk",
        "CylinderLight": "cylinder",
    }
    #: A light's exposure, in stops, by the names it may go under: the first a light
    #: carries is read (Maya's own lights spell Arnold's ``aiExposure``, which an Arnold
    #: light answers to as well).
    EXPOSURE: Tuple[str, ...] = ("aiExposure", "exposure")
    #: Arnold's own controls of Maya's lights, by the statement's key each holds, what it
    #: is unsaid, and what a statement's number is times (centimeters to its meter).
    CONTROLS: Dict[str, Tuple[str, Any, float]] = {
        "aiExposure": ("exposure", 0.0, 1.0),
        "aiNormalize": ("normalize", True, 1.0),
        "aiRadius": ("radius", 0.0, 100.0),
        "aiAngle": ("angle", 0.0, 1.0),
        "aiDiffuse": ("diffuse", 1.0, 1.0),
        "aiSpecular": ("specular", 1.0, 1.0),
        "aiCastShadows": ("shadow:enable", True, 1.0),
        "aiUseColorTemperature": ("enableColorTemperature", False, 1.0),
        "aiColorTemperature": ("colorTemperature", 6500.0, 1.0),
    }
    #: A share of its light, and the switch of Maya's own that takes it all: a statement says one
    #: switched off as none of it.
    SWITCHES: Dict[str, str] = {"aiDiffuse": "emitDiffuse", "aiSpecular": "emitSpecular"}
    #: The attributes of a light its statement says itself, by the names Maya's own lights have for
    #: them: each other setting is Maya's alone, and rides by its name (:meth:`MaLights.rides`).
    SAID: Tuple[str, ...] = ("color", "intensity", "coneAngle", *CONTROLS, *SWITCHES.values())
    #: A temperature beside a color of its own, which Arnold has no place for: whether it
    #: is on, and what it is. The light's color holds it too.
    TINTED = ("use_temperature", "temperature")
    #: What a light is written with where a statement does not say it (:meth:`written`):
    #: Arnold fades every light by the square of its distance, and Maya's own view as it is told.
    WRITTEN: Dict[str, Any] = {"decayRate": 2}
    #: The outline of an area light Maya's own cannot have, which its shape is given by the
    #: name and the words the other application has for it, and what a statement of each is:
    #: Maya draws and lights the plate it fits in.
    OUTLINE = "shape"
    OUTLINES: Dict[str, str] = {"DISK": "DiskLight", "ELLIPSE": "RectLight"}

    @classmethod
    def built_as(cls, statement: Dict[str, Any]) -> Optional[str]:
        """The node type *statement*'s own type builds: :attr:`BUILDS`, a cone a spot's."""
        if statement["type"] == "SphereLight" and "shaping:cone:angle" in statement:
            return "spotLight"
        return cls.BUILDS.get(statement["type"])

    @classmethod
    def written(cls, kind: str) -> Dict[str, Any]:
        """:attr:`WRITTEN`, of a light of *kind*: a sun fades with no distance, and Arnold's own
        lights have no word for it."""
        return {} if kind in ("directionalLight", *cls.ARNOLD) else cls.WRITTEN


@runtime_checkable
class MaLightScene(Protocol):
    """What of a Maya scene a light is stated by: the part of :class:`~.ma_scene.MaTextScene`, in
    its words, that an application's open scene answers too."""

    def type(self, node: Node) -> str: ...

    def is_a(self, node: Node, kind: str) -> bool: ...

    def name(self, node: Node) -> str: ...

    def above(self, node: Node) -> Optional[Node]: ...

    def below(self, node: Node, kind: str = "dagNode") -> List[Node]: ...

    def source(self, node: Node, attr: str) -> Optional[End]: ...

    def get(self, node: Node, attr: str) -> Any: ...

    def declared(self, node: Node, attr: str) -> Optional[Dict[str, Any]]: ...

    def world(self, node: Node) -> Matrix: ...


class MaLights(MaLightTable):
    """The lights of *scene*, each stated.

    Parameters:
        scene: The scene to read, at the frame it stands at. Its sky dome (:meth:`dome`)
            asks for a whole ``MaTextScene``: which way is up is the scene's clock's to say.
        space: Its rendering space; ``None`` with color management off (Rec.709).
        whole: Whether what a light's node holds is read beside its statement (``MaReading``):
            what moves it, so that a level something drives is no loss to name, and each setting
            the statement has no word for (``MaNodes.notes``), so that none is told twice; and
            whose size is all there is of its plate's, so one sized to nothing now is stated too.

    Example:
        >>> MaLights(scene, "ACEScg").read(scene.named("key"))
        ([(key, {"type": "SphereLight", "intensity": ...})], [])
    """

    #: Whether a statement names its light's node type wherever its own type builds another
    #: (:meth:`built_as`), for a reader whose lights are built again there; else only an
    #: Arnold light's.
    NAMES_REBUILT = False
    #: How far apart a disk's X and Y radii may be before it is an ellipse.
    ROUND = 1e-4

    def __init__(self, scene: MaLightScene, space: Optional[str] = None, whole: bool = False):
        self.scene, self.space, self.whole = scene, space, whole
        self.notices: List[str] = []
        self._settled: Dict[Node, Optional[bool]] = {}  # (:meth:`settle`)

    # ------------------------------------------------------------------ the read
    def read(self, nodes: Iterable[Node]) -> Tuple[List[Tuple[Node, Dict[str, Any]]], List[str]]:
        """``(pairs, notices)``: ``[(transform, statement)]`` for each light under *nodes*
        (transforms, or light shapes) that a statement holds, and a sentence for each it does
        not, and for each stated with something to say."""
        self.notices = []
        out: List[Tuple[Node, Dict[str, Any]]] = []
        held: List[Node] = []
        for transform, shape in self.shapes(nodes):
            if self.scene.type(shape) == self.DOME:
                continue  # the world's (:meth:`dome`)
            if transform in held:
                self.notices.append(f"{self._name(transform)} holds more than one light; {self._name(shape)} was not stated.")
                continue
            statement = self._stated(transform, shape)
            if statement is None:
                continue
            checked = LightStatement.validate(statement)
            if not checked.ok:  # a plate scaled to no area, say
                self.notices.append(f"The light {self._name(transform)} was not stated: {'; '.join(checked.errors)}.")
                continue
            held.append(transform)
            out.append((transform, statement))
        return out, list(self.notices)

    def dome(self, nodes: Iterable[Node]) -> Tuple[Optional[Dict[str, Any]], Optional[Node]]:
        """``(world, image)``: the sky dome under *nodes* as the world it lights (the
        transfer's ``world`` entry, less its file), and the ``file`` node its color
        reads, ``None`` where it reads none; ``(None, None)`` where no dome can be
        stated, said in :attr:`notices`.

        The dome that lights the render is the one (the first, said, where several
        do), else a hidden one, ``hidden`` then: what it lights is a reader's call.
        Its ``strength`` is its level (intensity times 2 to its ``exposure``, told where
        it has one), the radiance a world has too. ``center`` is the direction its image's center
        faces, its own +Z in the scene's axes (``axis_up``): a direction, not a
        renderer's turn, so each reader turns it by its own panorama's convention.
        Only its turn about the up axis is stated; a tilt is said.
        """
        self.notices = []
        domes = [(transform, shape) for transform, shape in self.shapes(nodes) if self.scene.type(shape) == self.DOME]
        if not domes:
            return None, None
        lit = [pair for pair in domes if self.contributes(pair[1])]
        transform, shape = (lit or domes)[0]
        name = self._name(transform)
        if len(lit) > 1:
            self.notices.append(f"{len(lit)} sky domes light the render, and a world is one: it is {name}'s.")
        if int(self._number(shape, ("format",), 0)) != self.LATLONG:
            self.notices.append(f"The sky dome {name} is no latlong image, the one panorama layout a world reads; it lights no world.")
            return None, None
        source = self.scene.source(shape, "color")
        if source is not None and self.scene.type(source[0]) != "file":
            self.notices.append(
                f"The sky dome {name} is fed by a {self.scene.type(source[0])}, which a world cannot rebuild; it lights no world."
            )
            return None, None
        matrix = self.scene.world(transform)
        center = matrix[8:11]
        length = math.sqrt(sum(v * v for v in center)) or 1.0
        up = str(self.scene.clock()["up_axis"]).upper()
        upward = matrix[4:7]
        if upward["XYZ".index(up)] / (math.sqrt(sum(v * v for v in upward)) or 1.0) < 1.0 - 1e-3:
            self.notices.append(f"The sky dome {name} is tilted; only its turn about the up axis is stated.")
        exposure = self._number(shape, self.EXPOSURE, 0.0)
        world: Dict[str, Any] = {
            "name": name,
            "strength": LightStatement.level(self._number(shape, ("intensity",), 1.0), exposure),
            "center": [v / length for v in center],
            "axis_up": up,
        }
        if exposure:
            world["exposure"] = exposure
        if not lit:
            world["hidden"] = True
        kelvin = self._number(shape, ("aiColorTemperature",), 6500.0) if self._get(shape, ("aiUseColorTemperature",), False) else None
        if source is None or kelvin is not None:
            world["color"] = self._color(shape, name, kelvin)
            return world, None
        return world, source[0]

    def shapes(self, nodes: Iterable[Node]) -> List[Tuple[Node, Node]]:
        """``(transform, shape)`` for each light under *nodes*."""
        out: List[Tuple[Node, Node]] = []
        for node in nodes:
            own = self.scene.is_a(node, "shape")
            for shape in [node] if own else self.scene.below(node, "shape"):
                above = self.scene.above(shape) if own else node
                if above is not None and self.is_light(shape) and not self._get(shape, ("intermediateObject",), False):
                    if (above, shape) not in out:
                        out.append((above, shape))
        return out

    def is_light(self, shape: Node) -> bool:
        return self.scene.is_a(shape, "light") or self.scene.type(shape) in self.ARNOLD

    def contributes(self, shape: Node) -> bool:
        """Whether a light can light a render: shown, and at more than no intensity, now or
        as something plays it."""
        return self.is_shown(shape) and bool(self.scene.source(shape, "intensity") or self._number(shape, ("intensity",), 1.0))

    def is_shown(self, node: Node) -> bool:
        """Whether *node* and all it hangs under are switched on (a template is)."""
        going: Optional[Node] = node
        while going is not None:
            if not (self._get(going, ("visibility",), True) and self._get(going, ("lodVisibility",), True)):
                return False
            if self._get(going, ("overrideEnabled",), False) and not self._get(going, ("overrideVisibility",), True):
                return False
            going = self.scene.above(going)
        return True

    # ------------------------------------------------------------------ the statement
    def _name(self, node: Node) -> str:
        return self.scene.name(node)

    def _get(self, shape: Node, names: Sequence[str], default: Any) -> Any:
        """The first of *names* the shape has (MtoA spells its controls on
        Maya's lights ``ai*``, and on an ``aiAreaLight`` aliases them), else *default*."""
        for name in names:
            if self.scene.declared(shape, name) is not None:
                return self.scene.get(shape, name)
        return default

    def _number(self, shape: Node, names: Sequence[str], default: float) -> float:
        return float(self._get(shape, names, default))

    @classmethod
    def rides(cls, values: "MaEval", node: "MaNode") -> Dict[str, bool]:
        """``{an attribute: whether it rides by its name}`` of the light *node*, of each its type's
        default does not settle: none its statement says does, by whichever name; what it is
        written with (:meth:`written`) does where it holds another, or something moves it."""
        said = dict.fromkeys((*cls.SAID, *cls.TINTED, cls.OUTLINE), False)
        return {**said, **{name: name in node.sources or values.get(node, name) != value for name, value in cls.written(node.type).items()}}

    def states(self, shape: Node) -> Tuple[Optional[str], Optional[str]]:
        """``(statement type, refusal)`` for *shape*."""
        kind = self.scene.type(shape)
        refusal = LightFactors.refusal(self.HOST, kind) or self.UNSTATED.get(kind)
        if refusal:
            return None, refusal
        entry = LightFactors.lights(self.HOST).get(kind)
        if entry is None:
            return None, f"a {kind}, which the light factor table has no entry for"
        if kind == "aiAreaLight":
            shape_name = self._get(shape, ("aiTranslator",), "") or "quad"
            if shape_name == "cylinder":
                return None, "an Arnold cylinder light, whose length and radius are not measured yet"
            if shape_name not in ("quad", "disk"):
                return None, f"an Arnold area light of shape {shape_name!r}"
            return ("DiskLight" if shape_name == "disk" else "RectLight"), None
        if kind == "areaLight":
            return self.OUTLINES.get(self._get(shape, (self.OUTLINE,), ""), "RectLight"), None
        return entry["states"][0], None

    def _normalize_of(self, kind: str, shape: Node) -> Optional[bool]:
        """The light's normalize, or None where the table has one entry for it."""
        if len(LightFactors.lights(self.HOST)[kind]["factors"]) == 1:
            return None
        return self._settled.get(shape, bool(self._get(shape, ("aiNormalize", "normalize"), True)))

    def settle(self, shape: Node) -> None:
        """State the light *shape* from here on by the ``normalize`` it has now, whatever plays
        it: no other app plays what its level is a measure of, and a level told in one measure
        and read in the other is another light's."""
        if self.states(shape)[0] is not None:
            self._settled[shape] = self._normalize_of(self.scene.type(shape), shape)

    def _maya_attrs(self, shape: Node) -> Dict[str, Any]:
        """``attrs["maya"]``: each of :attr:`MAYA_ATTRS` the shape holds off its default."""
        out: Dict[str, Any] = {}
        written = self.written(self.scene.type(shape))
        for attr in self.MAYA_ATTRS:
            said = self.scene.declared(shape, attr)
            if said is None:
                continue
            value = self.scene.get(shape, attr)
            if isinstance(value, (list, tuple)):  # a compound (aiShadowColor)
                value = [float(v) for v in value]
                usual = [float((self.scene.declared(shape, kid) or {}).get("default", 0.0)) for kid in said.get("children", ())]
                if usual and all(abs(a - b) < 1e-6 for a, b in zip(value, usual)):
                    continue
            elif isinstance(value, str) or value is None:
                if value in (None, "", "default"):
                    continue
            elif abs(float(value) - float(written.get(attr, said["default"]))) < 1e-6:
                continue
            out[attr] = value
        return out

    def stated(self, transform: Node, shape: Node) -> Dict[str, Tuple[str, float]]:
        """``{an attribute of the light *shape*: (the key of its statement it is, what its
        number is times there)}`` of each that is that key's alone: what a rig graph calls it
        (``RigNode.STATED``). Its color is no such number: each part of it, in the scene's
        rendering space, is some of all three of the statement's."""
        statement = self._stated(transform, shape, 1.0)
        if statement is None:
            return {}
        exposure = next((name for name in self.EXPOSURE if self.scene.declared(shape, name) is not None), self.EXPOSURE[0])
        sized = {"SphereLight": ("aiRadius",), "DistantLight": ("aiAngle",)}.get(statement["type"], ())
        held = {exposure: ("exposure", 1.0), "intensity": ("intensity", statement["intensity"])}
        held.update({attr: (self.CONTROLS[attr][0], 1.0 / self.CONTROLS[attr][2]) for attr in sized})
        for share, switch in self.SWITCHES.items():  # each is the whole of it but for the other
            moved = self.scene.source(shape, switch) and not self.scene.source(shape, share)
            other = self._number(shape, (share,), 1.0) if moved else float(bool(self._get(shape, (switch,), True)))
            held[switch if moved else share] = self.CONTROLS[share][0], other
        if self.scene.type(shape) == "spotLight":
            held["coneAngle"] = "shaping:cone:angle", 0.5
        return held

    def _stated(self, transform: Node, shape: Node, level: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """*shape*'s statement, at the intensity *level* (its own by default), or None having
        said why."""
        name, kind = self._name(transform), self.scene.type(shape)
        light_type, refusal = self.states(shape)
        if light_type is None:
            self.notices.append(f"The light {name} is {refusal}; it was not stated.")
            return None
        intensity = self._number(shape, ("intensity",), 1.0) if level is None else level
        if not self.whole and self.scene.source(shape, "intensity"):
            self.notices.append(f"The light {name}'s intensity is driven; its value now is stated.")
        if self.whole and self.scene.source(shape, "aiNormalize"):
            self.notices.append(f"The light {name}'s aiNormalize changes as the scene plays, and nothing else plays it: it is stated as it is at the frame the scene is measured at.")
        kelvin = None
        if self._get(shape, ("aiUseColorTemperature",), False):
            kelvin = self._number(shape, ("aiColorTemperature",), 6500.0)
        try:
            conv = LightFactors.to_statement(
                self.HOST,
                kind,
                intensity,
                normalize=self._normalize_of(kind, shape),
                kelvin=kelvin,
                statement_type=light_type,
            )
        except ValueError as error:
            self.notices.append(f"The light {name} was not stated: {error}")
            return None
        statement: Dict[str, Any] = {
            "type": conv.type,
            "intensity": conv.intensity,
            "exposure": self._number(shape, self.EXPOSURE, 0.0),
            "normalize": conv.normalize,
            "color": self._color(shape, name, kelvin),
        }
        if kelvin is not None:
            statement["enableColorTemperature"] = True
        unlit = self.CONTROLS["aiColorTemperature"][1]
        waits = kelvin or self._number(shape, ("aiColorTemperature",), unlit)
        if kelvin is not None or waits != unlit:  # one switched off waits at its number
            statement["colorTemperature"] = waits
        spelled: Dict[str, Any] = {}  # how what the statement says is said on the node, where it could be otherwise
        for share, switch in self.SWITCHES.items():
            amount, on = self._number(shape, (share,), 1.0), bool(self._get(shape, (switch,), True))
            if amount * on != 1.0:
                statement[self.CONTROLS[share][0]] = amount * on
            if not on and not self.scene.source(shape, switch):
                spelled.update({switch: False} if amount == 1.0 else {switch: False, share: amount})
        if not self._get(shape, ("aiCastShadows",), True):
            statement["shadow:enable"] = False
        statement.update(self._size(transform, shape, conv.type, name))
        attrs = spelled if self.whole else self._maya_attrs(shape)
        if kind == "spotLight":
            statement["shaping:cone:angle"] = self._number(shape, ("coneAngle",), 40.0) / 2.0
            if any(self._number(shape, (edge,), 0.0) for edge in ("penumbraAngle", "dropoff")):
                self.notices.append(
                    f"The light {name}'s cone edge rides Maya's own attributes "
                    f"(pending: {LightFactors.pending_note('cone edge')})"
                )
        # One of Maya's own is what its statement is written as.
        if kind in self.ARNOLD or (self.NAMES_REBUILT and kind != self.built_as(statement)):
            attrs[self.NODE_TYPE] = kind
        if attrs:
            statement["attrs"] = {self.HOST: attrs}
        if conv.type == "SphereLight" and statement.get("treatAsPoint") and not conv.normalize and intensity:
            self.notices.append(
                f"The light {name} renders no light in Arnold (a point with "
                "normalize off and radius 0); it is stated as it is set."
            )
        for note in conv.pending:
            self.notices.append(f"The light {name} is stated through a pending factor ({note}: {LightFactors.pending_note(note)})")
        return statement

    @classmethod
    def convert(cls, color: Sequence[float], src: Optional[str], dst: Optional[str]) -> List[float]:
        """*color* from *src* to *dst* (None: Rec.709).

        Raises:
            KeyError: A space pythontk does not convert.
        """
        import numpy as np

        from pythontk.img_utils._img_utils import ImgUtils

        out = ImgUtils.convert_scene_linear(np.asarray(color, dtype=float), src or cls.REC709, dst or cls.REC709)
        return [float(v) for v in out[:3]]

    def _color(self, shape: Node, name: str, kelvin: Optional[float]) -> List[float]:
        """The statement's color: linear Rec.709, unclamped."""
        authored = [float(v) for v in self.scene.get(shape, "color")]
        if kelvin is not None:
            if any(abs(v - 1.0) > 1e-6 for v in authored):
                self.notices.append(
                    f"The light {name}'s color is unused under its color temperature "
                    "(Arnold replaces it); it is not stated."
                )
            try:
                return LightFactors.kelvin_color(kelvin, self.space)
            except KeyError:
                self.notices.append(
                    f"The light {name}'s rendering space {self.space!r} is not one pythontk "
                    "converts; its temperature is stated as a Rec.709 scene renders it."
                )
                return [1.0, 1.0, 1.0]
        if self.scene.source(shape, "color"):
            self.notices.append(f"The light {name}'s color is driven (a texture or a connection); its value now is stated.")
        try:
            color = self.convert(authored, self.space, None)
        except KeyError:
            self.notices.append(
                f"The light {name}'s rendering space {self.space!r} is not one pythontk "
                "converts; its color is stated as authored."
            )
            return authored
        if any(v < -1e-6 for v in color):
            self.notices.append(
                f"The light {name}'s color lies outside Rec.709 ("
                + ", ".join(f"{v:.4g}" for v in color)
                + " in linear Rec.709); it is stated unclamped."
            )
        return color

    def axes(self, transform: Node) -> Tuple[float, float, float]:
        """The lengths of *transform*'s world X, Y and Z axes (its world scale)."""
        m = self.scene.world(transform)
        return tuple(math.sqrt(sum(v * v for v in m[i : i + 3])) for i in (0, 4, 8))

    def _size(self, transform: Node, shape: Node, light_type: str, name: str) -> Dict[str, Any]:
        """The statement's sizes, in world meters."""
        if light_type == "SphereLight":
            radius = self._number(shape, ("aiRadius",), 0.0) / self.CM
            return {"radius": radius, **({"treatAsPoint": True} if radius == 0 else {})}
        if light_type == "DistantLight":
            return {"angle": self._number(shape, ("aiAngle",), 0.0)}
        sx, sy = (side or float(self.whole) for side in self.axes(transform)[:2])
        if light_type == "DiskLight":
            if abs(sx - sy) > self.ROUND * max(sx, sy, 1.0):
                self.notices.append(
                    f"The light {name} is an elliptical disk, which UsdLux has no "
                    "shape for; it is stated round, at its X radius."
                )
            return {"radius": sx / self.CM}
        return {"width": self.PLATE * sx / self.CM, "height": self.PLATE * sy / self.CM}

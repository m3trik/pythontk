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
"""

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.core_utils.engines.lighting.light_statement import LightStatement
from pythontk.file_utils.ma_file.ma_scene import MaScene, Node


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
    #: Arnold's light shapes, which Maya does not count among its own.
    ARNOLD = ("aiAreaLight", "aiSkyDomeLight", "aiMeshLight", "aiPhotometricLight", "aiLightPortal")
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


class MaLights(MaLightTable):
    """The lights of *scene*, each stated.

    Parameters:
        scene: The scene to read, at the frame it stands at.
        space: Its rendering space; ``None`` with color management off (Rec.709).

    Example:
        >>> MaLights(scene, "ACEScg").read(scene.named("key"))
        ([(key, {"type": "SphereLight", "intensity": ...})], [])
    """

    #: How far apart a disk's X and Y radii may be before it is an ellipse.
    ROUND = 1e-4

    def __init__(self, scene: MaScene, space: Optional[str] = None):
        self.scene, self.space = scene, space
        self.notices: List[str] = []

    # ------------------------------------------------------------------ the read
    def read(self, nodes: Iterable[Node]) -> Tuple[List[Tuple[Node, Dict[str, Any]]], List[str]]:
        """``(pairs, notices)``: ``[(transform, statement)]`` for each light under *nodes*
        (transforms, or light shapes) that a statement holds, and a sentence for each it does
        not, and for each stated with something to say."""
        self.notices = []
        out: List[Tuple[Node, Dict[str, Any]]] = []
        held: List[Node] = []
        for transform, shape in self.shapes(nodes):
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
        """Whether a light can light a render: shown, and at more than no intensity."""
        return self.is_shown(shape) and self._number(shape, ("intensity",), 1.0) != 0.0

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
        return entry["states"][0], None

    def _normalize_of(self, kind: str, shape: Node) -> Optional[bool]:
        """The light's normalize, or None where the table has one entry for it."""
        if len(LightFactors.lights(self.HOST)[kind]["factors"]) == 1:
            return None
        return bool(self._get(shape, ("aiNormalize", "normalize"), True))

    def _maya_attrs(self, shape: Node) -> Dict[str, Any]:
        """``attrs["maya"]``: each of :attr:`MAYA_ATTRS` the shape holds off its default."""
        out: Dict[str, Any] = {}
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
            elif abs(float(value) - float(said["default"])) < 1e-6:
                continue
            out[attr] = value
        return out

    def _stated(self, transform: Node, shape: Node) -> Optional[Dict[str, Any]]:
        """*shape*'s statement, or None having said why."""
        name, kind = self._name(transform), self.scene.type(shape)
        light_type, refusal = self.states(shape)
        if light_type is None:
            self.notices.append(f"The light {name} is {refusal}; it was not stated.")
            return None
        intensity = self._number(shape, ("intensity",), 1.0)
        if self.scene.source(shape, "intensity"):
            self.notices.append(f"The light {name}'s intensity is driven; its value now is stated.")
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
            statement["colorTemperature"] = kelvin
        for key, share, switch in (("diffuse", "aiDiffuse", "emitDiffuse"), ("specular", "aiSpecular", "emitSpecular")):
            amount = self._number(shape, (share,), 1.0) * float(bool(self._get(shape, (switch,), True)))
            if amount != 1.0:
                statement[key] = amount
        if not self._get(shape, ("aiCastShadows",), True):
            statement["shadow:enable"] = False
        statement.update(self._size(transform, shape, conv.type, name))
        attrs = self._maya_attrs(shape)
        if kind == "spotLight":
            statement["shaping:cone:angle"] = self._number(shape, ("coneAngle",), 40.0) / 2.0
            if attrs.get("penumbraAngle") or attrs.get("dropoff"):
                self.notices.append(
                    f"The light {name}'s cone edge rides Maya's own attributes "
                    f"(pending: {LightFactors.pending_note('cone edge')})"
                )
        if kind != self.builds(conv.type, statement):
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
        sx, sy, _sz = self.axes(transform)
        if light_type == "DiskLight":
            if abs(sx - sy) > self.ROUND * max(sx, sy, 1.0):
                self.notices.append(
                    f"The light {name} is an elliptical disk, which UsdLux has no "
                    "shape for; it is stated round, at its X radius."
                )
            return {"radius": sx / self.CM}
        return {"width": 2.0 * sx / self.CM, "height": 2.0 * sy / self.CM}

    @classmethod
    def builds(cls, light_type: str, statement: Dict[str, Any]) -> Optional[str]:
        """The Maya light a statement of *light_type* builds by default."""
        if light_type == "SphereLight" and "shaping:cone:angle" in statement:
            return "spotLight"
        return cls.BUILDS.get(light_type)

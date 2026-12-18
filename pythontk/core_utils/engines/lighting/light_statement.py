# !/usr/bin/python
# coding=utf-8
"""One light, stated once in UsdLux's terms.

A light is stated as UsdLux states it, as plain data (:class:`LightStatement`):
each key is a UsdLux input's name without its ``inputs:`` prefix, so a
statement reads as UsdLux and a USD writer maps a key to its attribute one to
one (:meth:`LightStatement.usd_attribute`); the units are UsdLux's (nits,
stops, kelvin, degrees) and every length is in meters. A key left out means
UsdLux's own fallback for the light's type (:meth:`LightStatement.fallback`).
The statement holds the artist's controls, never values folded from them:
UsdLux's definition derives the light from intensity, exposure, color, color
temperature and normalize -- a luminance of intensity times 2 to the exposure
times its color, divided, when ``normalize`` is on, by the light's world-space
surface area -- and its ``colorTemperature`` is USD's own blackbody
(:meth:`ImgUtils.blackbody_rgb <pythontk.ImgUtils.blackbody_rgb>`). What only a
host states rides in ``attrs``, under the host's name.

The conversion from each host's light to the statement and back is the factor
table's (``ptk.LightFactors``, ``light_factors.py``). A format with no UsdLux
states a light in its punctual form (:meth:`LightStatement.punctual`): lux and
candela by UsdLux's own definition, the one conversion each such writer reads.

No USD library is imported here, at any time.
"""

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Mapping, Optional, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec, ValidationResult

_field = SchemaSpec.spec_field
#: A size or an angle: none below 0 (JSON Schema's keywords, ``spec_field(bounds=)``).
_NOT_NEGATIVE = {"minimum": 0}


@dataclass
class LightStatement(SchemaSpec):
    """A light in UsdLux's terms: each key a UsdLux input's name without its
    ``inputs:`` prefix, in UsdLux's units (nits, stops, kelvin, degrees) and
    meters; a key left out is UsdLux's fallback for the type."""

    TYPED = True
    #: The UsdLux types a statement holds: a point and a spot are a SphereLight
    #: (a spot shaped by its cone, so it keeps its radius), the area shapes a
    #: RectLight or DiskLight, a sun a DistantLight. A CylinderLight is held in
    #: UsdLux's terms, but no host light states or builds one until a consumer
    #: does (the factor table's ``states``).
    TYPES = ("SphereLight", "RectLight", "DiskLight", "CylinderLight", "DistantLight")
    #: Each type's own keys (its sizes, a DistantLight's angle): a key of
    #: another type's is an error.
    SIZES: ClassVar[Dict[str, Tuple[str, ...]]] = {
        "SphereLight": ("radius", "treatAsPoint"),
        "RectLight": ("width", "height"),
        "DiskLight": ("radius",),
        "CylinderLight": ("radius", "length"),
        "DistantLight": ("angle",),
    }
    #: The keys every type reads.
    COMMON = (
        "intensity",
        "exposure",
        "color",
        "normalize",
        "enableColorTemperature",
        "colorTemperature",
        "diffuse",
        "specular",
        "shadow:enable",
    )
    #: The keys of a light shaped by a cone (UsdLux's ShapingAPI).
    SHAPING = ("shaping:cone:angle", "shaping:cone:softness")
    #: UsdLux's fallbacks: what a key left out means (:meth:`fallback`).
    FALLBACKS: ClassVar[Dict[str, Any]] = {
        "intensity": 1.0,
        "exposure": 0.0,
        "color": (1.0, 1.0, 1.0),
        "normalize": False,
        "enableColorTemperature": False,
        "colorTemperature": 6500.0,
        "diffuse": 1.0,
        "specular": 1.0,
        "shadow:enable": True,
        "shaping:cone:angle": 90.0,
        "shaping:cone:softness": 0.0,
        "radius": 0.5,
        "treatAsPoint": False,
        "width": 1.0,
        "height": 1.0,
        "length": 1.0,
        "angle": 0.53,
    }
    #: A type's own fallback where it differs from :attr:`FALLBACKS`.
    TYPE_FALLBACKS: ClassVar[Dict[str, Dict[str, Any]]] = {
        "DistantLight": {"intensity": 50000.0},
    }
    #: Keys USD holds as plain attributes, not inputs (:meth:`usd_attribute`).
    ATTRIBUTES = ("treatAsPoint",)
    #: The sizes whose product is a light's emitting surface, by type: a type
    #: here with a resolved size of 0 has no area, so is no light (a
    #: SphereLight of radius 0 is a point, a DistantLight has no surface).
    AREAS: ClassVar[Dict[str, Tuple[str, ...]]] = {
        "RectLight": ("width", "height"),
        "DiskLight": ("radius",),
        "CylinderLight": ("radius", "length"),
    }
    #: A punctual spot's limits (``KHR_lights_punctual``): its widest half
    #: angle in degrees, and how far below its outer angle an inner one is
    #: kept, as a share of it (glTF takes no inner angle at its outer).
    PUNCTUAL_WIDEST = 90.0
    PUNCTUAL_CONE_EDGE = 1e-6

    type: str = _field(help="The UsdLux type.", required=True, choices=TYPES)
    intensity: float = _field(help="Intensity, nits.")
    exposure: float = _field(help="Exposure, stops: the light times 2 to it.")
    color: Tuple[float, float, float] = _field(
        help="Linear Rec.709 color, unclamped (a color outside Rec.709 keeps "
        "its negative component)."
    )
    normalize: bool = _field(
        help="Intensity divided by the light's world-space surface area: its "
        "power then holds whatever its size."
    )
    enable_color_temperature: bool = _field(
        help="The color multiplied by colorTemperature's blackbody.",
        key="enableColorTemperature",
    )
    color_temperature: float = _field(
        help="Color temperature, kelvin: USD's own blackbody, at the luminance of white.",
        key="colorTemperature",
        bounds={"exclusiveMinimum": 0},
    )
    diffuse: float = _field(help="Its diffuse contribution's multiplier.")
    specular: float = _field(help="Its specular contribution's multiplier.")
    shadow_enable: bool = _field(help="Whether it casts shadows.", key="shadow:enable")
    radius: float = _field(
        help="A SphereLight's, DiskLight's or CylinderLight's radius, meters.",
        bounds=_NOT_NEGATIVE,
    )
    treat_as_point: bool = _field(
        help="A SphereLight renderers may treat as a point (radius 0).",
        key="treatAsPoint",
    )
    width: float = _field(help="A RectLight's width (its local X), meters.", bounds=_NOT_NEGATIVE)
    height: float = _field(help="A RectLight's height (its local Y), meters.", bounds=_NOT_NEGATIVE)
    length: float = _field(help="A CylinderLight's length (its local X), meters.", bounds=_NOT_NEGATIVE)
    angle: float = _field(help="A DistantLight's angular diameter, degrees.", bounds=_NOT_NEGATIVE)
    shaping_cone_angle: float = _field(
        help="A cone's half angle, degrees (a spot): past 0, to 180 (UsdLux allows a cone past 90).",
        key="shaping:cone:angle",
        bounds={"exclusiveMinimum": 0, "maximum": 180},
    )
    shaping_cone_softness: float = _field(
        help="A cone's soft edge, 0 (hard) to 1.",
        key="shaping:cone:softness",
        bounds={"minimum": 0, "maximum": 1},
    )
    attrs: Dict[str, Dict[str, Any]] = _field(
        help="What only a host states: {host: {attribute: value}}, by the host's names."
    )

    @classmethod
    def keys_of(cls, light_type: str) -> Tuple[str, ...]:
        """The keys a light of *light_type* reads (its cone's too), ``type`` and ``attrs`` aside."""
        return cls.COMMON + cls.SIZES.get(light_type, ()) + (
            cls.SHAPING if light_type != "DistantLight" else ()
        )

    @classmethod
    def fallback(cls, light_type: str, key: str) -> Any:
        """UsdLux's fallback for *key* on a light of *light_type*: what the key left out means.

        Raises:
            KeyError: *key* is no key of the statement's.
        """
        own = cls.TYPE_FALLBACKS.get(light_type, {})
        return own[key] if key in own else cls.FALLBACKS[key]

    @classmethod
    def resolved(cls, statement: Dict[str, Any]) -> Dict[str, Any]:
        """*statement* with every key its type reads: its own value, else UsdLux's fallback."""
        light_type = statement["type"]
        out: Dict[str, Any] = {"type": light_type}
        for key in cls.keys_of(light_type):
            value = statement.get(key, cls.fallback(light_type, key))
            out[key] = list(value) if isinstance(value, tuple) else value
        return out

    @classmethod
    def usd_attribute(cls, key: str) -> str:
        """The USD attribute *key* states: ``inputs:<key>``, or the key itself
        where USD holds it as a plain attribute (``treatAsPoint``)."""
        return key if key in cls.ATTRIBUTES else f"inputs:{key}"

    @classmethod
    def is_point(cls, statement: Mapping[str, Any]) -> bool:
        """Whether *statement* is a point: a SphereLight with ``treatAsPoint``
        on (UsdLux's zero-radius point) or a radius of 0. A point has no
        surface, so ``normalize`` changes nothing of it: every format draws it
        as the normalized sphere's limit (:meth:`punctual`).

        Example:
            >>> LightStatement.is_point({"type": "SphereLight", "radius": 0.0})
            True
        """
        resolved = cls.resolved(dict(statement))
        return resolved["type"] == "SphereLight" and bool(
            resolved["treatAsPoint"] or float(resolved["radius"]) == 0.0
        )

    @staticmethod
    def level(intensity: Any, exposure: Any = 0.0) -> float:
        """A light's level: its *intensity* times 2 to its *exposure* stops. UsdLux's
        definition, stated once: every reader and writer of a light asks it.

        Example:
            >>> LightStatement.level(2.0, 5.0)
            64.0
        """
        return float(intensity) * 2.0 ** float(exposure)

    @classmethod
    def punctual(cls, statement: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """*statement* as a punctual light -- a sun, a point or a spot, with no
        size -- in the terms and units of glTF's ``KHR_lights_punctual``: what a
        format with no UsdLux states of a light, each of its writers converting
        from this one form.

        By UsdLux's definition a light's luminance is its intensity times 2 to
        the exposure (times its color, and its blackbody where
        ``enableColorTemperature`` is on), divided by its surface area where
        ``normalize`` is on. So a DistantLight is ``directional`` at that
        illuminance in lux (not normalized: times what its disk subtends, pi
        sin^2 of half its angle), and a SphereLight a ``point`` -- a ``spot``
        where the statement states a cone -- at its radiant intensity in
        candela: its luminance times its projected area, pi r^2 (normalized,
        a quarter of its intensity whatever its radius). A point
        (:meth:`is_point`) has no surface to normalize by, so it is the
        normalized sphere's limit as its radius goes to 0 -- a quarter of its
        intensity whatever ``normalize`` says, the one finite answer, where
        the literal definition gives a radius of 0 no light. A cone is glTF's two
        half angles in radians: the outer the cone's angle (glTF holds none
        past 90 degrees), the inner its hard part, ``angle * (1 - softness)``,
        kept below the outer as glTF requires. The color is linear Rec.709
        within 0 to 1: what passes 1 is folded into the intensity, and a
        negative component (a color outside Rec.709) is no light.

        What a punctual light has no place for is not in it: a sphere's
        radius, the diffuse and specular multipliers, whether it casts
        shadows.

        Parameters:
            statement: A light statement (a key left out is UsdLux's fallback).

        Returns:
            ``{"type", "color", "intensity"}`` and, for a spot, ``"spot"``
            (``innerConeAngle``, ``outerConeAngle``); ``None`` for a light
            with a surface, which no punctual light states (a RectLight, a
            DiskLight, a CylinderLight), and for one of negative intensity,
            which takes light away: a renderer's device that glTF, whose
            intensity has a minimum of 0, has no form for. Not clamped to 0,
            which would ship a light that does nothing in place of saying the
            file's light is not there.

        Example:
            >>> LightStatement.punctual({"type": "SphereLight", "intensity": 4.0, "normalize": True})
            {'type': 'point', 'color': [1.0, 1.0, 1.0], 'intensity': 1.0}
        """
        resolved = cls.resolved(dict(statement))
        light_type = resolved["type"]
        if light_type in cls.AREAS:
            return None
        level = cls.level(resolved["intensity"], resolved["exposure"])
        if level < 0.0:  # a light that takes light away: glTF's intensity has a minimum of 0
            return None
        color = [float(c) for c in resolved["color"]]
        if resolved["enableColorTemperature"]:
            from pythontk.img_utils._img_utils import ImgUtils

            warm = ImgUtils.blackbody_rgb(float(resolved["colorTemperature"]))
            color = [c * w for c, w in zip(color, warm)]
        color = [max(0.0, c) for c in color]
        peak = max(color)
        if peak > 1.0:
            level, color = level * peak, [c / peak for c in color]
        if light_type == "DistantLight":
            if not resolved["normalize"]:
                level *= math.pi * math.sin(math.radians(float(resolved["angle"])) / 2.0) ** 2
            return {"type": "directional", "color": color, "intensity": level}
        if resolved["normalize"] or cls.is_point(resolved):
            level /= 4.0
        else:
            level *= math.pi * float(resolved["radius"]) ** 2
        if "shaping:cone:angle" not in statement:
            return {"type": "point", "color": color, "intensity": level}
        angle = float(resolved["shaping:cone:angle"])
        outer = math.radians(min(angle, cls.PUNCTUAL_WIDEST))
        inner = math.radians(angle * (1.0 - float(resolved["shaping:cone:softness"])))
        return {
            "type": "spot",
            "color": color,
            "intensity": level,
            "spot": {
                "innerConeAngle": min(inner, outer * (1.0 - cls.PUNCTUAL_CONE_EDGE)),
                "outerConeAngle": outer,
            },
        }

    @classmethod
    def validate(cls, data: Any) -> ValidationResult:
        """:meth:`SchemaSpec.validate` (each declared range among it), and what
        is no light: a key another type has, a number that is not finite (a
        color's components too; ``attrs`` are the host's own), and a rect,
        disk or cylinder with no area (:attr:`AREAS`, each size resolved)."""
        res = super().validate(data)
        if not isinstance(data, dict):
            return res
        specs = cls._specs()
        for key in cls.COMMON:
            if specs[key].get("bounds"):
                continue  # its range says it, finite or not
            value = data.get(key)
            if isinstance(value, (list, tuple)) and not all(
                cls._finite(v) for v in value
            ):
                res.errors.append(f"{key}: {list(value)!r} holds a number that is not finite")
            elif isinstance(value, float) and not math.isfinite(value):
                res.errors.append(f"{key}: {value!r} is not a finite number")
        light_type = data.get("type")
        if light_type not in cls.TYPES:
            return res
        own = set(cls.SIZES[light_type])
        for key in data:
            if any(key in sizes for sizes in cls.SIZES.values()) and key not in own:
                res.errors.append(f"{key}: a {light_type} has no {key}")
            elif key in cls.SHAPING and light_type == "DistantLight":
                res.errors.append(f"{key}: a DistantLight has no cone")
        flat = [
            key
            for key in cls.AREAS.get(light_type, ())
            if cls._finite(size := data.get(key, cls.fallback(light_type, key)))
            and size == 0
        ]
        if flat:
            res.errors.append(
                f"{', '.join(flat)}: a {light_type} of {' and '.join(f'{k} 0' for k in flat)} "
                "has no area, so is no light"
            )
        return res

    @staticmethod
    def _finite(value: Any) -> bool:
        """Whether *value* is a number that is finite (a bool is no number)."""
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )


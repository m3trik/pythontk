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
table's (``ptk.LightFactors``, ``light_factors.py``).

No USD library is imported here, at any time.
"""

import math
from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Tuple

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


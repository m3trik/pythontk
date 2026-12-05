# !/usr/bin/python
# coding=utf-8
"""One light, stated once in UsdLux's terms, and the factor table between each host's light and it.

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

:class:`LightFactors` is the whole conversion from each host's light to the
statement and back, per light type and per ``normalize``: data
(``light_factors.json``, versioned), derived from UsdLux's definition and each
renderer's own model, and measured. An entry the proof has not measured yet is
pending: a conversion through it says so by name, and one with no factor yet
is refused.

No USD library is imported here, at any time.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Dict, List, NamedTuple, Optional, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec, ValidationResult

_field = SchemaSpec.spec_field


@dataclass
class LightStatement(SchemaSpec):
    """A light in UsdLux's terms: each key a UsdLux input's name without its
    ``inputs:`` prefix, in UsdLux's units (nits, stops, kelvin, degrees) and
    meters; a key left out is UsdLux's fallback for the type."""

    TYPED = True
    #: The UsdLux types the hosts build: a point and a spot are a SphereLight
    #: (a spot shaped by its cone, so it keeps its radius), the area shapes a
    #: RectLight, DiskLight or CylinderLight, a sun a DistantLight.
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
    )
    diffuse: float = _field(help="Its diffuse contribution's multiplier.")
    specular: float = _field(help="Its specular contribution's multiplier.")
    shadow_enable: bool = _field(help="Whether it casts shadows.", key="shadow:enable")
    radius: float = _field(help="A SphereLight's, DiskLight's or CylinderLight's radius, meters.")
    treat_as_point: bool = _field(
        help="A SphereLight renderers may treat as a point (radius 0).",
        key="treatAsPoint",
    )
    width: float = _field(help="A RectLight's width (its local X), meters.")
    height: float = _field(help="A RectLight's height (its local Y), meters.")
    length: float = _field(help="A CylinderLight's length (its local X), meters.")
    angle: float = _field(help="A DistantLight's angular diameter, degrees.")
    shaping_cone_angle: float = _field(
        help="A cone's half angle, degrees (a spot).", key="shaping:cone:angle"
    )
    shaping_cone_softness: float = _field(
        help="A cone's soft edge, 0 (hard) to 1.", key="shaping:cone:softness"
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
        """:meth:`SchemaSpec.validate`, and a key another type has is an error."""
        res = super().validate(data)
        if isinstance(data, dict) and data.get("type") in cls.TYPES:
            own = set(cls.SIZES[data["type"]])
            for key in data:
                if any(key in sizes for sizes in cls.SIZES.values()) and key not in own:
                    res.errors.append(f"{key}: a {data['type']} has no {key}")
                elif key in cls.SHAPING and data["type"] == "DistantLight":
                    res.errors.append(f"{key}: a DistantLight has no cone")
        return res


class LightConversion(NamedTuple):
    """One light's intensity through the factor table (:class:`LightFactors`)."""

    #: The statement's type (to the statement) or the host's light (from it).
    type: str
    #: The statement's ``normalize``, which the host light's is where it has one.
    normalize: bool
    intensity: float
    #: The pending notes the conversion went through, by name.
    pending: Tuple[str, ...]


class _LightFactorsInternal(object):
    """The table's data and its lookups, behind :class:`LightFactors`."""

    #: The table, beside this module.
    _FILE = Path(__file__).with_name("light_factors.json")
    _data: ClassVar[Optional[Dict[str, Any]]] = None

    @classmethod
    def _table(cls) -> Dict[str, Any]:
        """The table, read once.

        Raises:
            ValueError: The file's version is not :attr:`LightFactors.VERSION`.
        """
        if _LightFactorsInternal._data is None:
            data = json.loads(cls._FILE.read_text(encoding="utf-8"))
            if data.get("version") != LightFactors.VERSION:
                raise ValueError(
                    f"{cls._FILE.name} is version {data.get('version')}, "
                    f"LightFactors reads {LightFactors.VERSION}."
                )
            _LightFactorsInternal._data = data
        return _LightFactorsInternal._data

    @classmethod
    def _host(cls, host: str) -> Dict[str, Any]:
        hosts = cls._table()["hosts"]
        if host not in hosts:
            raise ValueError(f"The light factor table has no host {host!r} ({', '.join(hosts)}).")
        return hosts[host]

    @staticmethod
    def _says(normalize: Optional[bool]) -> str:
        return "" if normalize is None else f" with normalize {'on' if normalize else 'off'}"

    @classmethod
    def _entry(
        cls, host: str, light_type: str, normalize: Optional[bool]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """``(the light's entry, its factor for normalize)``.

        Raises:
            ValueError: The table refuses the light, has no factor for it, or
                its factor is pending with none yet -- each naming the light.
        """
        spec = cls._host(host)
        label = spec["label"]
        if light_type in spec["refused"]:
            raise ValueError(
                f"{label} {light_type} is {spec['refused'][light_type]}: the factor table "
                f"has no entry for it."
            )
        light = spec["lights"].get(light_type)
        if light is None:
            raise ValueError(
                f"The light factor table has no {label} light {light_type!r} "
                f"({', '.join(spec['lights'])})."
            )
        factors = light["factors"]
        if normalize is None:
            if len(factors) > 1:
                raise ValueError(
                    f"{label} {light_type} has a factor per normalize: say which."
                )
            factor = factors[0]
        else:
            factor = next((f for f in factors if f["normalize"] == bool(normalize)), None)
            if factor is None:
                raise ValueError(
                    f"The light factor table (version {LightFactors.VERSION}) has no "
                    f"factor for {label} {light_type}{cls._says(normalize)}."
                )
        if "scale" not in factor:
            name = factor["pending"]
            raise ValueError(
                f"{label} {light_type}{cls._says(normalize)}: its factor is pending "
                f"the proof ({name!r}: {cls._table()['pending'][name]})"
            )
        return light, factor

    @classmethod
    def _check_radius(
        cls, host: str, light_type: str, factor: Dict[str, Any], radius: Optional[float]
    ) -> None:
        """Refuse *factor* where its radius 0 draws otherwise (``radius_0``)
        and *radius* is 0 or unsaid, naming its pending note."""
        name = factor.get("radius_0")
        if name and not radius:
            raise ValueError(
                f"{cls.label(host)} {light_type}{cls._says(factor['normalize'])} at radius 0 "
                f"(or a radius unsaid): its factor is pending the proof "
                f"({name!r}: {cls._table()['pending'][name]})"
            )

    @classmethod
    def _factor(
        cls, host: str, factor: Dict[str, Any], meters_per_unit: Optional[float]
    ) -> Tuple[float, Tuple[str, ...]]:
        """``(host -> statement multiplier, pending names)`` of *factor*."""
        spec = cls._host(host)
        pending = [factor["pending"]] if factor.get("pending") else []
        unit_power = factor.get("unit_power", 0)
        s = spec["meters_per_unit"]
        if s is None:
            s = 1.0 if meters_per_unit is None else float(meters_per_unit)
        value = factor["scale"] * math.pi ** factor.get("pi_power", 0) * s**unit_power
        return value, tuple(pending)


class LightFactors(_LightFactorsInternal):
    """The light factor table: each host's light to the statement and back.

    ``statement intensity = host intensity x scale x pi^pi_power x
    s^unit_power``, per host light type and per ``normalize`` (the table's
    ``about`` says it whole), where *s* is the meters one of the renderer's
    length units is: fixed where the renderer renders in one unit whatever the
    scene's, else the scene's (``meters_per_unit``). Exposure carries as
    exposure. A kelvin light's level follows the host renderer's model
    (:meth:`kelvin_factor`).

    Pending entries are named (:meth:`pending_note`): a conversion through one
    lists it in its ``pending``, and one with no factor yet raises.

    Example:
        >>> LightFactors.to_statement(host, "pointLight", 2.5)   # doctest: +SKIP
        LightConversion(type='SphereLight', normalize=True, intensity=0.001, pending=())
    """

    #: The table's version: a rig records it (``source.table``), so a later
    #: correction can upgrade what it wrote.
    VERSION = 1
    #: The result of a conversion.
    Conversion = LightConversion

    @classmethod
    def hosts(cls) -> Tuple[str, ...]:
        """The hosts the table converts, by their names."""
        return tuple(cls._table()["hosts"])

    @classmethod
    def label(cls, host: str) -> str:
        """*host*'s name, as a sentence says it."""
        return cls._host(host)["label"]

    @classmethod
    def lights(cls, host: str) -> Dict[str, Dict[str, Any]]:
        """``{light type: entry}`` for *host*: what each states (``states``)
        and its ``factors``, one per ``normalize``."""
        return cls._host(host)["lights"]

    @classmethod
    def meters_per_unit(cls, host: str) -> Optional[float]:
        """The meters one of *host*'s renderer's length units is, where it is
        fixed whatever the scene's; ``None`` where it is the scene's."""
        return cls._host(host)["meters_per_unit"]

    @classmethod
    def refusal(cls, host: str, light_type: str) -> Optional[str]:
        """What *host*'s light of *light_type* is, where the table refuses it
        (a light the statement does not hold); ``None`` otherwise."""
        return cls._host(host)["refused"].get(light_type)

    @classmethod
    def host_of(cls, light_type: str) -> Optional[str]:
        """The host whose light type *light_type* is (one it refuses too); ``None`` for none."""
        for host, spec in cls._table()["hosts"].items():
            if light_type in spec["lights"] or light_type in spec["refused"]:
                return host
        return None

    @classmethod
    def pending_note(cls, name: str) -> str:
        """What the pending entry *name* waits for."""
        return cls._table()["pending"][name]

    @classmethod
    def measured(cls) -> List[Dict[str, Any]]:
        """The proof's cases: ``{"case", "from": [host, light], "to": [host,
        light], "normalize", "measured"}``, the receiving host's value per unit
        of the sending host's for equal light on the card."""
        return [dict(c) for c in cls._table()["measured"]["cases"]]

    @classmethod
    def cards(cls) -> List[Dict[str, Any]]:
        """The proof of the statement: ``{"case", "light", "E", "xy"}``, the
        irradiance (and chromaticity) a statement lights the card with at 1 m,
        which every host's build of it renders within 5 percent (and 0.01)."""
        return [dict(c) for c in cls._table()["measured"]["cards"]["cases"]]

    @classmethod
    def kelvin_factor(cls, host: str, kelvin: float) -> float:
        """The factor a kelvin light's intensity takes on its way to the statement.

        A renderer that keeps the color temperature's brightest channel at
        white (``brightest_channel``) renders it ``max(rgb)`` dimmer than
        USD's blackbody at the luminance of white: the read multiplies by
        ``1 / max(rgb)``, the build by ``max(rgb)``. One that follows USD's is 1.
        """
        if cls._host(host)["kelvin"]["level"] != "brightest_channel":
            return 1.0
        from pythontk.img_utils._img_utils import ImgUtils

        return 1.0 / max(ImgUtils.blackbody_rgb(kelvin))

    @classmethod
    def to_statement(
        cls,
        host: str,
        light_type: str,
        intensity: float,
        normalize: Optional[bool] = None,
        kelvin: Optional[float] = None,
        meters_per_unit: Optional[float] = None,
        statement_type: Optional[str] = None,
        radius: Optional[float] = None,
    ) -> LightConversion:
        """*host*'s light of *light_type* at *intensity*, as the statement's intensity.

        Parameters:
            host: The host (:meth:`hosts`).
            light_type: The host's light type, as the host spells it.
            intensity: The host's intensity value.
            normalize: The host light's normalize; ``None`` for a light with
                one entry (no normalize of its own).
            kelvin: Its color temperature, where it uses one (:meth:`kelvin_factor`).
            meters_per_unit: The scene's, where the renderer renders in scene
                units (else it is ignored); default 1.
            statement_type: Which of the types the light states (``states``:
                an area light's shape); default its first.
            radius: Its radius, where it has one: an entry whose radius 0
                draws otherwise (``radius_0``) is refused at 0 or unsaid.

        Returns:
            LightConversion: the statement's type, normalize and intensity.

        Raises:
            ValueError: The table refuses the light, has no factor for it, or
                its factor is pending with none yet (at its radius); or
                *statement_type* is not one the light states.
        """
        light, factor = cls._entry(host, light_type, normalize)
        cls._check_radius(host, light_type, factor, radius)
        if statement_type is None:
            statement_type = light["states"][0]
        elif statement_type not in light["states"]:
            raise ValueError(
                f"{cls.label(host)} {light_type} states {', '.join(light['states'])}, "
                f"not {statement_type}."
            )
        value, pending = cls._factor(host, factor, meters_per_unit)
        if kelvin is not None:
            value *= cls.kelvin_factor(host, kelvin)
            note = cls._host(host)["kelvin"].get("pending")
            pending += (note,) if note else ()
        return LightConversion(statement_type, factor["normalize"], intensity * value, pending)

    @classmethod
    def from_statement(
        cls,
        host: str,
        light_type: str,
        intensity: float,
        normalize: bool,
        kelvin: Optional[float] = None,
        meters_per_unit: Optional[float] = None,
        radius: Optional[float] = None,
    ) -> LightConversion:
        """The statement's *intensity* as *host*'s light of *light_type*: the
        inverse of :meth:`to_statement`.

        Parameters:
            host: The host (:meth:`hosts`).
            light_type: The host's light type the build makes.
            intensity: The statement's intensity.
            normalize: The statement's normalize.
            kelvin: Its color temperature, where it enables one.
            meters_per_unit: As :meth:`to_statement`.
            radius: The statement's radius (0 for a point), as :meth:`to_statement`.

        Returns:
            LightConversion: *light_type*, the host light's normalize and its intensity.

        Raises:
            ValueError: As :meth:`to_statement`: the host's light has no factor
                for the statement's normalize, among others.
        """
        _light, factor = cls._entry(host, light_type, normalize)
        cls._check_radius(host, light_type, factor, radius)
        value, pending = cls._factor(host, factor, meters_per_unit)
        if kelvin is not None:
            value *= cls.kelvin_factor(host, kelvin)
            note = cls._host(host)["kelvin"].get("pending")
            pending += (note,) if note else ()
        return LightConversion(light_type, factor["normalize"], intensity / value, pending)

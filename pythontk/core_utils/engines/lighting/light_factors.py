# !/usr/bin/python
# coding=utf-8
"""The light factor table: the whole conversion from each host's light to the
light statement (``ptk.LightStatement``) and back.

:class:`LightFactors` reads ``light_factors.json`` beside it (versioned): per
host light type and per ``normalize``, derived from UsdLux's definition and each
renderer's own model, and measured. An entry the proof has not measured yet is
pending: a conversion through it says so by name, and one with no factor yet is
refused. Both hosts' light adapters and the light rig's upgrade read it.

A spot's cone edge is a stated departure, not a gap to close: the center and
the cone angle carry, and the edge's falloff is each host's own (its values
ride in ``attrs``), since not every host's edge can draw the softness UsdLux
states. The table's ``cone edge`` note says what was measured, and a light rig's
upgrade names each spot it applies to.
"""

import json
import math
from pathlib import Path
from typing import Any, ClassVar, Dict, List, NamedTuple, Optional, Tuple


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
        >>> host = LightFactors.host_of("pointLight")
        >>> LightFactors.to_statement(host, "pointLight", 2.5, normalize=True)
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
    def bare_scale(cls, host: str, light_type: str) -> float:
        """How many times its value a normalized light of *host*'s *light_type* takes to be
        one with normalize off at radius 0 (a sun's angle 0), where the renderer draws that; 0
        where it draws nothing. No statement holds it, so a reader states the normalized one."""
        factors = cls._host(host)["lights"][light_type]["factors"]
        return float(next((factor.get("radius_0_scale", 0) for factor in factors if not factor["normalize"]), 0))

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

    @staticmethod
    def kelvin_color(kelvin: float, space: Optional[str]) -> List[float]:
        """The statement's color for a light whose renderer replaces its color
        with its color temperature, drawing the temperature's Rec.709
        blackbody as *space*'s primaries (measured: MtoA in ACEScg): what turns
        USD's blackbody into that. White in a Rec.709 space or none; a channel
        the blackbody does not carry (blue, at or below about 1500 K)
        multiplies zero, so it is stated as 1.0.

        Raises:
            KeyError: A space pythontk does not convert.
        """
        if space is None:
            return [1.0, 1.0, 1.0]
        import numpy as np

        from pythontk.img_utils._img_utils import ImgUtils

        blackbody = np.asarray(ImgUtils.blackbody_rgb(float(kelvin)), np.float64)
        rendered = ImgUtils.convert_scene_linear(blackbody, space)
        if rendered is blackbody:  # drawn in the blackbody's own space
            return [1.0, 1.0, 1.0]
        return [float(r) / float(b) if b else 1.0 for r, b in zip(rendered, blackbody)]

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
            radius: Its radius, or a sun's angle, where it has one: an entry whose radius 0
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

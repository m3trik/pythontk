# !/usr/bin/python
# coding=utf-8
"""A version 1 light rig read as version 2: the body of :meth:`LightRigPayload.upgrade`.

A version 1 rig is read as the host that saved it built it: its intensities in
that host's terms (through ``ptk.LightFactors``), its colors in that host's
rendering space, its lengths in centimeters and its angles in degrees. How
version 1 spells each host's light is data (``light_rig_v1.json``); which
host saved a rig is read from its ``host`` key, else its lights' type names,
else its source tool. A light's host attributes become what the host's version
2 read states, no more. A light the statement does not hold yet (a gobo,
textures or filters, a photometric light, a shape UsdLux has none for, a type
or a key version 1 does not declare) is left out of the upgraded rig, the rest
upgrading. What cannot be read otherwise is refused, naming the rig and the
cure; what was assumed or left out is said once, in the notice, each light
left out by name with why and its cure.
"""

import copy
import dataclasses
import json
import math
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Tuple

from pythontk.core_utils.engines.lighting.light_rig import LightRig
from pythontk.core_utils.engines.lighting.light_rig_payload import (
    LightRigLight,
    LightRigStatement,
)
from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.math_utils.quaternion import Quaternion

#: Meters per centimeter: version 1's lengths.
_CM = 0.01


class _LeftOut(Exception):
    """A light the statement does not hold yet: left out of the upgraded rig,
    its sentence (the light, why, the cure) said in the notice."""


class _LightRigUpgrade(object):
    """One version 1 rig on its way to version 2 (see the module docstring).

    Parameters:
        payload: The version 1 rig; never modified.
        name: What its sentences call it (its library name); default its group.
    """

    _FILE = Path(__file__).with_name("light_rig_v1.json")
    _data: ClassVar[Optional[Dict[str, Any]]] = None
    #: The keys a version 1 light declares.
    _LIGHT_KEYS = frozenset(f.name for f in dataclasses.fields(LightRigLight))
    #: What a version 1 light may carry that the statement does not hold yet.
    _UNSTATED = ("textures", "filters", "gobo")

    def __init__(self, payload: Dict[str, Any], name: Optional[str] = None):
        self.payload = payload
        self.name = name or payload.get("group") or "(unnamed)"
        self.host: str = ""
        self.spec: Dict[str, Any] = {}
        #: Pending notes the lights went through: ``{note name: [light]}``.
        self.pending: Dict[str, List[str]] = {}
        self.notes: List[str] = []
        self.colored = False
        self.outside: List[str] = []
        #: The lights left out, each its sentence (:class:`_LeftOut`).
        self.left_out: List[str] = []

    @classmethod
    def data(cls) -> Dict[str, Any]:
        if _LightRigUpgrade._data is None:
            _LightRigUpgrade._data = json.loads(cls._FILE.read_text(encoding="utf-8"))
        return _LightRigUpgrade._data

    def refused(self, sentence: str) -> ValueError:
        return ValueError(f"Light rig {self.name!r}: {sentence}")

    # ------------------------------------------------------------------ the rig
    def run(self) -> Tuple[Dict[str, Any], str]:
        """``(the version 2 payload, the notice)``.

        Raises:
            ValueError: The rig cannot be read, in one sentence naming it and the cure.
        """
        version = self.payload.get("version")
        if version != 1:
            raise self.refused(f"it is version {version}: only version 1 upgrades to 2.")
        if self.payload.get("lights"):
            self.host, why = self._saving_host()
            self.spec = self.data()["hosts"][self.host]
        lights = []
        for light in self.payload.get("lights") or []:
            try:
                lights.append(self._light(light))
            except _LeftOut as left:
                self.left_out.append(str(left))
        out: Dict[str, Any] = {"version": 2}
        for key, value in self.payload.items():
            if key not in ("version", "host"):
                out[key] = lights if key == "lights" else copy.deepcopy(value)
        out.setdefault("lights", lights)
        source = dict(out.get("source") or {})
        source["table"] = LightFactors.VERSION
        if not self.host:  # no light to read: no host read it
            source.pop("host", None)
            out["source"] = source
            return out, (
                f"Light rig {self.name!r} upgraded from version 1 to 2: it holds no "
                "lights, only overrides, which version 2 keeps as they are."
            )
        source["host"] = self.host
        out["source"] = source
        return out, self._notice(why)

    def _saving_host(self) -> Tuple[str, str]:
        """``(the host that saved the rig, what says so)``."""
        hosts = LightFactors.hosts()
        spelled: Dict[str, List[str]] = {}
        for light in self.payload.get("lights") or []:
            host = LightFactors.host_of(str(light.get("type")))
            if host:
                spelled.setdefault(host, []).append(str(light.get("type")))
        said = " or ".join(f'"host": "{h}"' for h in hosts)
        named = self.payload.get("host")
        if named is not None:
            if named not in hosts:
                raise self.refused(
                    f'its "host" is {named!r}, which is no host a rig is read as: '
                    f'make it {said}.'
                )
            others = sorted({t for h, types in spelled.items() if h != named for t in types})
            if others:
                raise self.refused(
                    f'its "host" is {named!r}, but its lights {", ".join(others)} are '
                    f"another host's: a rig is saved by one host; correct its "
                    f'"host" or those lights.'
                )
            return named, 'its "host" key'
        if len(spelled) > 1:
            types = sorted({t for types in spelled.values() for t in types})
            raise self.refused(
                f"its lights are spelled as more than one host's ({', '.join(types)}): "
                f"a rig is saved by one host; respell them as the one that saved it "
                f"and save it again."
            )
        if spelled:
            host = next(iter(spelled))
            return host, f"its lights' types: {', '.join(sorted(set(spelled[host])))}"
        tool = str((self.payload.get("source") or {}).get("tool") or "")
        for host in hosts:
            if any(tool.startswith(p) for p in self.data()["hosts"][host]["source_tools"]):
                return host, f"its source tool, {tool!r}"
        raise self.refused(
            "its lights are spelled the host-neutral way and nothing says which host "
            f'saved it: add {said} beside its "version" (the host whose scene it '
            "was saved in) and load it again."
        )

    def _notice(self, why: str) -> str:
        label = LightFactors.label(self.host)
        parts = [
            f"Light rig {self.name!r} upgraded from version 1 to 2 as {label} saved "
            f"it ({why}), through light factor table version {LightFactors.VERSION}."
        ]
        if self.colored:
            parts.append(
                f"Its colors were read in {self.spec['rendering_space']}, {label}'s "
                f"default rendering space: version 1 does not record its own."
            )
        if LightFactors.meters_per_unit(self.host) is None:
            parts.append(
                "Its intensities were read as in a scene of one meter per unit: "
                "version 1 does not record its scene's."
            )
        for note, lights in self.pending.items():
            parts.append(
                f"Pending the proof ({note}): {', '.join(lights)}. "
                f"{LightFactors.pending_note(note)}"
            )
        if self.outside:
            parts.append(
                f"Colors outside Rec.709, kept unclamped: {', '.join(self.outside)}."
            )
        if self.left_out:
            parts.append(
                "The light statement does not hold these yet, so they are left out "
                f"(the rig saved again holds the rest alone): {'; '.join(self.left_out)}."
            )
        return " ".join(parts + self.notes)

    # ------------------------------------------------------------------ a light
    def _light(self, light: Dict[str, Any]) -> Dict[str, Any]:
        """*light* as a version 2 light: its statement, name and transform.

        Raises:
            _LeftOut: The statement does not hold it yet (before anything of
                it is noted).
        """
        name = light.get("name")
        unknown = sorted(set(light) - self._LIGHT_KEYS)
        if unknown:
            raise _LeftOut(
                f"{name}, which carries {', '.join(unknown)}, which version 1 does not "
                "declare: remove them from the saved rig and load it again before it "
                "is saved"
            )
        for key in self._UNSTATED:
            if light.get(key):
                raise _LeftOut(
                    f"{name}, which carries {key}: rebuild the light without it and "
                    "save the rig again"
                )
        host, spec = self.host, self.spec
        label = LightFactors.label(host)
        kind = str(light.get("type"))
        host_type = spec["neutral_types"].get(kind, kind)
        why = self.data()["refused_types"].get(kind) or LightFactors.refusal(host, host_type)
        if why:
            raise _LeftOut(
                f"{name}, {why}: rebuild it as a point, spot, area or directional "
                "light and save the rig again"
            )
        if host_type not in LightFactors.lights(host):
            raise _LeftOut(
                f"{name}, of type {kind!r}, which is no {label} light a rig builds "
                f"({', '.join(LightFactors.lights(host))}): rebuild it as one and "
                "save the rig again"
            )

        attrs = copy.deepcopy(light.get("attrs") or {})
        for key, attr in spec["neutral_settings"].items():
            if key in light:  # the neutral name wins, as version 1 built it
                attrs[attr] = copy.deepcopy(light[key])
        inputs = spec["inputs"]
        # Its shape first: a shape the statement does not hold leaves it out.
        statement_type, sizes = self._shape(name, host_type, attrs, light)
        noted = [k for k in LightRigLight.NOTES if light.get(k) is not None]
        if noted:
            self.notes.append(f"{name}: its {', '.join(noted)} not carried: notes build nothing.")

        def take(key: str) -> Any:
            attr, default = inputs[key]
            return attrs.pop(attr, default)

        # Color temperature: a neutral kelvin builds only where no color is given.
        kelvin_spec = spec["kelvin"]
        enabled = bool(attrs.pop(kelvin_spec["switch"], False))
        temperature = attrs.pop(kelvin_spec["temperature"], None)
        if light.get("kelvin") is not None:
            temperature = light["kelvin"]
            enabled = inputs["color"][0] not in attrs
            if not enabled:
                self.notes.append(
                    f"{name}: its kelvin is not built where a color is given, as "
                    "version 1 built it; it rides as colorTemperature, disabled."
                )
        if enabled and temperature is None:
            temperature = kelvin_spec["default"]

        # Its radius, read without taking it: a factor may hold only at a radius.
        radius = attrs.get(*inputs["radius"]) if "radius" in inputs else None
        try:
            stated = LightFactors.to_statement(
                host,
                host_type,
                float(take("intensity")),
                normalize=bool(take("normalize")),
                kelvin=float(temperature) if enabled else None,
                statement_type=statement_type,
                radius=None if radius is None else float(radius),
            )
        except ValueError as e:
            raise self.refused(
                f"light {name!r}: {e} Rebuild it as a light the table holds and save "
                "the rig again."
            ) from None
        for note in stated.pending:
            self.pending.setdefault(note, []).append(name)

        out: Dict[str, Any] = {
            "name": name,
            "type": stated.type,
            "intensity": stated.intensity,
            "exposure": float(take("exposure")),
            "color": self._color(name, take("color"), enabled, temperature),
            "normalize": stated.normalize,
        }
        if enabled:
            out["enableColorTemperature"] = True
        if temperature is not None:
            out["colorTemperature"] = float(temperature)
        for key in ("diffuse", "specular"):
            value = float(take(key))
            if value != 1.0:
                out[key] = value
        if not take("shadow:enable"):
            out["shadow:enable"] = False
        if stated.type == "SphereLight":
            out["radius"] = float(take("radius")) * _CM
            if out["radius"] == 0.0:
                out["treatAsPoint"] = True
        elif stated.type == "DistantLight":
            out["angle"] = float(take("angle"))
        out.update(sizes)
        host_attrs: Dict[str, Any] = {}
        if host_type in spec["spots"]:
            out["shaping:cone:angle"] = float(take("shaping:cone:angle")) / 2.0
            edge = {a: attrs.pop(a, d) for a, d in spec["edge"].items()}
            soft = {a: v for a, v in edge.items() if v != spec["hard_edge"][a]}
            if soft:  # its soft edge is pending: the host's own values ride
                host_attrs.update(soft)
                self.pending.setdefault("cone edge", []).append(name)
        out.update(self._placement(name, light, statement_type))
        host_attrs.update(attrs)
        host_attrs = self._own(name, host_type, stated.type, host_attrs)
        if host_attrs:
            out["attrs"] = {host: host_attrs}
        if light.get("user_attrs"):
            out["user_attrs"] = copy.deepcopy(light["user_attrs"])
        LightRigStatement.validate(out).raise_if_errors(
            f"Light rig {self.name!r}: light {name!r} upgrades to a statement that "
            "does not fit: "
        )
        return out

    def _own(
        self, name: str, host_type: str, statement_type: str, attrs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """``attrs[host]`` as the host's version 2 read states it: each of its
        own settings off the value the read leaves unsaid, in version 2's
        units, and the node type where the statement builds another. Any other
        attribute is named in the notice and not carried."""
        spec = self.spec
        unsaid = spec["unsaid"].get(host_type, {})
        out: Dict[str, Any] = {}
        dropped = []
        for attr, value in attrs.items():
            if attr not in unsaid:
                dropped.append(attr)
                continue
            if attr in spec.get("radians", ()):
                value = math.radians(float(value))  # version 1 states an angle in degrees
            if not LightRig.same(value, unsaid[attr], 1e-6):
                out[attr] = value
        builds = spec.get("builds", {}).get(statement_type)
        if builds is not None and builds != host_type:
            out[spec["node_type"]] = host_type
        if dropped:
            self.notes.append(
                f"{name}: its {', '.join(sorted(dropped))} not carried: version 2 holds "
                f"no such {LightFactors.label(self.host)} setting."
            )
        return out

    def _shape(
        self, name: str, host_type: str, attrs: Dict[str, Any], light: Dict[str, Any]
    ) -> Tuple[Optional[str], Dict[str, float]]:
        """``(the statement type, its sizes in meters)`` of an area light, its
        shape and size attributes taken from *attrs*; ``(None, {})`` for another.

        Raises:
            _LeftOut: A shape the statement does not hold.
        """
        area = self.spec["areas"].get(host_type)
        if area is None:
            return None, {}
        shape = attrs.pop(area["attr"], area["default"]) if area["attr"] else area["default"]
        if shape not in area["shapes"]:
            why = (area.get("refused") or {}).get(shape, "a shape a version 1 rig does not upgrade")
            raise _LeftOut(
                f"{name}, of the {host_type} shape {shape!r}, {why}: rebuild it as a "
                "rectangle or a disk and save the rig again"
            )
        spec = area["shapes"][shape]
        scale = list(light.get("scale") or (1.0, 1.0, 1.0))
        used = set()
        sizes = {}
        for key, axis in (("width", 0), ("height", 1), ("radius", 0)):
            if key not in spec:
                continue
            factor, attr = spec[key]
            value = 1.0
            if attr:
                value = attrs.get(attr, self.spec["sizes"].get(attr))
                used.add(attr)
            sizes[key] = abs(factor * float(value) * float(scale[axis])) * _CM
        for attr in used:
            attrs.pop(attr, None)
        return spec["type"], sizes

    def _color(
        self, name: str, color: Any, kelvin: bool, temperature: Optional[float] = None
    ) -> List[float]:
        """*color*, read in the host's rendering space, as linear Rec.709.

        Where the renderer replaces the color with its temperature, it writes
        the temperature's Rec.709 blackbody as its rendering space's primaries
        (measured: MtoA in ACEScg): the statement's color is what turns USD's
        blackbody into that, white in a Rec.709 space. A channel the blackbody
        does not carry (blue, at or below about 1500 K) multiplies zero, so it
        is stated as 1.0.
        """
        import numpy as np

        from pythontk.img_utils._img_utils import ImgUtils

        color = [float(c) for c in color]
        white = all(abs(c - 1.0) <= 1e-9 for c in color)
        if kelvin and self.spec["kelvin"]["replaces_color"]:
            if not white:
                self.notes.append(
                    f"{name}: its color is not carried: {LightFactors.label(self.host)}'s "
                    "renderer replaces it with its color temperature."
                )
            blackbody = np.asarray(ImgUtils.blackbody_rgb(float(temperature)), np.float64)
            rendered = ImgUtils.convert_scene_linear(blackbody, self.spec["rendering_space"])
            if rendered is blackbody:  # drawn in the blackbody's own space
                return [1.0, 1.0, 1.0]
            return [float(r) / float(b) if b else 1.0 for r, b in zip(rendered, blackbody)]
        if white:
            return color

        self.colored = True
        out = [float(c) for c in ImgUtils.convert_scene_linear(color, self.spec["rendering_space"])]
        if min(out) < 0.0:
            self.outside.append(name)
        return out

    def _placement(
        self, name: str, light: Dict[str, Any], area: Optional[str]
    ) -> Dict[str, Any]:
        """Its transform in meters, +Y up, as USD's common transform states it."""
        pos = [float(p) for p in light.get("pos") or (0.0, 0.0, 0.0)]
        if light.get("rot") is not None:
            rot = [float(r) for r in light["rot"]]
        elif light.get("aim") is not None:
            rot = LightRig.aim_rotation(pos, light["aim"])
        else:
            rot = [0.0, 0.0, 0.0]
        order = int(light.get("rotate_order") or 0)
        if order:  # version 1 built its rotation, an aim's too, in this order
            matrix = Quaternion.to_matrix(
                Quaternion.from_euler(LightRig.ROTATE_ORDERS[order], rot)
            )
            rot = list(Quaternion.matrix_euler("xyz", matrix))
        scale = light.get("scale")
        if area is None and scale and any(abs(float(s) - 1.0) > 1e-9 for s in scale):
            self.notes.append(
                f"{name}: its scale {list(scale)} is not carried: its size is its radius."
            )
        out: Dict[str, Any] = {"translate": [p * _CM for p in pos], "rotateXYZ": rot}
        if light.get("visible") is False:
            out["visible"] = False
        return out

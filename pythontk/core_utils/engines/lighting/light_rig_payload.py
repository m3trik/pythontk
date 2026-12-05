# !/usr/bin/python
# coding=utf-8
"""The light rig payload a look match writes and a host's rig tool builds, declared once.

**Version 2** (:attr:`LightRigPayload.VERSION`) states each light once, in
UsdLux's terms (:class:`LightRigStatement`: a ``ptk.LightStatement`` with its
name and where it stands, in meters, +Y up, emitting along its local -Z), and
records the host whose read adapter wrote it, that renderer's version and the
light factor table's version (``source.host``, ``source.version``,
``source.table``). What only a host states rides in a light's ``attrs`` under
the host's name. Each host's ``LightRig`` (a binding of ``ptk.LightRig``)
builds it through its light statement adapter, so a rig saved in one host is
the same light in another.

The overrides (``existing``, ``materials``) keep version 1's terms: a host's
attribute by its name, or a version 1 setting's (:attr:`LightRigLight.SETTINGS`),
a length in centimeters and an angle in degrees.

**Version 1** (:class:`LightRigLight`: a light's type and its common settings
by host-neutral name, lengths in centimeters, angles in degrees, Y-up) is read
as version 2 by one pure function at the library's door,
:meth:`LightRigPayload.upgrade`; a rig becomes version 2 when it is saved.

Typed :class:`~pythontk.SchemaSpec` declarations: ``LightRigPayload.validate(rig)``
reports what does not fit. The library rigs are saved in is declared here too
(:meth:`LightRigPayload.library`): one per user, every host and tool's.
"""

import copy
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

from pythontk.core_utils.engines.lighting.light_statement import LightStatement
from pythontk.core_utils.schema_spec import SchemaSpec

if TYPE_CHECKING:
    from pythontk.core_utils.presets.store import PresetStore

_field = SchemaSpec.spec_field
_Vec = Optional[List[float]]


@dataclass
class LightRigLight(SchemaSpec):
    """One light of a version 1 rig, in the host-neutral spelling: lengths in
    centimeters, angles in degrees. What :meth:`LightRigPayload.upgrade` reads,
    and the names a version 2 rig's overrides may use (:attr:`SETTINGS`)."""

    TYPED = True
    #: The light types a host builds.
    TYPES = ("spot", "point", "area", "aiArea", "directional", "photometric")
    #: The settings a host maps onto its own attributes, by neutral name.
    SETTINGS = (
        "intensity",
        "exposure",
        "cone",
        "penumbra",
        "dropoff",
        "radius",
        "spread",
        "normalize",
        "samples",
        "decay",
        "specular",
        "diffuse",
        "volume",
        "roundness",
        "camera",
        "color",
    )
    #: Keys a light may carry that build nothing (a look match's notes).
    NOTES = ("kelvin_note", "up", "note", "notes")

    name: str = _field(help="The light's name in the rig's group.", required=True)
    type: str = _field(help="What kind of light.", required=True, choices=TYPES)
    pos: _Vec = _field(help="World position, centimeters.")
    rot: _Vec = _field(help="World rotation, degrees (xyz).")
    aim: _Vec = _field(
        help="A world point the light faces (instead of rot), centimeters."
    )
    scale: _Vec = _field(
        help="Scale; an area light's scales its plate, 2 centimeters square."
    )
    rotate_order: Optional[int] = _field(help="The host's rotate order index.")
    visible: Optional[bool] = _field(help="False: built hidden.")
    kelvin: Optional[float] = _field(help="Color temperature (instead of a color).")
    gobo: Optional[str] = _field(help="A gobo (slide) image's path.")
    gobo_rotate: Optional[float] = _field(help="The gobo's rotation, degrees.")
    intensity: Optional[float] = _field(help="Light intensity.")
    exposure: Optional[float] = _field(help="Exposure, stops.")
    cone: Optional[float] = _field(help="A spot's cone angle, degrees.")
    penumbra: Optional[float] = _field(help="A spot's penumbra, degrees.")
    dropoff: Optional[float] = _field(help="A spot's dropoff.")
    radius: Optional[float] = _field(help="A soft light's radius, centimeters.")
    spread: Optional[float] = _field(help="An area light's spread, 0..1.")
    normalize: Optional[Union[bool, int]] = _field(help="Intensity per unit area.")
    samples: Optional[int] = _field(help="Light samples.")
    decay: Optional[int] = _field(help="Decay rate (0 none, 2 quadratic).")
    specular: Optional[float] = _field(help="Specular contribution scale.")
    diffuse: Optional[float] = _field(help="Diffuse contribution scale.")
    volume: Optional[float] = _field(help="Volume contribution scale.")
    roundness: Optional[float] = _field(help="An area light's roundness.")
    camera: Optional[float] = _field(help="Visibility to camera rays.")
    color: _Vec = _field(help="Linear RGB color (in the scene's rendering space).")
    attrs: Optional[Dict[str, Any]] = _field(
        help="The host's own attributes, by its names."
    )
    textures: Optional[Dict[str, Any]] = _field(help="Attributes fed from image files.")
    user_attrs: Optional[Dict[str, Any]] = _field(
        help="Extra attributes the light carries."
    )
    filters: Optional[List[Dict[str, Any]]] = _field(
        help="Light filters (gobo, decay...)."
    )
    # Notes: free-form, they build nothing.
    kelvin_note: Any = _field(help="A note (builds nothing).")
    up: Any = _field(help="A note (builds nothing).")
    note: Any = _field(help="A note (builds nothing).")
    notes: Any = _field(help="A note (builds nothing).")


@dataclass
class LightRigStatement(LightStatement):
    """One light of a version 2 rig: its statement (``ptk.LightStatement``),
    its name, and where it stands -- meters, +Y up, emitting along its local -Z,
    in USD's common transform terms."""

    TYPED = True

    name: str = _field(help="The light's name in the rig's group.", required=True)
    translate: Tuple[float, float, float] = _field(
        help="World position, meters, +Y up (USD's xformOp:translate)."
    )
    rotate_xyz: Tuple[float, float, float] = _field(
        help="World rotation, degrees, X then Y then Z (USD's xformOp:rotateXYZ).",
        key="rotateXYZ",
    )
    visible: bool = _field(help="False: built hidden.")
    user_attrs: Dict[str, Any] = _field(
        help="Extra attributes the light carries: {attribute: {type, value}}."
    )

    #: A Z-up world's axes in a +Y-up one: ``(x, y, z) -> (x, z, -y)``.
    _Z_TO_Y = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))

    @classmethod
    def _basis(cls, up: str, inverse: bool = False) -> List[List[float]]:
        """The change of basis from a world whose up axis is *up* to +Y up (or back)."""
        if up.lower() == "y":
            return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        if up.lower() != "z":
            raise ValueError(f"An up axis is 'y' or 'z', not {up!r}.")
        c = cls._Z_TO_Y
        return [[c[j][i] for j in range(3)] for i in range(3)] if inverse else [list(r) for r in c]

    @staticmethod
    def _times(a, b) -> List[List[float]]:
        return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]

    @classmethod
    def from_world(
        cls, translate, rotation, up: str = "y"
    ) -> Dict[str, List[float]]:
        """``{"translate", "rotateXYZ"}``: a light's transform in the
        statement's terms, from where it stands in a host's world.

        Parameters:
            translate: Its world position, in meters.
            rotation: Its world orientation, a 3x3 matrix (rows; its columns
                are the light's local X, Y and Z axes, of any length: a scale
                is not a turn).
            up: The host world's up axis, ``"y"`` or ``"z"``.
        """
        from pythontk.math_utils.quaternion import Quaternion

        cols = [[rotation[r][c] for r in range(3)] for c in range(3)]
        units = []
        for col in cols:
            n = math.sqrt(sum(v * v for v in col)) or 1.0
            units.append([v / n for v in col])
        basis = cls._basis(up)
        m = cls._times(basis, [[units[c][r] for c in range(3)] for r in range(3)])
        t = [sum(basis[i][k] * float(translate[k]) for k in range(3)) for i in range(3)]
        return {
            "translate": [v + 0.0 for v in t],
            "rotateXYZ": [v + 0.0 for v in Quaternion.matrix_euler("xyz", m)],
        }

    @classmethod
    def to_world(
        cls, light: Dict[str, Any], up: str = "y"
    ) -> Tuple[List[float], List[List[float]]]:
        """``(translate, rotation)``: where *light* stands in a host's world
        whose up axis is *up* -- its position in meters and its orientation, a
        3x3 matrix (rows; its columns are the light's local axes). What
        :meth:`from_world` reads back."""
        from pythontk.math_utils.quaternion import Quaternion

        m = Quaternion.to_matrix(
            Quaternion.from_euler("xyz", light.get("rotateXYZ") or (0.0, 0.0, 0.0))
        )
        back = cls._basis(up, inverse=True)
        t = light.get("translate") or (0.0, 0.0, 0.0)
        return (
            [sum(back[i][k] * float(t[k]) for k in range(3)) for i in range(3)],
            cls._times(back, m),
        )

    @staticmethod
    def whitened(light: Dict[str, Any], gain: float = 1.0) -> Dict[str, Any]:
        """*light* white, *gain* times as strong: a light layer's light, which a
        mix tints afterwards (``LookMatch``). Its color and color temperature
        go (USD's blackbody is at the luminance of white, so its luminance
        stays); its intensity is multiplied by *gain*. *light* is not changed."""
        out = {
            k: copy.deepcopy(v)
            for k, v in light.items()
            if k not in ("color", "enableColorTemperature", "colorTemperature")
        }
        out["intensity"] = float(
            light.get("intensity", LightStatement.fallback(light["type"], "intensity"))
        ) * float(gain)
        return out


@dataclass
class LightRigFixture(SchemaSpec):
    """A light fixture in the scene, and which of three ways lights the room from it.

    One physical fixture casts one light, which a renderer can carry three ways
    -- exactly one at a time, since two would light the room twice:

    * ``glow``: the camera sees its emission and it lights nothing (its meshes
      unseen by diffuse rays, its lamps off).
    * ``emissive``: its emission lights the room too (its meshes seen by
      diffuse rays); its lamps off.
    * ``lamp``: its lamps light the room, each at its ``lamps`` intensity; its
      emission glows and lights nothing.

    A variant made in a mode other than glow says which (``MOODY_LAMP``,
    ``MOODY_EMISSIVE``): "lit" said neither. A host maps the modes onto its own
    attributes (mayatk's ``LightRig``); the emission's level is a ``materials``
    override like any other.
    """

    TYPED = True
    #: How a fixture lights the room (see the class docstring).
    MODES = ("glow", "emissive", "lamp")

    name: str = _field(help="The fixture (what a report and a variant call it).", required=True)
    mode: str = _field(help="How it lights the room.", required=True, choices=MODES)
    meshes: List[str] = _field(
        help="Its emissive meshes (a transform or its shape).",
        required=True,
        default_factory=list,
    )
    lamps: Optional[Dict[str, float]] = _field(
        help="Its lights, by name: the intensity each lights the room at in lamp mode (off in the others)."
    )


@dataclass
class LightRigPayload(SchemaSpec):
    """A light rig, version 2: its lights (:class:`LightRigStatement`), and the
    plugs it overrides on nodes it does not own (a length in centimeters and an
    angle in degrees, whatever units the scene works in)."""

    TYPED = True
    VERSION = 2
    #: The rig library's preset collection (:meth:`library`).
    LIBRARY = "light_rigs"
    #: The folder under the user-config root the library lived in before it was
    #: shared (mayatk's own, until 2026-10): a saved location, spelled as it was.
    _LEGACY_FOLDERS = ("mayatk",)

    version: int = _field(
        help="The payload's version (LightRigPayload.VERSION).", required=True
    )
    group: Optional[str] = _field(help="The scene group its lights live under.")
    lights: List[LightRigStatement] = _field(
        help="Its lights.",
        required=True,
        nested=[LightRigStatement],
        default_factory=list,
    )
    existing: Optional[Dict[str, Dict[str, Any]]] = _field(
        help="{node: {setting or attribute: value}} on scene lights it does not own "
        "(a length in centimeters, an angle in degrees)."
    )
    materials: Optional[Dict[str, Dict[str, Any]]] = _field(
        help="{node: {attribute: value}} on materials (an emission level)."
    )
    fixtures: Optional[List[LightRigFixture]] = _field(
        help="The scene's light fixtures and how each lights the room (LightRigFixture)."
    )
    bake_gain: Optional[float] = _field(
        help="Light units per layer unit a bake multiplied its lights by."
    )
    source: Optional[Dict[str, Any]] = _field(
        help="Who made it: the host whose read wrote its lights (host), that "
        "renderer's version (version), the light factor table's (table); a "
        "tool's own keys are carried."
    )
    viewer: Optional[Dict[str, Any]] = _field(help="Viewer settings (carried).")

    @classmethod
    def library(cls) -> "PresetStore":
        """The rig library: ``user_config_root()/light_rigs``, unnamespaced -- a
        rig one host or tool saves is one any other applies (a look match's,
        mayatk's ``LightRig``). Built fresh per call, as
        ``WorkspaceTemplates.store`` is (a cached store would freeze its folder
        against a sandboxed root); the older per-package folder is copied in on
        first use."""
        from pythontk.core_utils.presets.store import PresetStore

        store = PresetStore(cls.LIBRARY)
        store.adopt(
            *(store.user_dir.parent / p / cls.LIBRARY for p in cls._LEGACY_FOLDERS)
        )
        return store

    @classmethod
    def upgrade(
        cls, payload: Dict[str, Any], name: Optional[str] = None
    ) -> Tuple[Dict[str, Any], str]:
        """A version 1 rig read as version 2: ``(payload, notice)``.

        Each light becomes a :class:`LightRigStatement`: its intensity through
        the light factor table (``ptk.LightFactors``) as the host that saved it
        renders it, its color from that host's rendering space to linear
        Rec.709, its lengths in meters and a spot's cone as its half angle; what
        the statement does not hold rides in its ``attrs`` under the host's
        name. A light the statement does not hold yet (a gobo, textures or
        filters, a photometric light, a shape UsdLux has none for, a type or a
        key version 1 does not declare) is left out, the rest upgrading. The
        rig's other keys are carried, and ``source`` records the host and the
        table's version. Pure: *payload* is not changed.

        Parameters:
            payload: A version 1 rig.
            name: What the notice and a refusal call it (its library name);
                default its group.

        Returns:
            The version 2 payload, and the notice: one paragraph saying what the
            upgrade assumed, which lights went through a pending entry, and
            each light it left out, with why and the cure.

        Raises:
            ValueError: The rig cannot be read as version 2, in one sentence
                naming it and the cure (a ``"host"`` to add, a light through a
                factor still pending to rebuild).
        """
        from pythontk.core_utils.engines.lighting._light_rig_upgrade import (
            _LightRigUpgrade,
        )

        return _LightRigUpgrade(payload, name).run()

# !/usr/bin/python
# coding=utf-8
"""The light rig engine every host shares: save, manage, swap and restore named rigs.

A *rig* is the lights under one scene group, plus the plugs it overrides on
nodes it does not own (the office lights turned off, a material's emission),
and how each light fixture of the scene lights the room (``fixtures``,
:class:`~pythontk.LightRigFixture`). Rigs are plain JSON payloads
(:class:`~pythontk.LightRigPayload`) in the rig library every host and tool
shares, so a rig saved in one scene lights another, in any host.

Everything the hosts do alike is written once on :class:`LightRig`: the door
every payload comes in by (:meth:`LightRig.normalize`, :meth:`LightRig.load`),
the comparison (:meth:`LightRig.diff`, :meth:`LightRig.compare`), the
fingerprint "edited" reads, the scene record (``ptk.SceneRecords.LIGHT_RIGS``),
the swap and its snapshot, and the library verbs. Every place that reaches into
a scene is a call on :attr:`LightRig.HOST` (a :class:`LightRigHost`). A host
library binds its adapter and its tables on a class of its own, keeping this
one's name (configuration), and overrides nothing.

Canonical form, version 2::

    {"version": 2,
     "group": "MOODY_LIGHTS",                    # the scene group its lights live under
     "lights": [{"name": ..., "type": "SphereLight",   # a ptk.LightRigStatement: the light
                 "intensity": ..., "color": [...], ...,  # stated in UsdLux's terms,
                 "translate": [x, y, z],          # where it stands: meters, +Y up,
                 "rotateXYZ": [x, y, z],          # degrees; it emits along its local -Z
                 "visible": False,                # when hidden
                 "attrs": {host: {attr: value}},  # what only a host states
                 "user_attrs": {attr: {"type": ..., "value": ...}}}],
     "existing": {node: {attr: value}},          # overrides on scene nodes it does not own
     "materials": {node: {attr: value}},         # overrides on materials
     "source": {"host": ..., "version": ..., "table": ...},   # whose read wrote its lights
     ...}                                        # anything else (viewer, a look match's) is carried

A light is the host's read adapter's statement (``LightStatements.read`` in
each host library) and its transform; a build places the node and hands it to
the build adapter, so a rig saved in one host is the same light in another.
The overrides keep version 1's terms: a host's attribute by its name, or a
version 1 setting's (``ptk.LightRigLight.SETTINGS``, through the binding's
:attr:`LightRig.HOST_SETTINGS`), a length in centimeters and an angle in
degrees.

A version 1 rig (and a payload naming no version, as version 1's writers left
it) is read as version 2 at the door by ``ptk.LightRigPayload.upgrade``, its
notice said once; it becomes version 2 when it is saved.

Applying a rig never deletes a light it does not own. Its overrides win where
the host can hand them back (:meth:`LightRigHost.set_overrides`): swap back and
undo restore what they replaced.
"""

import contextlib
import copy
import hashlib
import json
import math
import os
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    ContextManager,
    Dict,
    List,
    Optional,
    Protocol,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.core_utils.engines.lighting.light_rig_payload import (
    LightRigFixture,
    LightRigLight,
    LightRigPayload,
    LightRigStatement,
)
from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.core_utils.engines.lighting.light_statement import LightStatement
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

if TYPE_CHECKING:
    from pythontk.core_utils.presets.store import PresetStore


# --------------------------------------------------------------------------- the host adapter
@runtime_checkable
class LightRigHost(Protocol):
    """What the light rig engine asks of the host it runs in.

    A light crosses this seam as a ``ptk.LightRigStatement``: its statement in
    UsdLux's terms, and its transform in meters, +Y up, emitting along its
    local -Z; the host converts on its side, through its light statement
    adapter. An override crosses in version 1's terms (centimeters, degrees,
    under :meth:`payload_units`). A node is named as the host names it; a
    *plug* is ``"<node>.<attr>"``.
    """

    #: The host library, for the messages that tell a user to update it.
    package: str

    def payload_units(self) -> ContextManager:
        """A block whose override reads and writes are in the overrides' units
        (centimeters, degrees)."""

    def scene_units(self) -> Any:
        """The scene's own units, read now; handed back to :meth:`set_overrides`."""

    def undo_step(self, name: str) -> ContextManager:
        """A block that is ONE step of the host's undo, named *name*."""

    def record_store(self) -> Any:
        """The scene store ``SceneRecords.LIGHT_RIGS`` reads and writes."""

    def exists(self, node: str) -> bool:
        """Whether the scene holds *node*."""

    def source(self) -> Dict[str, Any]:
        """Who reads this host's lights: ``{"host": its name in the light
        factor table, "version": its renderer's version}`` (``{}`` for none)."""

    def prepare(self, kinds: Set[str], group: str) -> None:
        """Ready the scene for building statement types *kinds* into *group*
        (outside the undo step)."""

    def capture_lights(self, group: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        """``(lights, notices)``: each light under *group* a
        ``ptk.LightRigStatement``, and a notice naming each light not stated
        whole (one the statement cannot hold is left out)."""

    def remove_group(self, group: str) -> List[str]:
        """Delete *group*, its lights and what only they used; returns what went."""

    def group_parent(self, group: str) -> Optional[str]:
        """The group *group* sits under, or ``None`` at the scene's root."""

    def group_lights(
        self, made: List[str], group: str, parent: Optional[str]
    ) -> Tuple[str, List[str]]:
        """Put the lights *made* under a new group *group* (under *parent*):
        ``(the group as built, its lights' names)``."""

    def build_light(self, light: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
        """Build ``ptk.LightRigStatement`` *light* where it stands: ``(the
        light, or None when the host cannot build it, what the build said)``."""

    def plug(self, node: str, attr: str) -> Optional[Tuple[str, str]]:
        """``(named, landed)`` for an override of ``node.attr``: the plug it
        names and the one it lands on (they differ where one plug follows
        another); ``None`` when there is no such attribute."""

    def plug_key(self, plug: str) -> str:
        """*plug* spelled one way, so two spellings of one plug compare equal."""

    def set_overrides(
        self, node: str, attrs: Dict[str, Any], scene_units: Any = None
    ) -> Tuple[List[str], List[str]]:
        """Set *attrs* on *node*: ``(left alone, taken over)``, one line each."""

    def current_values(
        self, section: Optional[Dict[str, Dict[str, Any]]]
    ) -> Dict[str, Dict[str, Any]]:
        """The scene's current values of the plugs *section* names (missing ones dropped)."""


class _MemoryStore(object):
    """A scene store in memory (``read`` / ``write`` by scope and key)."""

    def __init__(self):
        self.data: Dict[Tuple[Any, str], str] = {}

    def read(self, scope, key: str) -> Optional[str]:
        return self.data.get((scope, key))

    def write(self, scope, key: str, text: Optional[str]) -> Optional[str]:
        if text is None:
            return None if self.data.pop((scope, key), None) is None else key
        self.data[(scope, key)] = text
        return key


class PureLightRigHost(object):
    """The :class:`LightRigHost` with no host behind it: a scene in memory.

    Groups hold version 2 lights as they are given, other nodes hold plain
    attribute values (``nodes``), and the record rides a store in memory. What
    a rig runs on in plain Python, and the base a fake host overrides a part of.
    """

    package = "pythontk"

    def __init__(self):
        #: ``{group: {light name: version 2 light}}``.
        self.groups: Dict[str, Dict[str, Dict[str, Any]]] = {}
        #: ``{node: {attr: value}}``: what overrides land on.
        self.nodes: Dict[str, Dict[str, Any]] = {}
        #: ``{group: its parent group}``.
        self.parents: Dict[str, str] = {}
        self.store = _MemoryStore()

    def payload_units(self) -> ContextManager:
        return contextlib.nullcontext()

    def scene_units(self) -> Any:
        return None

    def undo_step(self, name: str) -> ContextManager:
        return contextlib.nullcontext()

    def record_store(self) -> Any:
        return self.store

    def exists(self, node: str) -> bool:
        return node in self.groups or node in self.nodes or any(
            node in lights for lights in self.groups.values()
        )

    def source(self) -> Dict[str, Any]:
        return {}

    def prepare(self, kinds: Set[str], group: str) -> None:
        pass

    def capture_lights(self, group: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        return [copy.deepcopy(light) for light in self.groups.get(group, {}).values()], []

    def remove_group(self, group: str) -> List[str]:
        if self.groups.pop(group, None) is None:
            return []
        self.parents.pop(group, None)
        return [group]

    def group_parent(self, group: str) -> Optional[str]:
        return self.parents.get(group)

    def group_lights(
        self, made: List[str], group: str, parent: Optional[str]
    ) -> Tuple[str, List[str]]:
        staged = self.groups.pop(None, {})
        self.groups[group] = {name: staged[name] for name in made}
        if parent:
            self.parents[group] = parent
        return group, list(made)

    def build_light(self, light: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
        self.groups.setdefault(None, {})[light["name"]] = copy.deepcopy(light)
        return light["name"], []

    def plug(self, node: str, attr: str) -> Optional[Tuple[str, str]]:
        plug = f"{node}.{attr}"
        return plug, plug

    def plug_key(self, plug: str) -> str:
        return plug

    def set_overrides(
        self, node: str, attrs: Dict[str, Any], scene_units: Any = None
    ) -> Tuple[List[str], List[str]]:
        if node not in self.nodes:
            return [f"{node}: not in the scene"], []
        self.nodes[node].update(copy.deepcopy(attrs))
        return [], []

    def current_values(
        self, section: Optional[Dict[str, Dict[str, Any]]]
    ) -> Dict[str, Dict[str, Any]]:
        out: Dict[str, Dict[str, Any]] = {}
        for node, attrs in (section or {}).items():
            for attr in attrs:
                if attr in self.nodes.get(node, {}):
                    out.setdefault(node, {})[attr] = copy.deepcopy(
                        self.nodes[node][attr]
                    )
        return out


# --------------------------------------------------------------------------- the engine
class _LightRigInternal(object):
    """The host-free values behind :class:`LightRig`."""

    #: Rotate orders by index (version 1's numbering): the axes in the order
    #: they apply. A version 2 light's rotation is ``rotateXYZ`` (index 0).
    ROTATE_ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")
    #: A version 2 light's keys that are not its statement's: its name and
    #: where it stands, compared on their own.
    _PLACEMENT = ("name", "translate", "rotateXYZ", "visible", "attrs", "user_attrs")
    #: Upgrade notices said this session: each is said once.
    _said: ClassVar[Set[str]] = set()

    @classmethod
    def _rotation_matrix(cls, rot, order: int = 0) -> List[List[float]]:
        """The 3x3 rotation of Euler *rot* (degrees) in rotate order *order*."""
        out = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        for axis in cls.ROTATE_ORDERS[order or 0]:
            a = math.radians(rot["xyz".index(axis)])
            c, s = math.cos(a), math.sin(a)
            m = {
                "x": [[1, 0, 0], [0, c, -s], [0, s, c]],
                "y": [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                "z": [[c, -s, 0], [s, c, 0], [0, 0, 1]],
            }[axis]
            out = [
                [sum(m[i][k] * out[k][j] for k in range(3)) for j in range(3)]
                for i in range(3)
            ]
        return out

    @classmethod
    def _same_rotation(cls, a, order_a: int, b, order_b: int, tolerance: float) -> bool:
        """Whether two Eulers (each in its own rotate order) are one orientation."""
        ma, mb = cls._rotation_matrix(a, order_a), cls._rotation_matrix(b, order_b)
        return all(
            abs(ma[i][j] - mb[i][j]) <= tolerance for i in range(3) for j in range(3)
        )

    @staticmethod
    def same(a: Any, b: Any, tolerance: float) -> bool:
        """Whether *a* and *b* are one value: floats within *tolerance* (relative
        above 1), lists and dicts item by item, paths by their normal form."""
        if isinstance(a, bool) or isinstance(b, bool):
            return bool(a) == bool(b)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(a - b) <= tolerance * max(1.0, abs(a), abs(b))
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(
                _LightRigInternal.same(x, y, tolerance) for x, y in zip(a, b)
            )
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(
                _LightRigInternal.same(a[k], b[k], tolerance) for k in a
            )
        if isinstance(a, str) and isinstance(b, str):
            return a == b or os.path.normcase(os.path.normpath(a)) == os.path.normcase(
                os.path.normpath(b)
            )
        return a == b

    @staticmethod
    def _same_relative(a: Any, b: Any, tolerance: float) -> bool:
        """:meth:`same`, a float relative at every size: a statement's
        intensity is nits, where the first host's point light of intensity 1
        is 4e-4 (the factor table)."""
        if isinstance(a, bool) or isinstance(b, bool):
            return bool(a) == bool(b)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            return abs(a - b) <= tolerance * max(abs(a), abs(b)) + 1e-12
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(
                _LightRigInternal._same_relative(x, y, tolerance) for x, y in zip(a, b)
            )
        return _LightRigInternal.same(a, b, tolerance)

    @staticmethod
    def _fmt(value: Any) -> str:
        if isinstance(value, float):
            return f"{value:.4g}"
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(_LightRigInternal._fmt(v) for v in value) + "]"
        return json.dumps(value) if isinstance(value, (dict, str)) else str(value)

    @classmethod
    def _diff_dict(
        cls,
        prefix: str,
        a: Dict[str, Any],
        b: Dict[str, Any],
        tolerance: float,
        same=None,
    ) -> List[str]:
        same = same or cls.same
        out = []
        for key in sorted(set(a) | set(b)):
            if key not in b:
                out.append(f"{prefix}{key} {cls._fmt(a[key])} -> (unset)")
            elif key not in a:
                out.append(f"{prefix}{key} (unset) -> {cls._fmt(b[key])}")
            elif not same(a[key], b[key], tolerance):
                out.append(f"{prefix}{key} {cls._fmt(a[key])} -> {cls._fmt(b[key])}")
        return out

    @staticmethod
    def _plugs(section: Optional[Dict[str, Dict[str, Any]]]) -> Dict[str, Any]:
        return {
            f"{node}.{attr}": v
            for node, attrs in (section or {}).items()
            for attr, v in attrs.items()
        }

    @staticmethod
    def _rounded(value: Any) -> Any:
        if isinstance(value, float):
            return float(f"{value:.5g}") + 0.0  # + 0.0: -0.0 and 0.0 print alike
        if isinstance(value, (list, tuple)):
            return [_LightRigInternal._rounded(v) for v in value]
        if isinstance(value, dict):
            return {k: _LightRigInternal._rounded(v) for k, v in value.items()}
        return value

    @staticmethod
    def _mapped(table: Dict[str, Any], names: Tuple[str, ...]) -> Dict[str, Any]:
        """*names* mapped through a binding's *table*: a KeyError on a name the
        contract gained that the binding does not map yet."""
        return dict(zip(names, map(table.__getitem__, names)))

    @classmethod
    def _statement(cls, light: Dict[str, Any]) -> Dict[str, Any]:
        """*light*'s statement with every key its type reads (UsdLux's fallback
        for one it leaves out): what two lights compare and hash by."""
        return LightStatement.resolved(
            {k: v for k, v in light.items() if k not in cls._PLACEMENT}
        )

    @staticmethod
    def _light(light: Dict[str, Any]) -> Dict[str, Any]:
        """A version 2 light, checked, with its transform filled in.

        Raises:
            ValueError: It is not a ``ptk.LightRigStatement`` (a key it does not
                declare, or a type's key on another type), naming the light.
        """
        name = light.get("name") if isinstance(light, dict) else None
        checked = LightRigStatement.validate(light)
        unknown = [w for w in checked.warnings if w.startswith("unknown key")]
        if checked.errors or unknown:
            raise ValueError(
                f"Light {name!r} is no version 2 light: "
                + "; ".join(checked.errors + unknown)
            )
        out = copy.deepcopy(light)
        for key in ("translate", "rotateXYZ"):
            out[key] = [float(v) for v in light.get(key) or (0.0, 0.0, 0.0)]
        return out


class LightRig(_LightRigInternal, LoggingMixin):
    """Save, manage, swap and restore named light rigs (see the module docstring).

    A host library binds it on a class of its own: :attr:`HOST` (its
    :class:`LightRigHost`) and its tables -- :attr:`HOST_SETTINGS` (the
    version 1 settings an override may name, ``ptk.LightRigLight.SETTINGS``,
    onto its own attributes), :attr:`HOST_FIXTURE_MODES` and
    :attr:`DIFFUSE_VISIBILITY` (``ptk.LightRigFixture`` onto its
    attributes). The neutral tables (:attr:`FRIENDLY`, :attr:`FIXTURE_MODES`)
    are built from them when the binding is defined, and a name the contract
    declares that a table does not map fails it.

    Parameters:
        group: The scene group a rig's lights live under when neither the call
            nor the payload names one.
        store: The rig library; default ``ptk.LightRigPayload.library()``,
            shared with every scene, host and tool.

    Example:
        >>> rig = LightRig(group="MOODY_LIGHTS")
        >>> rig.save("moody_v1", description="first pass")
        >>> rig.apply("moody_v2")   # the scene's rig swapped; the outgoing one kept
        >>> rig.swap_back()         # and back again
    """

    PAYLOAD_VERSION = LightRigPayload.VERSION
    DEFAULT_GROUP = "LIGHT_RIG"

    #: The host adapter every scene call goes through; a host library's
    #: binding sets its own.
    HOST: ClassVar[LightRigHost] = PureLightRigHost()
    #: Version 1 setting -> the host's attribute (every ``LightRigLight.SETTINGS``):
    #: the names an override may use.
    HOST_SETTINGS: ClassVar[Dict[str, str]] = {s: s for s in LightRigLight.SETTINGS}
    #: Fixture mode -> ``(its meshes seen by diffuse rays, its lamps on)``.
    HOST_FIXTURE_MODES: ClassVar[Dict[str, Tuple[bool, bool]]] = {
        "glow": (False, False),
        "emissive": (True, False),
        "lamp": (False, True),
    }
    #: What lets a mesh's emission light the room: its visibility to diffuse rays.
    DIFFUSE_VISIBILITY: ClassVar[Tuple[str, ...]] = ("diffuse_visibility",)

    #: Version 1 settings -> the host's attributes (built from :attr:`HOST_SETTINGS`).
    FRIENDLY: ClassVar[Dict[str, str]] = {}
    #: Fixture modes -> ``(meshes seen by diffuse rays, lamps on)``.
    FIXTURE_MODES: ClassVar[Dict[str, Tuple[bool, bool]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._bind_tables()

    @classmethod
    def _bind_tables(cls) -> None:
        """The neutral tables, from the binding's own (a KeyError names a gap)."""
        cls.FRIENDLY = cls._mapped(cls.HOST_SETTINGS, LightRigLight.SETTINGS)
        cls.FIXTURE_MODES = cls._mapped(cls.HOST_FIXTURE_MODES, LightRigFixture.MODES)

    def __init__(
        self,
        group: str = DEFAULT_GROUP,
        store: Optional["PresetStore"] = None,
        log_level: str = "WARNING",
    ):
        super().__init__()
        self.logger.setLevel(log_level)
        self.group = group
        self._store = store

    @property
    def store(self) -> "PresetStore":
        """The rig library."""
        if self._store is None:
            self._store = LightRigPayload.library()
        return self._store

    # ------------------------------------------------------------- payloads
    @staticmethod
    def aim_rotation(pos, aim) -> List[float]:
        """World rotation (xyz, degrees) pointing a light's -Z from *pos* at *aim*."""
        d = [a - p for a, p in zip(aim, pos)]
        n = math.sqrt(sum(c * c for c in d)) or 1.0
        dx, dy, dz = (c / n for c in d)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, dy))))
        yaw = math.degrees(math.atan2(-dx, -dz))
        return [pitch, yaw, 0.0]

    @classmethod
    def _say(cls, notice: Optional[str]) -> None:
        """Say an upgrade's *notice*, once a session."""
        if notice and notice not in _LightRigInternal._said:
            _LightRigInternal._said.add(notice)
            cls.logger.warning(notice)

    @classmethod
    def _upgraded(
        cls, payload: Dict[str, Any], name: Optional[str] = None
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """The library's door: ``(payload as version 2, the upgrade's notice or None)``.

        A version 1 payload, or one naming no version (version 2 always writes
        its own), is upgraded by ``LightRigPayload.upgrade``; each light is
        checked (:meth:`_light`). The overrides are left as written.

        Raises:
            ValueError: The payload's version is no version (text, a fraction,
                below 1) or newer than this version reads, it cannot be
                upgraded (each naming the rig and the cure), or a light is no
                version 2 light.
        """
        version = payload.get("version", 1)
        if isinstance(version, float) and version.is_integer():
            version = int(version)  # a whole number, as JSON Schema reads it
        if type(version) is not int or version < 1:
            label = name or payload.get("group") or "(unnamed)"
            raise ValueError(
                f'Light rig {label!r}: its "version" is {version!r}, which is no '
                f"version: make it the number of the version it was saved as "
                f"(1 to {cls.PAYLOAD_VERSION}) and load it again."
            )
        if version > cls.PAYLOAD_VERSION:
            raise ValueError(
                f"Light rig payload version {version} is newer than this "
                f"{cls.HOST.package} reads ({cls.PAYLOAD_VERSION}); update "
                f"{cls.HOST.package}."
            )
        notice = None
        if version < cls.PAYLOAD_VERSION:
            payload, notice = LightRigPayload.upgrade(dict(payload, version=version), name)
        out = copy.deepcopy(payload)
        out["version"] = cls.PAYLOAD_VERSION
        out["lights"] = [cls._light(light) for light in payload.get("lights") or []]
        return out, notice

    @classmethod
    def _canonical(
        cls, payload: Dict[str, Any], name: Optional[str] = None
    ) -> Tuple[Dict[str, Any], Optional[str]]:
        """``(payload in the canonical form, the upgrade's notice or None)``:
        :meth:`_upgraded`, its overrides spelled the host's way and its
        fixtures' modes set as overrides."""
        out, notice = cls._upgraded(payload, name)
        existing = cls.fixture_overrides(out.get("fixtures"))
        for node, attrs in (out.get("existing") or {}).items():  # named outright: wins
            existing.setdefault(node, {}).update(
                {cls.FRIENDLY.get(k, k): v for k, v in attrs.items()}
            )
        out["existing"] = existing
        out["materials"] = copy.deepcopy(out.get("materials") or {})
        return out, notice

    @classmethod
    def normalize(
        cls, payload: Dict[str, Any], name: Optional[str] = None
    ) -> Dict[str, Any]:
        """*payload* in the canonical form (module docstring), version 2: a
        version 1 rig upgraded at the door, its notice said once.

        Parameters:
            payload: A rig payload, of any version this reads.
            name: What an upgrade's notice or refusal calls it (its library
                name); default its group.

        Raises:
            ValueError: the payload is newer than this version reads, a version
                1 rig cannot be read (naming its cure), or a light is no
                version 2 light.
        """
        out, notice = cls._canonical(payload, name)
        cls._say(notice)
        return out

    @classmethod
    def fixture_overrides(
        cls, fixtures: Optional[List[Dict[str, Any]]]
    ) -> Dict[str, Dict[str, Any]]:
        """The overrides that put each fixture in its mode (``ptk.LightRigFixture``):
        ``{node: {attr: value}}`` on its meshes (seen by diffuse rays or not)
        and its lamps (on at their intensity, or off). :meth:`normalize` sets
        them as ``existing`` overrides, under what the rig names outright, so
        apply, compare, swap back and undo treat them like any other.

        Raises:
            ValueError: a fixture outside the contract (an unknown mode, no meshes).
        """
        out: Dict[str, Dict[str, Any]] = {}
        intensity = cls.FRIENDLY["intensity"]
        for fixture in fixtures or []:
            checked = LightRigFixture.validate(fixture)
            if checked.errors:
                raise ValueError(
                    f"Fixture {fixture.get('name')!r}: " + "; ".join(checked.errors)
                )
            lit, lamps_on = cls.FIXTURE_MODES[fixture["mode"]]
            for mesh in fixture["meshes"]:
                out.setdefault(mesh, {}).update(
                    {attr: lit for attr in cls.DIFFUSE_VISIBILITY}
                )
            for lamp, level in (fixture.get("lamps") or {}).items():
                out.setdefault(lamp, {})[intensity] = float(level) if lamps_on else 0.0
        return out

    @classmethod
    def diff(
        cls, a: Dict[str, Any], b: Dict[str, Any], tolerance: float = 1e-4
    ) -> List[str]:
        """What changes from rig *a* to rig *b*, one line each (empty when they match).

        A light's statement is compared key by key, a key left out as UsdLux's
        fallback for its type, each value relative to its size (a statement's
        intensity is nits); its translate within *tolerance* meters, its
        rotation as an orientation. An override set on one side only reads as
        ``(unset)``.
        """
        a, b = cls.normalize(a), cls.normalize(b)
        la = {light["name"]: light for light in a["lights"]}
        lb = {light["name"]: light for light in b["lights"]}
        out = [f"- {n} ({la[n]['type']})" for n in sorted(set(la) - set(lb))]
        out += [f"+ {n} ({lb[n]['type']})" for n in sorted(set(lb) - set(la))]
        for name in sorted(set(la) & set(lb)):
            x, y = la[name], lb[name]
            if x["type"] != y["type"]:
                out.append(f"{name}: type {x['type']} -> {y['type']}")
            sx, sy = cls._statement(x), cls._statement(y)
            sx.pop("type")
            sy.pop("type")
            out += cls._diff_dict(f"{name}: ", sx, sy, tolerance, cls._same_relative)
            if not cls.same(x["translate"], y["translate"], tolerance):
                out.append(
                    f"{name}: translate {cls._fmt(x['translate'])} -> {cls._fmt(y['translate'])}"
                )
            if not cls._same_rotation(x["rotateXYZ"], 0, y["rotateXYZ"], 0, tolerance):
                out.append(
                    f"{name}: rotateXYZ {cls._fmt(x['rotateXYZ'])} -> {cls._fmt(y['rotateXYZ'])}"
                )
            if x.get("visible", True) != y.get("visible", True):
                out.append(
                    f"{name}: visible {x.get('visible', True)} -> {y.get('visible', True)}"
                )
            ax, ay = x.get("attrs") or {}, y.get("attrs") or {}
            for host in sorted(set(ax) | set(ay)):
                out += cls._diff_dict(
                    f"{name}: {host} ",
                    ax.get(host) or {},
                    ay.get(host) or {},
                    tolerance,
                    cls._same_relative,
                )
            out += cls._diff_dict(
                f"{name}: user attr ",
                x.get("user_attrs") or {},
                y.get("user_attrs") or {},
                tolerance,
            )
        for section in ("existing", "materials"):
            out += cls._diff_dict(
                f"{section} ",
                cls._plugs(a.get(section)),
                cls._plugs(b.get(section)),
                tolerance,
            )
        return out

    @classmethod
    def fingerprint(cls, payload: Dict[str, Any]) -> str:
        """A short hash of a rig's lights, blind to float noise (what "edited" compares)."""
        lights = [
            dict(
                cls._statement(light),
                **{k: light[k] for k in cls._PLACEMENT if k in light},
            )
            for light in cls.normalize(payload)["lights"]
        ]
        return hashlib.sha1(
            json.dumps(cls._rounded(lights), sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]

    @classmethod
    def landed_overrides(
        cls, payload: Dict[str, Any]
    ) -> Tuple[Dict[str, Dict[str, Dict[str, Any]]], List[str]]:
        """*payload*'s overrides as they land: ``({section: {node: {attr:
        value}}}, yielded)``.

        An override of a plug that follows another (:meth:`LightRigHost.plug`)
        lands on the plug it follows. Where the payload also names that plug
        itself, its own value wins and the follower is dropped -- one
        *yielded* line when the two disagree. Apply, compare and a layer's
        emission target read the overrides through this.
        """
        host = cls.HOST
        sections = {s: payload.get(s) or {} for s in ("existing", "materials")}
        named = {
            host.plug_key(f"{node}.{attr}"): value
            for nodes in sections.values()
            for node, attrs in nodes.items()
            if host.exists(node)
            for attr, value in attrs.items()
        }
        landed: Dict[str, Dict[str, Dict[str, Any]]] = {}
        yielded: List[str] = []
        for section, nodes in sections.items():
            for node, attrs in nodes.items():
                kept = {}
                for attr, value in attrs.items():
                    found = host.plug(node, attr) if host.exists(node) else None
                    follows = found and found[1] != found[0]
                    key = host.plug_key(found[1]) if follows else None
                    if key in named:
                        if named[key] != value:
                            yielded.append(
                                f"{node}.{attr}: follows {found[1]}, which the rig "
                                f"sets to {named[key]!r}"
                            )
                        continue
                    kept[attr] = value
                if kept:
                    landed.setdefault(section, {})[node] = kept
        return landed, yielded

    # ------------------------------------------------------------- the scene
    def _capture(self, group: str) -> Tuple[Dict[str, Any], List[str]]:
        """``(the lights under *group* as a payload, the host's notices)``."""
        lights, notices = self.HOST.capture_lights(group)
        source = dict(self.HOST.source() or {})
        source["table"] = LightFactors.VERSION
        payload = {
            "version": self.PAYLOAD_VERSION,
            "group": group,
            "lights": sorted(lights, key=lambda light: light["name"]),
            "source": source,
        }
        return payload, list(notices)

    def capture(self, group: Optional[str] = None) -> Dict[str, Any]:
        """The lights under *group* as a version 2 payload (their overrides are
        not included: see :meth:`save`): each the host's statement of it and
        its transform, and ``source`` naming who read them. A light the
        statement cannot hold is left out (:meth:`save` says which)."""
        return self._capture(group or self.group)[0]

    # ------------------------------------------------------------- scene state
    @classmethod
    def _record(cls) -> Dict[str, Any]:
        """This scene's ``SceneRecords.LIGHT_RIGS``: ``{group: entry}``."""
        return dict(SceneRecords.LIGHT_RIGS.load(cls.HOST.record_store(), {}) or {})

    @staticmethod
    def _key(group: str) -> str:
        return group.split("|")[-1]

    def _entry(self, group: str) -> Dict[str, Any]:
        """The record's entry for *group*: ``rig``, ``print``, ``extras``, ``previous``."""
        return dict(self._record().get(self._key(group)) or {})

    def _write_entry(self, group: str, entry: Dict[str, Any]) -> None:
        record = self._record()
        record[self._key(group)] = entry
        SceneRecords.LIGHT_RIGS.save(self.HOST.record_store(), record)

    def applied(self, group: Optional[str] = None) -> Tuple[Optional[str], bool]:
        """``(rig name, edited since)`` for the rig in *group*; ``(None, False)`` when none went in."""
        group = group or self.group
        entry = self._entry(group)
        if not self.HOST.exists(group) or "print" not in entry:
            return None, False
        name = entry.get("rig") or None
        return name, self.fingerprint(self.capture(group)) != entry["print"]

    def compare(
        self, rig: Union[str, Dict[str, Any]], group: Optional[str] = None
    ) -> List[str]:
        """What applying *rig* would change in the scene, one line each (empty: nothing).

        Unlike :meth:`diff`, only the plugs *rig* overrides count, and only
        this host's own settings (``attrs``): another host's build nothing here.
        """
        with self.HOST.payload_units():
            target = self.normalize(self.load(rig) if isinstance(rig, str) else rig)
            group = group or target.get("group") or self.group
            scene = self.capture(group)
            landed, _yielded = self.landed_overrides(target)
            for section in ("existing", "materials"):
                target[section] = landed.get(section) or {}
                scene[section] = self.HOST.current_values(target[section])
            here = (self.HOST.source() or {}).get("host")
            if here:
                for light in target["lights"]:
                    own = (light.get("attrs") or {}).get(here)
                    light.pop("attrs", None)
                    if own:
                        light["attrs"] = {here: own}
            return self.diff(scene, target)

    def scene_rigs(self) -> List[Tuple[str, Optional[str]]]:
        """``(group, rig name)`` for every rig group in the scene."""
        return [
            (group, entry.get("rig") or None)
            for group, entry in self._record().items()
            if "print" in entry and self.HOST.exists(group)
        ]

    def can_swap_back(self, group: Optional[str] = None) -> bool:
        """Whether :meth:`swap_back` has a rig to return to (in *group*, or any group)."""
        record = self._record()
        if group:
            return bool((record.get(self._key(group)) or {}).get("previous"))
        return any(entry.get("previous") for entry in record.values())

    def remove(self, group: Optional[str] = None) -> List[str]:
        """Delete *group*, its lights, and what only they used."""
        group = group or self.group
        if not self.HOST.exists(group):
            return []
        with self.HOST.undo_step("Light Rig: Remove"):
            return self.HOST.remove_group(group)

    def apply(
        self,
        rig: Union[str, Dict[str, Any]],
        group: Optional[str] = None,
        snapshot: bool = True,
        name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Swap the scene's rig for *rig* (a library name or a payload).

        The lights under the group are replaced, each built where it stands
        by the host's build adapter; the overrides are set on the nodes they
        name. With *snapshot*, the outgoing rig -- its lights and the current
        values of every plug either rig overrides -- is kept first, so
        :meth:`swap_back` returns to it. One undo reverts the swap. A version 1
        rig is upgraded at the door (:meth:`normalize`).

        Returns:
            dict: ``name``, ``group``, ``lights`` (built), ``skipped``
            (overrides and lights left alone, with the reason),
            ``disconnected`` (driven plugs the rig took over; swap back and
            undo reconnect them) and ``notices`` (a version 1 rig's upgrade
            notice, then what each light's build said).
        """
        # A driver the rig hands back is reconnected in these (set_overrides).
        scene_units = self.HOST.scene_units()
        with self.HOST.payload_units():
            if isinstance(rig, str):
                name = name or rig
                rig = self.store.load(rig)
            canon, notice = self._canonical(rig, name)
            self._say(notice)
            canon.pop("applied", None)
            group = group or canon.get("group") or self.group
            self.HOST.prepare({light["type"] for light in canon["lights"]}, group)
            previous = None
            if snapshot:  # outside the swap's undo step, as prepare is
                held, _ = self.applied(group)
                previous = self._snapshot(group, also=canon)
                if held:
                    previous["applied"] = held
            report = self._build(canon, group, name, previous, scene_units)
        if notice:
            report["notices"].insert(0, notice)
        return report

    def swap_back(self, group: Optional[str] = None) -> Dict[str, Any]:
        """Return to the rig the last :meth:`apply` replaced in *group* (again to toggle back).

        With no *group*: the one group in this scene with a rig to return to.

        Raises:
            LookupError: nothing has been replaced in this scene, or several
                groups could swap back and none was named.
        """
        if group is None:
            groups = [g for g, e in self._record().items() if e.get("previous")]
            if len(groups) > 1:
                raise LookupError(
                    f"Several rig groups can swap back ({', '.join(groups)}): name one."
                )
            group = groups[0] if groups else self.group
        previous = self._entry(group).get("previous")
        if not previous:
            raise LookupError(
                "No rig to swap back to: no Apply has replaced one in this scene."
            )
        return self.apply(previous, group=group, name=previous.get("applied"))

    def _build(
        self,
        canon: Dict[str, Any],
        group: str,
        name: Optional[str],
        previous: Optional[Dict[str, Any]] = None,
        scene_units: Any = None,
    ) -> Dict[str, Any]:
        host = self.HOST
        report = {
            "name": name,
            "group": group,
            "lights": [],
            "skipped": [],
            "disconnected": [],
            "notices": [],
        }
        with host.undo_step("Light Rig: Apply"):
            kept = self._entry(group).get("previous")  # a build without a snapshot keeps it
            # The group keeps its place: a scene parks its rig under a group the exporter skips.
            parent = host.group_parent(group) if host.exists(group) else None
            self.remove(group)
            landed, report["skipped"] = self.landed_overrides(canon)
            for section in ("existing", "materials"):
                for node, attrs in (landed.get(section) or {}).items():
                    skipped, disconnected = host.set_overrides(node, attrs, scene_units)
                    report["skipped"] += skipped
                    report["disconnected"] += disconnected
            made = []
            for light in canon["lights"]:
                built, said = host.build_light(light)
                if built:
                    made.append(built)
                    report["notices"] += said
                else:
                    report["skipped"] += said
            report["group"], report["lights"] = host.group_lights(made, group, parent)
            entry = {
                "rig": name or "",
                "print": self.fingerprint(self.capture(report["group"])),
                "extras": {
                    k: v
                    for k, v in canon.items()
                    if k not in ("version", "group", "lights", "applied")
                },
            }
            if previous is not None or kept:
                entry["previous"] = previous if previous is not None else kept
            self._write_entry(report["group"], entry)  # inside the undo step: undo restores it
        return report

    def _snapshot(
        self,
        group: str,
        also: Optional[Dict[str, Any]] = None,
        notices: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """The rig in *group* as a payload: its lights, the current values of the
        plugs it (and *also*) overrides, and the sections it was applied with
        (its ``source`` under this host's read of its lights). The capture's
        notices go to *notices*."""
        payload, said = self._capture(group)
        if notices is not None:
            notices += said
        extras = self._entry(group).get("extras") or {}
        for section in ("existing", "materials"):
            plugs = {**{n: dict(a) for n, a in (extras.get(section) or {}).items()}}
            for node, attrs in ((also or {}).get(section) or {}).items():
                plugs.setdefault(node, {}).update(attrs)
            values = self.HOST.current_values(plugs)
            if values:
                payload[section] = values
        for key, value in extras.items():
            if key == "source":  # carried, with who read these lights over it
                payload["source"] = dict(dict(value or {}), **payload["source"])
            elif key not in ("existing", "materials"):
                payload[key] = value
        return payload

    # ------------------------------------------------------------- the library
    def names(self) -> List[str]:
        """The saved rigs, sorted."""
        return sorted(self.store.list())

    def load(self, name: str) -> Dict[str, Any]:
        """A saved rig's payload, version 2: a version 1 rig upgraded at the
        door (its notice said once; the file stays version 1 until saved).
        Raises ``KeyError`` when there is none, ``ValueError`` when it cannot
        be read (naming the cure)."""
        payload, notice = self._upgraded(self.store.load(name), name)
        self._say(notice)
        return payload

    def save(
        self,
        name: str,
        description: Optional[str] = None,
        group: Optional[str] = None,
        force: bool = False,
    ) -> str:
        """Save the rig in *group* as *name*, version 2; returns the file written.

        The payload holds the group's lights (the host's statement of each and
        its transform), the current values of the plugs the rig it came from
        overrides, and that rig's carried sections; ``source`` names who read
        the lights and the light factor table's version. A light the statement
        cannot hold is left out and said (a warning). The library entry records
        *description* and the rig it came from (``parent``).

        Raises:
            PermissionError: *name* is locked (``PresetReadOnlyError``).
        """
        group = group or self.group
        notices: List[str] = []
        with self.HOST.payload_units():
            payload = self._snapshot(group, notices=notices)
            parent, _ = self.applied(group)
        for notice in notices:
            self.logger.warning(f"Saving {name}: {notice}")
        path = self.store.save(name, payload, force=force)
        fields = {"lights": len(payload["lights"]), "group": group}
        if description is not None:
            fields["description"] = description
        if parent and parent != name:
            fields["parent"] = parent
        self.store.set_info(name, **fields)
        if self.HOST.exists(group):  # the scene's rig IS this saved rig now
            entry = self._entry(group)
            entry.update(
                rig=name,
                print=self.fingerprint(payload),
                extras={
                    k: v
                    for k, v in payload.items()
                    if k not in ("version", "group", "lights")
                },
            )
            self._write_entry(group, entry)
        return str(path)

    def delete(self, name: str) -> bool:
        """Delete a saved rig (a locked one stays). Returns ``True`` when one went."""
        return self.store.delete(name)

    def rename(self, old: str, new: str) -> bool:
        """Rename a saved rig; ``False`` when *new* is taken or *old* is locked or missing."""
        return self.store.rename(old, new)


LightRig._bind_tables()

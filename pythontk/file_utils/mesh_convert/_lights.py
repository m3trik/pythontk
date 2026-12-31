# !/usr/bin/python
# coding=utf-8
"""A file's lights as each format states them: one rule for every writer.

A light is stated once, in UsdLux's terms (:class:`~pythontk.LightStatement`).
A USD holds the statement itself (``ptk.UsdLightPass``); a format with no UsdLux
holds its punctual form (:meth:`LightStatement.punctual`): a sun's illuminance
in lux, a point's or a spot's radiant intensity in candela, a spot's two half
angles. glTF states exactly that (``KHR_lights_punctual``, always in meters),
so a GLB's lights are those numbers. An FBX has no unit of its own for a
light, so it follows the reading its stock importers share
(:attr:`_Lights.FBX_CONVENTION`), from the same numbers.

A file carries the lights it was exported with: whether a light ships is the
export's choice, never a converter's. What a format cannot state (glTF has no
light with a surface, and none that takes light away) is named, once per file.

The FBX converter's lights are corrected on its output
(:meth:`_Lights.glb_lights_from_fbx`), and the lights it would merge are named
apart in the copy it reads (``FbxMedia.name_lights``). Weighed and not adopted
(CODE_STANDARD section 15):

* Restating the merged lights in the GLB from the FBX's own rows: each value
  converted a second time, beside the converter's own conversion; named apart,
  the converter makes each light itself.
* Naming the lights apart in the delivered FBX: the bytes a host exported,
  changed for one reader's defect; the copy the converter reads is already
  made for its others (sounds, grayscale maps).

Every GLB of a delivery holds a light one way, whatever it was converted from
(:meth:`_Lights.place`): its node keeps the name, transform and animation of
the FBX's light node, which shines along its own -Y, and the light sits on a
``<node>_light`` child turned from that -Y to glTF's -Z (:attr:`_Lights.TURN`).

A GLB a host's own glTF writer wrote is restated from the statements
(:meth:`_Lights.state_written_glb_lights`). Weighed and not adopted:

* The writer's own physical lighting mode (one host's ``COMPAT``; measured
  2026-12-08): its candela and lux are the statement's at a scene scale of 1
  and of 0.01 alike, but they are its own rule's conversion beside the
  statement's, a color temperature is folded into a color past glTF's range of
  0 to 1, a spot with no soft edge keeps an inner angle equal to its outer one
  (glTF requires it below), and the light stays on its writer's node, turned
  and named after its data: a second layout every reader would have to know.
* The stated light left on its writer's node: the same second layout.
"""

import logging
import math
import struct
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.mesh_convert.glb.edit import GlbTarget


class _Lights:
    """The lights of an FBX and of a GLB, behind :class:`MeshConvert`."""

    #: The glTF extension a GLB states its lights in.
    GLTF_LIGHTS = "KHR_lights_punctual"
    #: How an FBX states a light, in one statement (the format guide renders it).
    FBX_CONVENTION = (
        "An FBX light's `Intensity` is a percentage with no unit of its own, so "
        "a delivered FBX follows the reading the FBX SDK's own host writes and "
        "its stock importers share: 100 "
        "times the light's intensity, a sun's in lux and a point's or a spot's "
        "in candela over the square of the file's length unit in meters (a "
        "light that decays with the square of a distance counted in the "
        "file's units; `DecayType` quadratic). Every light's `Color` is linear "
        "Rec.709; a spot's `InnerAngle` and `OuterAngle` are whole cone angles "
        "in degrees; a sun and a spot shine along their node's -Y. On a "
        "centimeter file a point light of 1 candela is so `Intensity` 1,000,000."
    )
    #: An FBX ``LightType`` per punctual type, and the types a punctual light
    #: has none for (an area and a volume light: a light with a surface).
    FBX_TYPES = {"point": 0, "directional": 1, "spot": 2}
    FBX_SURFACE_TYPES = {3: "area", 4: "volume"}
    #: How a GLB names the lights it could not state, once per file.
    LEFT_OUT = (
        "GLB: no light for {names} (not stated as glTF's by this conversion; "
        "the file it was converted from carries each)."
    )
    #: How a GLB names the lights its caller asked it to leave out (``strip_lights``).
    STRIPPED = (
        "GLB: no light for {names} (left out as asked; the file it was "
        "converted from carries each)."
    )
    #: The turn from an FBX light's axis (-Y) to a glTF light's (-Z): -90
    #: degrees about X, as a quaternion (x, y, z, w). A GLB's light child
    #: takes it (:meth:`place`); an FBX light on a node shining along -Z
    #: takes it as its ``PostRotation``.
    TURN = [-math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
    #: What a light's own child is named after its node (``<node>_light``):
    #: a GLB's, turned (:meth:`place`), and an FBX's beside what its node holds.
    CHILD_SUFFIX = "_light"
    #: What a glTF light means by a value it leaves out (``KHR_lights_punctual``).
    GLTF_DEFAULTS = {"color": (1.0, 1.0, 1.0), "intensity": 1.0, "innerConeAngle": 0.0, "outerConeAngle": math.pi / 4.0}

    def __init__(self, mc):
        self._mc = mc

    # ------------------------------------------------------------------ FBX
    @classmethod
    def fbx_values(
        cls, light: Mapping[str, Any], meters_per_unit: float, shadows: bool = True
    ) -> Dict[str, Any]:
        """The FBX properties of the punctual *light* on a file whose length
        unit is *meters_per_unit* (:attr:`FBX_CONVENTION`).

        Parameters:
            light: A punctual light (:meth:`pythontk.LightStatement.punctual`).
            meters_per_unit: The file's length unit in meters (a centimeter
                file: 0.01).
            shadows: Whether it casts shadows (the statement's ``shadow:enable``).

        Example:
            >>> _Lights.fbx_values({"type": "point", "color": [1.0, 1.0, 1.0], "intensity": 1.0}, 0.01)["Intensity"]
            1000000.0
        """
        kind = light["type"]
        level = 100.0 * float(light["intensity"])
        values: Dict[str, Any] = {
            "LightType": cls.FBX_TYPES[kind],
            "Color": tuple(float(c) for c in light["color"]),
            "Intensity": level if kind == "directional" else level / float(meters_per_unit) ** 2,
            "DecayType": 0 if kind == "directional" else 2,
            "CastShadows": bool(shadows),
        }
        if kind == "spot":
            values["InnerAngle"] = 2.0 * math.degrees(float(light["spot"]["innerConeAngle"]))
            values["OuterAngle"] = 2.0 * math.degrees(float(light["spot"]["outerConeAngle"]))
        return values

    @staticmethod
    def _host_edge(statement: Mapping[str, Any]) -> bool:
        """Whether *statement* leaves a cone's edge to the host (no
        ``shaping:cone:softness``): a file then keeps the inner angle its
        writer wrote, in every format."""
        return "shaping:cone:softness" not in statement

    @staticmethod
    def _cone(outer: float, inner: float) -> Dict[str, float]:
        """A punctual spot's two half angles in radians, from a cone of half
        angles *outer* and *inner*: the cone :meth:`LightStatement.punctual`
        makes of it, so its limits (the outer no wider than glTF holds, the
        inner below it) are stated there alone."""
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement

        outer, inner = float(outer), float(inner)
        cone = {
            "type": "SphereLight",
            "shaping:cone:angle": math.degrees(outer),
            "shaping:cone:softness": 1.0 - inner / outer if outer else 0.0,
        }
        return dict(LightStatement.punctual(cone)["spot"])

    #: How a pass names the FBX lights it left as written, per reason.
    FBX_LEFT = {
        "unstated": "FBX: %s left as written (a light with a surface: an FBX states no unit for one).",
        "ambiguous": "FBX: %s left as written (several of the file's lights have its path, or else its name: a tie is never guessed).",
        "animated": "FBX: %s left as written (the file animates it, in the numbers it was written with).",
    }
    #: How it names one its host states nothing of, with why.
    FBX_REFUSED = "FBX: %s left as written, in its writer's numbers (%s)."

    def state_fbx_lights(
        self,
        fbx: str,
        entries: Sequence[Mapping[str, Any]],
        logger: Any = None,
        refused: Optional[Mapping[str, Sequence[str]]] = None,
    ) -> Dict[str, List[str]]:
        """Set each light of the FBX at *fbx* from its statement, by
        :attr:`FBX_CONVENTION`: what :meth:`MeshConvert.state_fbx_lights`
        documents."""
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer
        from pythontk.file_utils.mesh_convert.fbx_file import FbxFile
        from pythontk.file_utils.mesh_convert.fbx_media import FbxMedia

        log = logger or logging.getLogger(__name__)
        stated = [entry for entry in entries if not entry.get(LightTransfer.HIDDEN)]
        if not (stated or refused) or not FbxFile.is_fbx(fbx):
            return FbxMedia.state_lights(fbx, {})
        if refused:
            held = {light["name"] for light in FbxFile.load(fbx, raw_payloads=False).lights()}
            for name, why in refused.items():
                if name in held:
                    log.info(self.FBX_REFUSED, name, " ".join(why) or "no statement")
        unit = FbxFile.load(fbx, raw_payloads=False).meters_per_unit()
        rows: Dict[str, Optional[Dict[str, Any]]] = {}
        for entry in stated:
            statement = entry[LightTransfer.LIGHT]
            light = LightStatement.punctual(statement)
            shadows = bool(LightStatement.resolved(dict(statement))["shadow:enable"])
            values = None if light is None else self.fbx_values(light, unit, shadows)
            if values and self._host_edge(statement):
                values.pop("InnerAngle", None)
            rows["|" + "|".join(entry[LightTransfer.PATH])] = values
        report = FbxMedia.state_lights(fbx, rows)
        for key, saying in self.FBX_LEFT.items():
            if report[key]:
                log.info(saying, ", ".join(path.rsplit("|", 1)[-1] for path in report[key]))
        return report

    # ------------------------------------------------------------------ GLB
    @classmethod
    def gltf_punctual(cls, light: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The glTF *light* as a punctual light (the form of
        :meth:`pythontk.LightStatement.punctual`), each value it leaves out
        glTF's (:attr:`GLTF_DEFAULTS`); None for a type glTF does not define.

        Example:
            >>> _Lights.gltf_punctual({"type": "point"})
            {'type': 'point', 'color': [1.0, 1.0, 1.0], 'intensity': 1.0}
        """
        kind = light.get("type")
        if kind not in cls.FBX_TYPES:  # glTF's three, each an FBX type
            return None
        default = cls.GLTF_DEFAULTS
        out: Dict[str, Any] = {
            "type": kind,
            "color": [float(c) for c in light.get("color", default["color"])],
            "intensity": float(light.get("intensity", default["intensity"])),
        }
        if kind == "spot":
            spot = light.get("spot") if isinstance(light.get("spot"), dict) else {}
            out["spot"] = {key: float(spot.get(key, default[key])) for key in ("innerConeAngle", "outerConeAngle")}
        return out

    @classmethod
    def place(cls, gltf: Dict[str, Any], index: int, stated: Dict[str, Any], taken: set) -> int:
        """Put the light *stated* (its ``KHR_lights_punctual`` on a node,
        ``{"light": i}``) on a new child of node *index*, turned by
        :attr:`TURN`, and return the child's index: how every GLB of a
        delivery holds a light (module docstring). The light takes the
        node's name where it has none; the child is ``<node>_light``,
        numbered past every name in *taken*, to which it is added (a record
        and a clip join a node by its name)."""
        lights = ((gltf.get("extensions") or {}).get(cls.GLTF_LIGHTS) or {}).get("lights") or []
        name = cls.node_name(gltf["nodes"][index], index)
        which = stated.get("light")
        if (
            isinstance(which, int)
            and 0 <= which < len(lights)
            and not lights[which].get("name")
        ):
            lights[which]["name"] = name
        held = {"extensions": {cls.GLTF_LIGHTS: stated}}
        return cls.turned_child(gltf, index, held, cls.TURN, cls.CHILD_SUFFIX, taken)

    @staticmethod
    def node_name(node: Mapping[str, Any], index: int) -> str:
        """The name of *node*, at *index*, that its turned child is named after
        (:meth:`turned_child`) and read back by (:meth:`is_turned_child`): its
        own, else ``node<index>``, as the GLB-to-FBX conversion names it."""
        return str(node.get("name") or f"node{index}")

    @staticmethod
    def turned_child(
        gltf: Dict[str, Any],
        index: int,
        held: Mapping[str, Any],
        turn: Sequence[float],
        suffix: str,
        taken: set,
    ) -> int:
        """Put *held* (the fields of what node *index* held: its light's
        ``extensions``, its ``camera``) on a new child of that node, turned by
        *turn* (a quaternion, x y z w), and return the child's index: the turn
        to glTF's axes touches what it held alone, never the node's children
        or its animation. The child is ``<node><suffix>``, numbered past every
        name in *taken*, to which it is added (a record and a clip join a node
        by its name). A light's is :meth:`place`; a camera's, the converter's
        (``_Fbx2Gltf._hold_cameras``)."""
        nodes = gltf["nodes"]
        name = _Lights.node_name(nodes[index], index)
        child, count = f"{name}{suffix}", 1
        while child in taken:
            count += 1
            child = f"{name}{suffix}{count}"
        taken.add(child)
        nodes.append({"name": child, "rotation": list(turn), **held})
        nodes[index].setdefault("children", []).append(len(nodes) - 1)
        return len(nodes) - 1

    @staticmethod
    def is_turned_child(
        node: Mapping[str, Any],
        child: Mapping[str, Any],
        held: str,
        turn: Sequence[float],
        suffix: str,
        index: int,
    ) -> bool:
        """Whether *child* is one :meth:`turned_child` put under *node*, at
        *index*: stating its field *held* and nothing else but its name and
        its rotation, turned by *turn*, and named ``<node><suffix>``
        (:meth:`node_name`) or that numbered past a taken name (``2``,
        ``3``...). A light's is :meth:`placed`; a camera's,
        ``_Fbx2Gltf.held_camera``."""
        if held not in child or set(child) - {"name", "rotation", held}:
            return False
        name, base = str(child.get("name") or ""), f"{_Lights.node_name(node, index)}{suffix}"
        tail = name[len(base):]
        if not name.startswith(base) or tail and not (tail.isascii() and tail.isdigit() and tail[0] != "0" and int(tail) > 1):
            return False
        rotation = child.get("rotation") or ()
        return len(rotation) == 4 and abs(sum(float(a) * b for a, b in zip(rotation, turn))) >= 1.0 - 1e-9

    @classmethod
    def placed(
        cls, node: Mapping[str, Any], child: Mapping[str, Any], index: int
    ) -> Optional[Dict[str, Any]]:
        """What *child* states of its light (its ``KHR_lights_punctual``)
        where it is the light :meth:`place` put under *node*, at *index*
        (:meth:`is_turned_child`, turned by :attr:`TURN`, named
        ``<node>_light``); else None."""
        extensions = child.get("extensions")
        stated = (
            extensions.get(cls.GLTF_LIGHTS) if isinstance(extensions, dict) else None
        )
        if not isinstance(stated, dict) or set(extensions) != {cls.GLTF_LIGHTS}:
            return None
        if not cls.is_turned_child(node, child, "extensions", cls.TURN, cls.CHILD_SUFFIX, index):
            return None
        return stated

    def glb_lights_from_fbx(self, glb: GlbTarget, meters_per_unit: float) -> int:
        """Make the lights the FBX converter wrote into *glb* glTF's own, and
        return how many nodes hold one.

        The converter copies an FBX light's numbers as they are, and glTF
        means others by them (measured on its output, 2026-12-08: a point of
        ``Intensity`` 10000 written as 100 candela on a centimeter file, a 60
        degree cone as a 60 degree half angle, a light still shining along its
        node's -Y). So each light is converted by :attr:`FBX_CONVENTION`:

        * a point's or a spot's intensity times the square of
          *meters_per_unit*, which makes it candela (a sun's is lux as written);
        * a spot's two angles halved, glTF's being half angles, the outer no
          wider than glTF holds and the inner below it;
        * the light moved onto a child of its node, turned from -Y to glTF's
          -Z. The node keeps its name, its transform and its animation, so
          whatever reads them (a record naming the node, a clip) reads them
          as before.

        Run on the converter's own output. A second run changes nothing:
        a light already on a turned child of its own is this pass's.

        Parameters:
            glb: The GLB, a path or an open edit.
            meters_per_unit: The source FBX's length unit in meters
                (``FbxFile.meters_per_unit``).
        """
        key = self.GLTF_LIGHTS
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            lights = ((gltf.get("extensions") or {}).get(key) or {}).get("lights") or []
            nodes = gltf.get("nodes") or []
            holders = [
                (index, node)
                for index, node in enumerate(nodes)
                if isinstance((node.get("extensions") or {}).get(key), dict)
            ]
            if not lights or not holders:
                return 0
            if all(node.get("rotation") == self.TURN and not node.get("children") for _index, node in holders):
                return 0
            default = self.GLTF_DEFAULTS
            taken = {node.get("name") for node in nodes}
            area = float(meters_per_unit) ** 2
            for light in lights:
                if light.get("type") in ("point", "spot"):
                    light["intensity"] = float(light.get("intensity", default["intensity"])) * area
                spot = light.get("spot")
                if light.get("type") == "spot" and isinstance(spot, dict):
                    spot.update(
                        self._cone(
                            float(spot.get("outerConeAngle", default["outerConeAngle"])) / 2.0,
                            float(spot.get("innerConeAngle", default["innerConeAngle"])) / 2.0,
                        )
                    )
            for index, node in holders:
                stated = node["extensions"].pop(key)
                if not node["extensions"]:
                    del node["extensions"]
                self.place(gltf, index, stated, taken)
            edit.dirty = True
            return len(holders)

    def state_glb_lights(self, glb: GlbTarget, fbx: str) -> List[str]:
        """:meth:`glb_lights_from_fbx` for the GLB converted from the FBX at
        *fbx*, and the names of the FBX's lights the GLB cannot state: one
        with a surface (:attr:`FBX_SURFACE_TYPES`), which the converter drops
        unsaid, and one of negative intensity (:meth:`_drop_dark`).

        The FBX is read only when it or the GLB holds a light, and read
        whole before the GLB changes: one that cannot be read (an ASCII one)
        raises with the GLB as it was, for the caller to leave its lights out.
        """
        with self._mc.open_glb(glb) as edit:
            held = bool(((edit.gltf.get("extensions") or {}).get(self.GLTF_LIGHTS) or {}).get("lights"))
            if not held and not self._names_a_light(fbx):
                return []
            from pythontk.file_utils.mesh_convert.fbx_file import FbxFile

            read = FbxFile.load(fbx, raw_payloads=False)
            unit = read.meters_per_unit()
            surface = [light["name"] for light in read.lights() if light["type"] in self.FBX_SURFACE_TYPES]
            if held:
                surface += self._drop_dark(edit)
                self.glb_lights_from_fbx(edit, unit)
            return surface

    def _drop_dark(self, edit: Any) -> List[str]:
        """Take each light of negative intensity out of the converter's GLB in
        *edit*, and return the names of the nodes that held one: the converter
        copies the sign, and glTF has no light that takes light away (its
        minimum is 0; ``LightStatement.punctual`` states none)."""
        key, gltf = self.GLTF_LIGHTS, edit.gltf
        lights = gltf["extensions"][key]["lights"]
        dark = {
            i
            for i, light in enumerate(lights)
            if float(light.get("intensity", 1.0)) < 0.0
        }
        if not dark:
            return []
        moved = {
            i: n for n, i in enumerate(i for i in range(len(lights)) if i not in dark)
        }
        names = []
        for index, node in enumerate(gltf.get("nodes") or []):
            extensions = node.get("extensions") or {}
            stated = extensions.get(key)
            if not isinstance(stated, dict):
                continue
            if stated.get("light") in dark:
                del extensions[key]
                if not extensions:
                    del node["extensions"]
                names.append(str(node.get("name") or index))
            elif stated.get("light") in moved:
                stated["light"] = moved[stated["light"]]
        kept = [light for i, light in enumerate(lights) if i not in dark]
        if kept:
            gltf["extensions"][key]["lights"] = kept
        else:
            del gltf["extensions"][key]
            if not gltf["extensions"]:
                del gltf["extensions"]
            for field in ("extensionsUsed", "extensionsRequired"):
                if key in (gltf.get(field) or ()):
                    gltf[field] = [name for name in gltf[field] if name != key]
                    if not gltf[field]:
                        del gltf[field]
        edit.dirty = True
        return names

    #: How :meth:`state_written_glb_lights` names the lights it leaves out,
    #: each once, by its reason (in this order), and those it states in part
    #: (:attr:`_WRITTEN_IN_PART`): at rest, or without its writer's range.
    WRITTEN_LEFT = {
        "surface": "GLB: no light for %s (a light with a surface: glTF states none).",
        "dark": "GLB: no light for %s (a light that takes light away: glTF states none).",
        "unstated": "GLB: no light for %s (no statement joins it, so none of its writer's numbers ship).",
        "unturned": (
            "GLB: no light for %s (its node cannot be turned to hold it as a "
            "delivery does without moving what it holds or plays)."
        ),
        "animated": "GLB: %s stated at rest (its writer animated a value in its own numbers).",
        "range": "GLB: %s stated with no range (its statement states none, so its writer's is not kept).",
    }
    _WRITTEN_IN_PART = ("animated", "range")

    def state_written_glb_lights(
        self,
        glb: GlbTarget,
        entries: Sequence[Mapping[str, Any]],
        meters_per_unit: float = 1.0,
        logger: Any = None,
    ) -> Dict[str, List[str]]:
        """What :meth:`MeshConvert.state_written_glb_lights` documents."""
        from pythontk.core_utils.engines.lighting.light_statement import LightStatement
        from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer
        from pythontk.core_utils.engines.scene_export.record_ids import RecordIds

        key = self.GLTF_LIGHTS
        report: Dict[str, List[str]] = {"stated": [], "left_out": [], "animated": []}
        left: Dict[str, List[int]] = {reason: [] for reason in self.WRITTEN_LEFT if reason not in self._WRITTEN_IN_PART}
        ranged: List[int] = []
        with self._mc.open_glb(glb) as edit:
            gltf = edit.gltf
            nodes = gltf.get("nodes") or []
            lights = ((gltf.get("extensions") or {}).get(key) or {}).get("lights") or []
            parent = {child: index for index, node in enumerate(nodes) for child in node.get("children") or ()}
            lit = {index for index, node in enumerate(nodes) if isinstance((node.get("extensions") or {}).get(key), dict)}
            names = [str(node.get("name") or f"node{index}") for index, node in enumerate(nodes)]
            stated: Dict[int, Dict[str, Any]] = {}
            joined = set()
            shown = [entry for entry in entries if not entry.get(LightTransfer.HIDDEN)]
            tree = RecordIds.of_tree((name, parent.get(index), None, False) for index, name in enumerate(names))
            standing = tree.standing(entry[LightTransfer.PATH] for entry in shown)
            for entry, found in zip(shown, standing):
                statement = entry[LightTransfer.LIGHT]
                light = LightStatement.punctual(statement)
                for index in found:
                    joined.add(index)
                    if light is None:
                        surface = LightStatement.resolved(dict(statement))["type"] in LightStatement.AREAS
                        left["surface" if surface else "dark"].append(index)
                    elif index in lit:
                        which = nodes[index]["extensions"][key].get("light")
                        written = lights[which] if isinstance(which, int) and 0 <= which < len(lights) else {}
                        stated[index] = self._written(light, written, statement, meters_per_unit)
                        if written.get("range") is not None:
                            ranged.append(index)
                    # A node holding no light: its writer wrote none (the export's
                    # choice), or it is on the node's own child already (place).
            # A node a statement joins holds its writer's light, whatever it is
            # named; one none joins, on its node's own child, a conversion's or
            # this pass's (place), and any other its writer's, with no statement.
            held = [
                index
                for index in sorted(lit)
                if index in joined or not (index in parent and self.placed(nodes[parent[index]], nodes[index], parent[index]) is not None)
            ]
            left["unstated"] += [index for index in held if index not in joined]
            turned = {index for index in stated if self._turnable(edit, index, parent)}
            left["unturned"] += [index for index in stated if index not in turned]
            if held:
                self._restate(edit, held, turned, stated, parent, report, names)
        named: Dict[str, List[str]] = {}
        for reason, indices in left.items():  # each light once, by its first reason
            named[reason] = list(dict.fromkeys(names[i] for i in indices if names[i] not in report["left_out"]))
            report["left_out"] += named[reason]
        named["animated"] = report["animated"] = list(dict.fromkeys(report["animated"]))
        named["range"] = list(dict.fromkeys(names[i] for i in ranged if i in turned))
        report["stated"] = list(dict.fromkeys(report["stated"]))
        log = logger or logging.getLogger(__name__)
        for reason, saying in self.WRITTEN_LEFT.items():
            if named[reason]:
                log.info(saying, ", ".join(named[reason]))
        return report

    def _written(
        self, light: Mapping[str, Any], written: Mapping[str, Any], statement: Mapping[str, Any], meters_per_unit: float
    ) -> Dict[str, Any]:
        """The punctual *light* as a GLB states it in a file whose length is
        *meters_per_unit* meters: a point's or a spot's candela over its
        square (a sun's lux as it is), and a spot's inner angle the one its
        writer wrote (*written*) where the statement leaves the edge to the
        host (:meth:`_host_edge`), as an FBX keeps it."""
        out: Dict[str, Any] = {
            "type": light["type"],
            "color": [float(c) for c in light["color"]],
            "intensity": float(light["intensity"]),
        }
        if light["type"] != "directional":
            out["intensity"] /= float(meters_per_unit) ** 2
        if light["type"] == "spot":
            inner = light["spot"]["innerConeAngle"]
            if self._host_edge(statement):
                was = written.get("spot") if isinstance(written.get("spot"), dict) else {}
                inner = float(was.get("innerConeAngle", self.GLTF_DEFAULTS["innerConeAngle"]))
            out["spot"] = self._cone(light["spot"]["outerConeAngle"], inner)
        return out

    #: A node's channels :meth:`_turn_frames` rewrites: by the node's own
    #: turn (its rotation and scale), and by its parent's (its translation and
    #: rotation).
    _OWN_PATHS, _UNDER_PATHS = ("rotation", "scale"), ("translation", "rotation")
    #: glTF's FLOAT component type: the keys a turned channel reads.
    _FLOAT = 5126

    def _turnable(self, edit: Any, index: int, parent: Mapping[int, int]) -> bool:
        """Whether node *index*'s frame can be turned to the delivery's
        (:meth:`_turn_frames`) keeping everything where it is: it holds no
        mesh, camera or skin and is no joint, no channel reaches it or a
        child by a pointer, and every channel turned reads float keys."""
        from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit

        gltf = edit.gltf
        node = gltf["nodes"][index]
        if {"mesh", "camera", "skin"} & set(node) or any(
            index in (skin.get("joints") or ()) for skin in gltf.get("skins") or ()
        ):
            return False
        under = {child for child, above in parent.items() if above == index}
        for animation in gltf.get("animations") or ():
            samplers = animation.get("samplers") or []
            for channel in animation.get("channels") or ():
                target = channel.get("target") or {}
                pointer = ((target.get("extensions") or {}).get("KHR_animation_pointer") or {}).get("pointer")
                if isinstance(pointer, str) and pointer.split("/")[1:3] in (
                    ["nodes", str(at)] for at in {index} | under
                ):
                    return False
                at, path = target.get("node"), target.get("path")
                if not ((at == index and path in self._OWN_PATHS) or (at in under and path in self._UNDER_PATHS)):
                    continue
                which = channel.get("sampler")
                output = samplers[which].get("output") if isinstance(which, int) and 0 <= which < len(samplers) else None
                accessors = gltf.get("accessors") or []
                if not (isinstance(output, int) and 0 <= output < len(accessors)):
                    return False
                if accessors[output].get("componentType") != self._FLOAT or GlbEdit.accessor_elements(edit, output) is None:
                    return False
        return True

    def _restate(
        self,
        edit: Any,
        held: Sequence[int],
        turned: Collection[int],
        stated: Mapping[int, Dict[str, Any]],
        parent: Mapping[int, int],
        report: Dict[str, List[str]],
        name: Sequence[str],
    ) -> None:
        """Take each of *held*'s lights off its node, put each of *turned*'s
        stated light back as every delivery's GLB holds one (:meth:`place`,
        its node's frame turned first: :meth:`_turn_frames`), and drop the
        writer's lights and the channels animating them."""
        from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit

        key, gltf = self.GLTF_LIGHTS, edit.gltf
        nodes = gltf["nodes"]
        root = gltf.setdefault("extensions", {}).setdefault(key, {})
        lights = root.setdefault("lights", [])
        writers = {index: nodes[index]["extensions"][key].get("light") for index in held}
        inside = f"/extensions/{key}/lights/"

        def into(channel: Dict[str, Any]) -> Optional[int]:
            target = channel.get("target") or {}
            pointer = ((target.get("extensions") or {}).get("KHR_animation_pointer") or {}).get("pointer")
            if isinstance(pointer, str) and pointer.startswith(inside):
                step = pointer[len(inside) :].split("/", 1)[0]
                return int(step) if step.isdigit() else -1
            return None

        theirs = set(writers.values())
        animated = {into(c) for a in gltf.get("animations") or () for c in a.get("channels") or ()}
        report["animated"] += [name[i] for i in turned if writers[i] in animated]
        dropped, released = GlbEdit._keep_channels(gltf, lambda channel, _clip: into(channel) in theirs)
        released |= self._turn_frames(edit, turned, parent)
        taken = {node.get("name") for node in nodes}
        for index in held:
            extensions = nodes[index]["extensions"]
            del extensions[key]
            if not extensions:
                del nodes[index]["extensions"]
            if index in turned:
                lights.append(stated[index])
                self.place(gltf, index, {"light": len(lights) - 1}, taken)
                report["stated"].append(name[index])
        # The lights no node holds go (the writer's), the rest renumbered.
        used = sorted(
            {
                n["extensions"][key]["light"]
                for n in nodes
                if isinstance((n.get("extensions") or {}).get(key), dict)
                and isinstance(n["extensions"][key].get("light"), int)
            }
        )
        remap = {old: new for new, old in enumerate(used)}
        root["lights"] = [lights[i] for i in used]
        for n in nodes:
            stated_on = (n.get("extensions") or {}).get(key)
            if isinstance(stated_on, dict) and stated_on.get("light") in remap:
                stated_on["light"] = remap[stated_on["light"]]
        for animation in gltf.get("animations") or ():
            for channel in animation.get("channels") or ():
                old = into(channel)
                if old in remap:
                    pointer = channel["target"]["extensions"]["KHR_animation_pointer"]
                    pointer["pointer"] = inside + str(remap[old]) + pointer["pointer"][len(inside) + len(str(old)) :]
        if not root["lights"]:
            del gltf["extensions"][key]
            if not gltf["extensions"]:
                del gltf["extensions"]
        for field in ("extensionsUsed", "extensionsRequired"):
            listed = [e for e in gltf.get(field) or () if e != key]
            if field == "extensionsUsed" and root["lights"]:
                listed.append(key)
            if listed:
                gltf[field] = listed
            else:
                gltf.pop(field, None)
        if released and GlbEdit.drop_orphaned_accessors(edit, released):
            GlbEdit.compact_bin(edit)
        if dropped:
            self._mc.prune_glb_animations(edit)
        edit.dirty = True

    def _turn_frames(self, edit: Any, turned: Collection[int], parent: Mapping[int, int]) -> set:
        """Turn each node of *turned* from its writer's light frame (glTF's,
        the light along its -Z) to the delivery's (:meth:`place`: along its
        -Y), keeping it, its children and every channel where they are: the
        node's rotation times :attr:`TURN`'s inverse (its scale's Y and Z
        swapped to match), each child's translation and rotation turned by
        :attr:`TURN`, at rest and at every key. Each of these maps is linear
        and keeps lengths, so a cubic spline's tangents turn by the map that
        turns its values, never normalized (a rotation's tangent is no unit
        quaternion), and the spline between keys turns with them. Return the
        accessors the channels stopped reading."""
        from pythontk.file_utils.mesh_convert._gltf_scene import _Gltf
        from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
        from pythontk.math_utils.quaternion import Quaternion

        turn, back = tuple(self.TURN), Quaternion.conjugate(self.TURN)

        def moved(values: Sequence[float], path: str, under: bool, own: bool, unit: bool = True) -> List[float]:
            if path == "translation":
                return list(Quaternion.rotate(turn, values)) if under else list(values)
            if path == "scale":
                return [values[0], values[2], values[1]] if own else list(values)
            q = Quaternion.multiply(turn, values) if under else tuple(values)
            q = Quaternion.multiply(q, back) if own else q
            return list(Quaternion.normalize(q) if unit else q)

        gltf = edit.gltf
        for index, node in enumerate(gltf["nodes"]):
            under, own = parent.get(index) in turned, index in turned
            if not (under or own):
                continue
            if "matrix" in node:  # column-major, as glTF states it
                matrix = [float(v) for v in node["matrix"]]
                if under:
                    matrix = _Gltf.mul(_Gltf.trs_matrix((0.0, 0.0, 0.0), turn, (1.0, 1.0, 1.0)), matrix)
                if own:
                    matrix = _Gltf.mul(matrix, _Gltf.trs_matrix((0.0, 0.0, 0.0), back, (1.0, 1.0, 1.0)))
                node["matrix"] = matrix
                continue
            if under and "translation" in node:
                node["translation"] = moved(node["translation"], "translation", under, own)
            node["rotation"] = moved(node.get("rotation", Quaternion.IDENTITY), "rotation", under, own)
            if own and "scale" in node:
                node["scale"] = moved(node["scale"], "scale", under, own)
        Plan = Tuple[int, str, bool, bool, bool]
        planned: Dict[Plan, int] = {}
        payloads: List[bytes] = []
        wired: List[Tuple[Dict[str, Any], Dict[str, Any], int, Plan]] = []
        readers: Dict[Tuple[int, int], int] = {}
        for number, animation in enumerate(gltf.get("animations") or ()):
            for channel in animation.get("channels") or ():
                readers[(number, channel.get("sampler"))] = readers.get((number, channel.get("sampler")), 0) + 1
        for number, animation in enumerate(gltf.get("animations") or ()):
            samplers = animation.get("samplers") or []
            for channel in animation.get("channels") or ():
                target = channel.get("target") or {}
                at, path = target.get("node"), target.get("path")
                under, own = parent.get(at) in turned, at in turned
                if not ((own and path in self._OWN_PATHS) or (under and path in self._UNDER_PATHS)):
                    continue
                sampler = samplers[channel["sampler"]]
                output, spline = sampler["output"], sampler.get("interpolation") == "CUBICSPLINE"
                plan = (output, path, under, own, spline)
                if plan not in planned:
                    width = 4 if path == "rotation" else 3
                    raw = b"".join(GlbEdit.accessor_elements(edit, output))
                    flat = struct.unpack(f"<{len(raw) // 4}f", raw)
                    # A spline's keys are (in-tangent, value, out-tangent): its values alone are unit.
                    keys = [
                        moved(flat[i : i + width], path, under, own, not spline or (i // width) % 3 == 1)
                        for i in range(0, len(flat), width)
                    ]
                    planned[plan] = len(payloads)
                    payloads.append(struct.pack(f"<{len(flat)}f", *(v for k in keys for v in k)))
                wired.append((animation, channel, number, plan))
        if not payloads:
            return set()
        views = GlbEdit.append_bin_views(edit, payloads)
        if not views:
            raise ValueError("GLB lights: the file's buffer is external, so its light channels cannot be turned.")
        accessors = gltf.setdefault("accessors", [])
        made: Dict[Plan, int] = {}
        released = set()
        for animation, channel, number, plan in wired:
            if plan not in made:
                old = accessors[plan[0]]
                accessors.append(
                    {"bufferView": views[planned[plan]], "componentType": self._FLOAT, "count": old["count"], "type": old["type"]}
                )
                made[plan] = len(accessors) - 1
            sampler = animation["samplers"][channel["sampler"]]
            if readers[(number, channel["sampler"])] > 1:  # shared: this channel's own copy
                readers[(number, channel["sampler"])] -= 1
                animation["samplers"].append(dict(sampler))
                channel["sampler"] = len(animation["samplers"]) - 1
                sampler = animation["samplers"][-1]
            released.add(sampler["output"])
            sampler["output"] = made[plan]
        return released

    @staticmethod
    def _names_a_light(fbx_path: str) -> bool:
        """Whether the FBX at *fbx_path* states a light's type: every light
        but a point does, so a file with a surface light does."""
        import mmap

        try:
            with open(fbx_path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
                return FileUtils.find_mapped(data, b"LightType") >= 0
        except (OSError, ValueError):
            return False

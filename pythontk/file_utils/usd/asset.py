# !/usr/bin/python
# coding=utf-8
"""A product as one layered USD asset, written from a CAD import's record.

The asset is the standard USD shape: a small interface layer a scene references,
over a payload whose layers each have one source, so a change rewrites only its
own layer::

    <name>_usd/
        <name>.usda    interface: the root prim (kind component, the default
                       prim) and its payload
        payload.usda   the look layer over the geometry layer
        look.usda      the zones' materials, and nothing else
        geo.usdc       the parts, the assembly tree and its placements, each
                       face bound to its color zone

The geometry layer holds each tessellation once, under ``prototypes`` (a
``class``: abstract, so no traversal draws it, and what USD and Omniverse's
validator expect of prims that exist to be referenced): one ``mesh`` per part and profile, its faces of
each color a material subset. Each placement holds its part as the LOD
convention every host reads -- a group named for the part over its levels
``<part>_LOD0..n``, one per profile, the finest chord first, in a variant set
``LOD`` -- and each level is a reference to its tessellation, instanceable where
the part is of one color, so a fastener placed a hundred times is one mesh per
profile. The group and its
levels are plain hierarchy, outside every prototype, because hosts' importers
keep that and not a prototype's own hierarchy (measured 2026-12-02: one folds a
prototype's levels into loose meshes drawn over one another). A part of one
profile is its group, the instance itself. Faces are bound to color ZONES, ``/<root>/mtl/<zone>``, by the geometry layer;
the look layer only states each zone's material, so a finish (a variant on the
interface) re-states a zone and every face of it, instanced or not, takes it, and
either layer is written without the other. A zone is one CAD color by default.
USD shares an instance's prototype between every reference to the asset in a
scene, and a binding inside it would bind them all to one reference's zones, so
a level of one zone is bound on its instance, outside the prototype, and a level
of several zones (its subsets bound inside it) is not instanced: each reference
wears its own zones. A placement with a color of its own is not instanced: its
faces of the part's color are bound to that color's zone (a face with a color of
its own keeps it, as the record states).

Lengths are meters and +Y is up by default, the frame of the record's own GLBs
and of the scene records (+Z on request: SimReady's and Isaac's frame): the record's millimeters and axes are converted into the points
and placements, so no reader converts anything. Names are the record's, each
a USD prim name (:meth:`UsdAsset._prim_name`), the record's own spelling
kept as each prim's ``displayName``; a placed part is kind ``subcomponent``. The record is the contract this reads, not the CAD file,
so any backend that writes one writes this asset too (a placement's own color
is named by the import's color-zone rule, ``CadImport.material_name``).

The meshes are read from the record's OBJ files with their ``usemtl`` groups,
each a color zone, in the layout ``CadImport`` writes (triangles, each corner a
point and its own normal: ``f a//a b//b c//c``; any other is refused);
``UsdMeshWriter``'s reader merges a file into one mesh and drops its groups, so
this module reads them itself. Weighed (2026-12-02):
writing the asset from the importer's in-memory meshes (the record, not the
importer, is the contract a later backend writes), and NVIDIA's OpenUSD
Exchange SDK for the prims (its wheels bundle their own USD).
"""

import hashlib
import json
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.file_utils.cad_import._cad_import import CadImport
from pythontk.file_utils.cad_import.cad_record import CadRecord
from pythontk.file_utils.lod_chain import LodChain
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.file_utils.usd.materials import UsdMaterials

#: +Y up -> +Z up (column vectors).
_Y_TO_Z = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])

#: The record's up axis -> the rotation onto +Y up (column vectors).
_UP_TO_Y = {
    "y": np.eye(3),
    "z": np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]),
}

#: OBJ face lines (after ``f``) as a record's OBJ states them: triangles, each
#: corner a point and its normal (``a//a``).
_TRIANGLES = re.compile(r"(?:[ \t]*\d+//\d+[ \t]+\d+//\d+[ \t]+\d+//\d+[ \t]*\r?\n)*")


class _UsdAssetInternal:
    """The record's parts as plain arrays, and the pxr writing, kept apart."""

    @staticmethod
    def _read_obj(path: str) -> Dict[str, Any]:
        """A CAD import's OBJ as arrays: ``points`` and ``normals`` (N, 3), one
        per vertex (its faces name a normal per vertex, ``a//a``), and
        ``groups``: ``[(material name, faces (M, 3))]``, one per material in
        the order first met (``usemtl`` switches the material, so a name met
        again adds to its group). Faces of any other layout (more corners, UV
        corners, a shared normal) raise ``ValueError``, never read as others."""
        points: List[str] = []
        normals: List[str] = []
        groups: Dict[str, List[str]] = {}
        current: Optional[List[str]] = None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("v "):
                    points.append(line[2:])
                elif line.startswith("vn "):
                    normals.append(line[3:])
                elif line.startswith("usemtl "):
                    current = groups.setdefault(line[7:].strip(), [])
                elif line.startswith("f "):
                    if current is None:
                        current = groups.setdefault("cad_default", [])
                    current.append(line[2:])
        out = {
            "points": np.array(" ".join(points).split(), float).reshape(-1, 3),
            "normals": np.array(" ".join(normals).split(), float).reshape(-1, 3),
            "groups": [],
        }
        for name, faces in groups.items():
            if faces:
                text = "".join(faces)
                ids = None
                if _TRIANGLES.fullmatch(text if text.endswith("\n") else text + "\n"):
                    ids = np.array(text.replace("//", " ").split(), int).reshape(-1, 6)
                if ids is None or (ids[:, ::2] != ids[:, 1::2]).any():
                    raise ValueError(
                        f"{path}: its faces of {name!r} are not triangles whose corners name a point and its own "
                        "normal (f a//a b//b c//c), the layout a record's OBJ is read in (CadImport writes it)"
                    )
                out["groups"].append((name, ids[:, ::2] - 1))
        return out

    @staticmethod
    def _read_mtl(path: str) -> Dict[str, Tuple[float, float, float, float]]:
        """``{material name: linear RGBA}`` from a CAD import's MTL (``Kd``, ``d``)."""
        found: Dict[str, List[float]] = {}
        name = None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                words = line.split()
                if not words:
                    continue
                if words[0] == "newmtl":
                    name = line.split(None, 1)[1].strip()  # the whole name, as usemtl's is read
                    found[name] = [0.8, 0.8, 0.8, 1.0]
                elif name and words[0] == "Kd":
                    found[name][:3] = [float(w) for w in words[1:4]]
                elif name and words[0] == "d":
                    found[name][3] = float(words[1])
        return {k: tuple(v) for k, v in found.items()}

    #: *text* as a USD prim name, a function of *text* alone: the package's one
    #: rule, which the look layer's materials are spelled by too.
    _prim_name = staticmethod(UsdLayers._prim_name)

    @staticmethod
    def _claim(name: str, taken: set, what: str) -> str:
        """*name*, added to *taken*; a second claim raises rather than renumbers,
        since a renumbered name would move with the record's order."""
        if name in taken:
            raise ValueError(f"two {what} would be one USD prim, {name!r}: give them distinct ids or names")
        taken.add(name)
        return name

    @staticmethod
    def _placement_key(node: Mapping[str, Any]) -> str:
        """Six hex digits of what a placement is -- its part, its own color and
        where it stands, to 0.001 mm: what tells same-named siblings apart,
        never their order in the file."""
        where = ",".join(f"{round(float(v), 3) + 0.0:.3f}" for v in node["matrix"])
        text = f"{node.get('part') or ''}|{node.get('color') or ''}|{where}"
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:6]

    @staticmethod
    def _new_stage(path: str, root: str, up_axis: str = "y"):
        """A new, empty stage at *path* in the asset's frame, its default prim *root*.
        A layer this session already holds is cleared and reused."""
        from pxr import Sdf, Usd, UsdGeom

        layer = Sdf.Layer.Find(path)
        if layer is not None:
            layer.Clear()
        else:
            if os.path.exists(path):
                os.remove(path)
            layer = Sdf.Layer.CreateNew(path)
        stage = Usd.Stage.Open(layer)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z if up_axis == "z" else UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        layer.defaultPrim = root
        return stage


class UsdAsset(HelpMixin, _UsdAssetInternal):
    """Write a CAD import's record as one layered USD asset (module docstring)."""

    #: The asset's own scopes under its root prim.
    GEO, LOOK, PROTOTYPES = "geo", "mtl", "prototypes"
    #: The asset's own layers beside its interface (``<name>.usda``).
    LAYERS = ("payload", "look", "geo")

    @classmethod
    def write(
        cls, record: str, dst: Optional[str] = None, name: Optional[str] = None, up_axis: str = "y"
    ) -> str:
        """Write the record at *record* (a ``.cad.json``,
        :meth:`CadImport.convert <pythontk.CadImport.convert>`) as a layered USD
        asset, over the interpreter's own ``pxr`` (:class:`UsdLayers`).

        Parameters:
            record: The record's path; its meshes are read beside it.
            dst: The asset's folder; default ``<stem>_usd`` beside the record,
                ``<stem>`` its source file's name without the extension.
            name: The root prim, and the interface layer's file name, made a
                USD identifier; default ``<stem>``. Never one of the asset's
                own layers (``payload``, ``look``, ``geo``).
            up_axis: ``"y"`` (default, glTF's and the scene records' frame) or
                ``"z"`` (SimReady's and Isaac's): the axis the asset's points,
                placements and stage metadata all state as up.

        Returns:
            The interface layer's path: the file a scene references.

        Raises:
            ValueError: The record is not of :attr:`CadRecord.VERSION`, or fails
                its schema; or *name* is one of the asset's own layers.
            FileNotFoundError: A mesh the record names is missing.
        """
        UsdLayers.resolve()
        if up_axis not in ("y", "z"):
            raise ValueError(f"up_axis is 'y' or 'z', not {up_axis!r}")
        with open(record, encoding="utf-8") as fh:
            data = json.load(fh)
        if data.get("version") != CadRecord.VERSION:
            raise ValueError(
                f"{record}: a CadRecord of version {data.get('version')!r}; this writer reads "
                f"version {CadRecord.VERSION}. Convert the CAD file again."
            )
        errors = CadRecord.validate(data).errors
        if errors:
            raise ValueError(f"{record}: not a valid CadRecord: {errors}")
        cls._check_tree(data, record)

        from pxr import Tf

        stem = os.path.splitext(data["source"]["file"])[0]
        root = Tf.MakeValidIdentifier(name or stem)
        if root.lower() in cls.LAYERS:
            raise ValueError(
                f"the asset's name {root!r} is one of its own layers ({', '.join(cls.LAYERS)}): "
                "pass another name="
            )
        folder = os.path.abspath(dst or os.path.join(os.path.dirname(os.path.abspath(record)), f"{stem}_usd"))
        os.makedirs(folder, exist_ok=True)
        source_dir = os.path.dirname(os.path.abspath(record))
        frame = cls._frame(data["source"]["up_axis"], up_axis)

        parts = cls._read_parts(data, source_dir, frame)
        paths = cls._node_paths(data, root)
        cls._write_geo(os.path.join(folder, "geo.usdc"), root, data, parts, paths, frame, up_axis)
        cls._write_look(os.path.join(folder, "look.usda"), root, data, parts, paths, up_axis)
        cls._write_payload(os.path.join(folder, "payload.usda"), root, up_axis)
        interface = os.path.join(folder, f"{root}.usda")
        cls._write_interface(interface, root, data, up_axis)
        return interface

    # ------------------------------------------------------------ the record, read
    @staticmethod
    def _check_tree(data: Dict[str, Any], record: str) -> None:
        """Refuse a record whose nodes name a part it does not hold, or whose
        parents do not form a tree, before anything is written."""
        ids = {p["id"] for p in data["parts"]}
        nodes = data["nodes"]
        for index, node in enumerate(nodes):
            if node["part"] and node["part"] not in ids:
                raise ValueError(f"{record}: node {node['name']!r} places a part the record does not hold, {node['part']!r}")
            seen, parent = {index}, node["parent"]
            while parent is not None:
                if not 0 <= parent < len(nodes) or parent in seen:
                    raise ValueError(f"{record}: node {node['name']!r} has no root above it (its parents loop or run out)")
                seen.add(parent)
                parent = nodes[parent]["parent"]

    @staticmethod
    def _frame(source_up: str, up_axis: str = "y") -> np.ndarray:
        """The 3 x 3 linear map from the record's frame (mm, its axes) to the asset's."""
        onto_y = _UP_TO_Y[source_up]
        return 0.001 * (_Y_TO_Z @ onto_y if up_axis == "z" else onto_y)

    @classmethod
    def _node_paths(cls, data: Dict[str, Any], root: str) -> Dict[int, str]:
        """Each node's prim path under the ``geo`` scope, by its index: its name
        (:meth:`_prim_name`), and where siblings share one, that name and what
        each is (:meth:`_placement_key`: part, color, placement). Reordering
        the file moves no path; adding or removing one of several same-named
        siblings moves none of the others (a lone one keeps the plain name, so
        a second arriving renames it). Siblings alike in all of that are
        numbered: they are one thing twice."""
        nodes = data["nodes"]
        children: Dict[Any, List[int]] = {}
        for index, node in enumerate(nodes):
            children.setdefault(node["parent"], []).append(index)
        paths: Dict[int, str] = {}
        pending = [(None, f"/{root}/{cls.GEO}")]
        while pending:
            parent, parent_path = pending.pop()
            by_name: Dict[str, List[int]] = {}
            for index in children.get(parent, []):
                by_name.setdefault(cls._prim_name(nodes[index]["name"]), []).append(index)
            taken: set = set()
            for name, members in by_name.items():
                seen: Dict[str, int] = {}
                for index in members:
                    key = name
                    if len(members) > 1:
                        key = f"{name}_{cls._placement_key(nodes[index])}"
                        count = seen.get(key, 0)
                        seen[key] = count + 1
                        key = key if not count else f"{key}_{count}"
                    paths[index] = f"{parent_path}/{cls._claim(key, taken, 'placements')}"
                    pending.append((index, paths[index]))
        return paths

    @classmethod
    def _read_parts(cls, data: Dict[str, Any], source_dir: str, frame: np.ndarray) -> Dict[str, Dict[str, Any]]:
        """Per part id: its prim name, its own color's material, and its levels --
        each ``{"name", "points", "normals", "groups", "colors"}`` in the asset's
        frame -- the finest chord first."""
        rotation = frame / np.linalg.norm(frame[0])
        chord = {p["name"]: p["chord"] for p in data["profiles"]}
        taken: set = set()
        prototypes: set = set()
        parts: Dict[str, Dict[str, Any]] = {}
        for part in data["parts"]:
            prim = cls._claim(cls._prim_name(part["id"]), taken, "parts")
            # The profile's chord orders the levels: a mesh made again tighter to
            # stay within budget keeps its profile's place.
            meshes = sorted(part.get("meshes") or [], key=lambda m: (chord.get(m["profile"], m["chord"]), m["chord"]))
            levels = []
            for mesh in meshes:
                path = os.path.join(source_dir, mesh["path"])
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"the record names a mesh that is missing: {path}")
                obj = cls._read_obj(path)
                if not obj["groups"]:
                    continue  # no face: no level, and the next takes its number
                mtl = os.path.splitext(path)[0] + ".mtl"
                levels.append(
                    {
                        "points": obj["points"] @ frame.T,
                        "normals": obj["normals"] @ rotation.T,
                        "groups": obj["groups"],
                        "colors": cls._read_mtl(mtl) if os.path.isfile(mtl) else {},
                    }
                )
            for index, level in enumerate(levels):
                level["name"] = LodChain.level_name(prim, index) if len(levels) > 1 else None
                level["proto"] = cls._claim(level["name"] or prim, prototypes, "tessellations")
            # The zone of the part's own color, by the color its meshes state
            # (any backend's names), else the import's name for "no color".
            own = next(
                (
                    name
                    for level in levels[:1]
                    for name, rgba in level["colors"].items()
                    if part.get("color") and all(abs(a - b) < 1e-4 for a, b in zip(rgba, part["color"]))
                ),
                CadImport.material_name(part.get("color")),
            )
            parts[part["id"]] = {
                "prim": prim,
                "facts": {
                    k: part[k]
                    for k in ("id", "part_number", "revision", "fingerprint")
                    if part.get(k) not in (None, "")
                },
                "own": own,
                "levels": levels,
            }
        return parts

    # ------------------------------------------------------------ the layers, written
    @classmethod
    def _write_geo(
        cls,
        path: str,
        root: str,
        data: Dict[str, Any],
        parts: Dict[str, Dict[str, Any]],
        paths: Dict[int, str],
        frame: np.ndarray,
        up_axis: str = "y",
    ) -> None:
        from pxr import Gf, Kind, Sdf, Usd, UsdGeom, Vt

        stage = cls._new_stage(path, root, up_axis)
        UsdGeom.Xform.Define(stage, f"/{root}")
        holder = f"/{root}/{cls.PROTOTYPES}"
        stage.OverridePrim(holder)

        def bind(at: str, zone: str) -> None:
            """Bind the prim at *at* (defined here, or an over) to *zone*'s material."""
            from pxr import UsdShade

            prim = stage.GetPrimAtPath(at) or stage.OverridePrim(at)
            UsdShade.MaterialBindingAPI.Apply(prim)
            prim.CreateRelationship(UsdShade.Tokens.materialBinding, False).SetTargets(
                [Sdf.Path(f"/{root}/{cls.LOOK}/{cls._prim_name(zone)}")]
            )

        def subsets(mesh: str, level: Dict[str, Any]):
            """``(subset path, zone)`` per zone of a level of several, its *mesh*'s."""
            return [(f"{mesh}/{cls._prim_name(name)}", name) for name, _ in level["groups"]]

        for part in parts.values():
            for level in part["levels"]:
                mesh = UsdGeom.Mesh.Define(stage, f"{holder}/{level['proto']}/mesh")
                faces = np.concatenate([ids for _, ids in level["groups"]])
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(level["points"].astype(np.float32)))
                mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(faces)))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces.reshape(-1).tolist()))
                mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(level["normals"].astype(np.float32)))
                mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
                mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                low, high = level["points"].min(axis=0), level["points"].max(axis=0)
                mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*low.tolist()), Gf.Vec3f(*high.tolist())]))
                if len(level["groups"]) > 1:
                    start = 0
                    for material, ids in level["groups"]:
                        UsdGeom.Subset.CreateGeomSubset(
                            mesh, cls._prim_name(material), UsdGeom.Tokens.face,
                            Vt.IntArray(list(range(start, start + len(ids)))), "materialBind",
                        )
                        start += len(ids)
                    UsdGeom.Subset.SetFamilyType(mesh, "materialBind", UsdGeom.Tokens.partition)
                    for at, zone in subsets(f"{holder}/{level['proto']}/mesh", level):
                        bind(at, zone)

        def instance(at: str, level: Dict[str, Any], own: Optional[str], part_zone: str) -> None:
            """Place *level* at *at*. USD shares an instance's prototype between
            every reference to the asset, so a binding inside it would bind them
            all to one reference's zones: a level of one zone is bound here, on
            the instance, and instanced; one of several zones binds its faces
            inside it and is not instanced. A placement of its own color (*own*)
            is not instanced: its faces of the part's zone (*part_zone*) take it."""
            prim = UsdGeom.Xform.Define(stage, at).GetPrim()
            prim.GetReferences().AddInternalReference(f"{holder}/{level['proto']}")
            single = len(level["groups"]) == 1
            prim.SetInstanceable(single and not own)
            if single:
                zone = level["groups"][0][0]
                bind(at, own if own and zone == part_zone else zone)
                return
            for subset, zone in subsets(f"{at}/mesh", level):
                if own and zone == part_zone:
                    bind(subset, own)

        convert = np.eye(4)
        convert[:3, :3] = frame
        inverse = np.linalg.inv(convert)
        UsdGeom.Xform.Define(stage, f"/{root}/{cls.GEO}")
        for index, node in enumerate(data["nodes"]):
            xform = UsdGeom.Xform.Define(stage, paths[index])
            local = convert @ np.array(node["matrix"], float).reshape(4, 4) @ inverse
            xform.AddTransformOp().Set(Gf.Matrix4d(local.T.tolist()))  # USD's rows are column vectors' columns
            part = parts[node["part"]] if node["part"] else None
            # Standards first: the record's name is USD's displayName (a prim
            # name is only a USD spelling of it), and a placed part is kind
            # subcomponent, USD's kind for a meaningful part of a component.
            # USD states no part number or fingerprint, so those ride custom
            # data `cad`, for a reader that matches revisions.
            prim = xform.GetPrim()
            prim.SetDisplayName(str(node["name"]))
            if part:
                Usd.ModelAPI(prim).SetKind(Kind.Tokens.subcomponent)
                prim.SetCustomDataByKey(
                    "cad", {("part" if k == "id" else k): v for k, v in part["facts"].items()}
                )
            if not part or not part["levels"]:
                continue
            group = f"{paths[index]}/{part['prim']}"
            # A placement's own color: its faces of the part's color take that
            # color's zone (the placement is not instanced, so they are its own).
            own = CadImport.material_name(node["color"]) if node.get("color") else None
            if len(part["levels"]) == 1:
                instance(group, part["levels"][0], own, part["own"])
                continue
            prim = UsdGeom.Xform.Define(stage, group).GetPrim()
            variants = prim.GetVariantSets().AddVariantSet(LodChain.USD_VARIANT_SET)
            for number, level in enumerate(part["levels"]):
                variants.AddVariant(f"LOD{number}")
                variants.SetVariantSelection(f"LOD{number}")
                with variants.GetVariantEditContext():
                    instance(f"{group}/{level['name']}", level, own, part["own"])
            variants.SetVariantSelection("LOD0")  # what a reader without LOD support composes
        # Abstract: referenced, never drawn (Define made it a def).
        stage.GetRootLayer().GetPrimAtPath(holder).specifier = Sdf.SpecifierClass
        stage.GetRootLayer().Save()

    @classmethod
    def _write_look(
        cls,
        path: str,
        root: str,
        data: Dict[str, Any],
        parts: Dict[str, Dict[str, Any]],
        paths: Dict[int, str],
        up_axis: str = "y",
    ) -> None:
        from pxr import Sdf

        stage = cls._new_stage(path, root, up_axis)
        scope = f"/{root}/{cls.LOOK}"
        # Every zone the geometry binds -- one per color the asset wears -- as
        # glTF materials (a CAD color is a dull dielectric: metal 0, roughness
        # 0.5), written by the one USD writer. The look addresses no geometry.
        colors: Dict[str, Sequence[float]] = {}
        for part in parts.values():
            for level in part["levels"]:
                for name, _ in level["groups"]:
                    colors.setdefault(name, level["colors"].get(name, (0.8, 0.8, 0.8, 1.0)))
        for node in data["nodes"]:
            if node["part"] and node.get("color"):
                colors.setdefault(CadImport.material_name(node["color"]), node["color"])
        # A zone is any backend's material name: the writer spells its prim by
        # the rule the geometry binds by (:meth:`_prim_name`), its own spelling
        # the material's displayName, as a placement's is.
        document = {
            "materials": [
                dict(
                    {"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(rgba), "metallicFactor": 0.0, "roughnessFactor": 0.5}},
                    **({"alphaMode": "BLEND"} if rgba[3] < 1.0 else {}),
                )
                for name, rgba in colors.items()
            ]
        }
        UsdMaterials.author(stage, document, scope, ("st",))
        # The root is the geometry layer's: this one only adds opinions over it
        # (defining the scope made it a def).
        stage.GetRootLayer().GetPrimAtPath(f"/{root}").specifier = Sdf.SpecifierOver
        stage.GetRootLayer().Save()

    @classmethod
    def _write_payload(cls, path: str, root: str, up_axis: str = "y") -> None:
        stage = cls._new_stage(path, root, up_axis)
        stage.GetRootLayer().subLayerPaths[:] = ["./look.usda", "./geo.usdc"]
        stage.GetRootLayer().Save()

    @classmethod
    def _write_interface(cls, path: str, root: str, data: Dict[str, Any], up_axis: str = "y") -> None:
        from pxr import Kind, Sdf, Usd, UsdGeom

        stage = cls._new_stage(path, root, up_axis)
        source = data["source"]
        # Which revision of which file this asset was made from: what a reader
        # compares to tell a stale asset from a current one.
        stage.GetRootLayer().customLayerData = {
            "cad": {"source": source["file"], "sha256": source["sha256"], "record": int(data["version"])}
        }
        prim = UsdGeom.Xform.Define(stage, f"/{root}").GetPrim()
        Usd.ModelAPI(prim).SetKind(Kind.Tokens.component)
        Usd.ModelAPI(prim).SetAssetInfo({"name": root, "identifier": Sdf.AssetPath(f"./{root}.usda")})
        prim.GetPayloads().AddPayload("./payload.usda")
        stage.GetRootLayer().Save()

# !/usr/bin/python
# coding=utf-8
"""A texture bake another app makes: what it is sent, and its maps put back on the scene.

:class:`MapBakeTool` is the host's side of such a bake, a :class:`~pythontk.ScriptTool`:
a bridge lists it in its table of tools, and any script of that bridge, a person's own
too, asks for it in its header (``# Tool: bake``). It sends the meshes baked onto (the
targets), those baked from (the sources) in a file of their own, and the manifest of
their materials; then it makes a material of each texture set that comes back, for the
meshes that wore its source. The bridge exports and runs as it does for any script, and
the scene answers through a :class:`MapBakeHost`::

    class MyBake(MapBakeTool):
        HOST = MyMapBakeHost()
        APP = "the baker"

    class MyBridge(ptk.HandoffBridge):
        TOOLS = {"bake": MyBake}

The bridge gives it the steps of its own payload: ``model_payload(objects, request)`` (the
:class:`~pythontk.Payload` of the model written, ``None`` for a failure it has said),
``_export_model(path, objects, request)``, ``material_manifest(objects)`` and
``write_manifest(payload, manifest)``.
"""

import os
import traceback
from collections import Counter
from contextlib import nullcontext
from typing import (
    Any,
    Callable,
    ClassVar,
    ContextManager,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Tuple,
    runtime_checkable,
)

from pythontk.core_utils.engines.textures.map_factory import MapFactory
from pythontk.file_utils._file_utils import FileUtils
from pythontk.str_utils._str_utils import StrUtils

__all__ = ["MapBakeHost", "PureMapBakeHost", "MapBakeTool"]


@runtime_checkable
class MapBakeHost(Protocol):
    """What a bake asks of the open scene. An object is whatever the host's own code takes
    for one, and *log* the bridge's logger, whose lines a person reads."""

    #: What the sources are counted as in the log.
    SOURCES: str
    #: What a person does with maps that could not be copied to their folder.
    KEEP: str
    #: The tool that moves maps from one UV layout to another on the same surface.
    REMAP: str

    def split(self, objects: Sequence[Any], params: Mapping[str, Any], log: Any) -> Tuple[List[Any], List[Any]]:
        """``(targets, sources)`` of what is sent. No targets where only sources are left;
        no sources where the scene names none, and names tell the two apart."""

    def source_path(self, path: str) -> str:
        """Where the sources of the model at *path* are written, beside it."""

    def exporting(self, sources: Sequence[Any]) -> ContextManager[Any]:
        """The scene as an export of all of *sources* needs it, hidden ones too, and as it
        was once done."""

    def meshes(self, objects: Sequence[Any]) -> List[Tuple[Any, List[str]]]:
        """Each mesh the model of *objects* holds, with its name and then its parents',
        up to the root."""

    def worn(self, objects: Sequence[Any]) -> Dict[str, List[str]]:
        """``{material: the meshes among *objects* that wear it}``, by names that outlast
        the wait for the other app."""

    def standoffs(self, sources: Sequence[Any], targets: Sequence[Any]) -> Tuple[Dict[str, float], Optional[float]]:
        """How far each source's furthest point is from the targets' surface, by the mesh's
        own name, and the diagonal of the targets' bounding box (``None``: not known)."""

    def texture_dir(self) -> str:
        """The project folder the maps go to, ``""`` without a project."""

    def wearers(self, names: Sequence[str]) -> List[Any]:
        """The meshes of *names* (:meth:`worn`) that are still in the scene."""

    def dress(
        self, material: str, name: str, maps: List[str], wearers: List[Any], packing: Dict[str, bool], log: Any
    ) -> Optional[str]:
        """Make the material *name* of *maps* and give it to *wearers* where they wear
        *material*, in place of the one an earlier bake left under that name.

        Parameters:
            material: The material the maps were baked for.
            name: What the new one is called.
            maps: Its texture files.
            wearers: The meshes that wore *material* when it was sent.
            packing: The texture layout to pack the maps into, as the host's shader
                builder takes it (:attr:`MapBakeTool.PACKING_FLAGS`).
            log: Told what is made and what it replaces.

        Returns:
            What the new material is called in the scene, ``None`` for a failure said."""


class PureMapBakeHost:
    """A :class:`MapBakeHost` with no scene behind it: everything sent is a target,
    nothing is measured, and what comes back is left on disk."""

    SOURCES = "object(s)"
    KEEP = "copy them somewhere durable"
    REMAP = "a texture transfer"

    def split(self, objects: Sequence[Any], params: Mapping[str, Any], log: Any) -> Tuple[List[Any], List[Any]]:
        return list(objects), []

    def source_path(self, path: str) -> str:
        return "_source".join(os.path.splitext(path))

    def exporting(self, sources: Sequence[Any]) -> ContextManager[Any]:
        return nullcontext()

    def meshes(self, objects: Sequence[Any]) -> List[Tuple[Any, List[str]]]:
        return []

    def worn(self, objects: Sequence[Any]) -> Dict[str, List[str]]:
        return {}

    def standoffs(self, sources: Sequence[Any], targets: Sequence[Any]) -> Tuple[Dict[str, float], Optional[float]]:
        return {}, None

    def texture_dir(self) -> str:
        return ""

    def wearers(self, names: Sequence[str]) -> List[Any]:
        return []

    def dress(
        self, material: str, name: str, maps: List[str], wearers: List[Any], packing: Dict[str, bool], log: Any
    ) -> Optional[str]:
        return None


class _MapBakeInternal:
    """What a bake is worked out with, short of a scene."""

    #: Packed map type -> its :class:`~pythontk.MapFactory` unpacker and the arguments
    #: that make its parts what a baker's slots read (a smoothness turned to roughness).
    _UNPACKERS: Dict[str, Tuple[str, Dict[str, Any]]] = {
        "ORM": ("unpack_orm_texture", {}),
        "MRAO": ("unpack_mrao_texture", {}),
        "MSAO": ("unpack_msao_texture", {"invert_smoothness": True, "smoothness_suffix": "_Roughness"}),
        "Metallic_Smoothness": (
            "unpack_metallic_smoothness",
            {"invert_smoothness": True, "smoothness_suffix": "_Roughness"},
        ),
        "Albedo_Transparency": ("unpack_albedo_transparency", {}),
    }

    #: Manifest slot -> the map types (lowercased) that fill it.
    _SLOT_ACCEPTS: Dict[str, Tuple[str, ...]] = {
        "baseColor": ("base_color", "basecolor", "albedo", "diffuse"),
        "metallic": ("metallic", "metalness"),
        "roughness": ("roughness",),
        "ambientOcclusion": ("ambient_occlusion", "ao", "mixed_ao"),
        "opacity": ("opacity", "alpha", "transparency"),
    }

    def _split_packed(self, manifest: Dict[str, Any], folder: str) -> Dict[str, str]:
        """Point each slot of *manifest* that reads a packed map at the part it means.

        A material reads one channel of a packed map; a baker's slot samples a whole
        image, so the packed file itself would feed it the wrong data. Each packed map is
        split once, into a folder of its own in *folder*. One that will not split stays
        as it is, warned: a packed file in the slot still beats an empty one.

        Returns:
            ``{material: the packed type its slots read}``: the layout its baked maps are
            packed into again (:meth:`_assign`).
        """
        parts: Dict[str, Dict[str, str]] = {}
        packing: Dict[str, str] = {}
        pointed = 0
        for material, slots in (manifest.get("materials") or {}).items():
            for slot, path in list(slots.items()):
                accepts = self._SLOT_ACCEPTS.get(slot)
                if not accepts or not path:
                    continue
                try:
                    packed = MapFactory.resolve_map_type(path)
                except Exception:  # noqa: BLE001 - a name that reads as no map is not one
                    continue
                if packed not in self._UNPACKERS:
                    continue
                packing.setdefault(material, packed)
                if path not in parts:
                    # A folder each: two sources of one file name are two maps.
                    own = os.path.join(folder, str(len(parts)))
                    os.makedirs(own, exist_ok=True)
                    parts[path] = self._unpacked(path, packed, own)
                part = next((file for file, kind in parts[path].items() if kind in accepts), None)
                if part:
                    slots[slot] = part.replace("\\", "/")
                    pointed += 1
        if pointed:
            self.logger.info(
                f"Unpacked packed maps: {pointed} material slot(s) now point at single-channel components."
            )
        return packing

    def _unpacked(self, path: str, packed: str, folder: str) -> Dict[str, str]:
        """The parts of the *packed* map at *path*, written to *folder*: ``{file: its map
        type, lowercased}``; none, said, where it will not split."""
        unpacker, options = self._UNPACKERS[packed]
        try:
            made = getattr(MapFactory, unpacker)(path, output_dir=folder, save=True, **options)
        except Exception as error:  # noqa: BLE001 - an image library raises what it likes
            self.logger.warning(f"Could not unpack {packed} map {os.path.basename(path)}: {error}")
            return {}
        files = [str(file) for file in made or () if file and os.path.isfile(str(file))]
        try:
            # Read together, as the one set they are: a set named for a lobe
            # (`Hero_Coat`) keeps its roughness a roughness.
            kinds = MapFactory.resolve_map_types(files)
        except Exception:  # noqa: BLE001
            kinds = {}
        return {file: (kinds.get(file) or "").lower() for file in files}

    def _send_sources(self, sources: Sequence[Any], payload: Any, request: Any) -> bool:
        """Write *sources* beside the model of *payload*; ``False`` for a failure, said."""
        path = self.HOST.source_path(payload.primary)

        def export() -> None:
            with self.HOST.exporting(sources):
                self.bridge._export_model(path, sources, request)

        payload.extras["source_model"] = path
        return self.bridge._write_model("bake source", path, export, f"{len(sources)} {self.HOST.SOURCES}")

    def _paired(self, objects: Sequence[Any], asked: Mapping[str, Any], payload: Any) -> Tuple[List[Any], List[Any]]:
        """``(sources, targets)`` of a bake sent as one file, told apart by name
        (:meth:`MapBakeTool.pairs`) and written beside the model for the script, whose app
        may drop the parents a name was read from."""
        meshes = self.HOST.meshes(objects)
        sides = self.pairs(
            [names for _, names in meshes],
            asked.get("HIGH_SUFFIX") or "",
            asked.get("LOW_SUFFIX") or "",
            include_children=bool(asked.get("SUFFIX_INCLUDE_CHILDREN", True)),
            log=self.logger.warning,
        )
        if sides:
            what = f"Bake-pairs sidecar ({len(sides)} mesh(es) pre-classified)"
            self.bridge._add_sidecar(payload, "pairs", ".bake_pairs.json", what, sides)
        return tuple([mesh for mesh, names in meshes if sides.get(names[0]) == side] for side in ("source", "target"))

    def _cage(self, sources: Sequence[Any], targets: Sequence[Any]) -> Dict[str, Any]:
        """The auto cage's two settings, ``CAGE_STANDOFFS`` and ``CAGE_HOST_DIAGONAL``;
        neither where there is nothing to measure, and the script then estimates.

        A cage has to reach the source's furthest point. Only a closest-point query says
        how far that is: a source off an interior surface (a light under a ceiling) lies
        inside the target's bounding box, so any estimate from boxes reads zero for it.
        The baking app has no such query, so it is made here. The diagonal, measured of
        the same target on both sides, is what turns these distances into its units.
        """
        if not (sources and targets):
            return {}
        try:
            standoffs, diagonal = self.HOST.standoffs(sources, targets)
        except Exception as error:  # noqa: BLE001 - the bake goes on without it
            self.logger.warning(
                f"Could not measure the bake cage ({error}); {self.APP} will estimate "
                "it from the imported bounds instead."
            )
            return {}
        if not standoffs or diagonal is None:
            return {}
        furthest, reach = max(standoffs.items(), key=lambda item: item[1])
        self.logger.info(
            f"Cage measured over {len(standoffs)} source mesh(es): the furthest "
            f"stands {reach:.4g} off the bake target ({furthest})."
        )
        if reach <= diagonal * self.COINCIDENT_FRACTION:
            # The same surface twice (a new UV layout, materials merged), not detail over
            # a target: where the mesh touches itself a ray meets the neighbor first,
            # whatever the cage.
            self.logger.warning(
                "Bake source and target are COINCIDENT (furthest source point "
                f"{reach:.4g} off the target, {len(standoffs)} mesh(es)). "
                "A ray-cast bake bleeds wherever the mesh touches itself and "
                "no cage offset can prevent it; for a UV re-layout use "
                f"UV > Transfer Textures ({self.HOST.REMAP}) instead."
            )
        return {"CAGE_STANDOFFS": standoffs, "CAGE_HOST_DIAGONAL": diagonal}

    def _assign(
        self,
        maps: Iterable[str],
        worn: Mapping[str, Sequence[str]],
        strip_prefix: str = "",
        source_packing: Optional[Mapping[str, str]] = None,
        texture_dir: str = "",
        aliases: Optional[Mapping[str, str]] = None,
    ) -> Dict[str, str]:
        """A material of each texture set among *maps*, on the meshes that wore its source.

        Parameters:
            maps: The files the bake brought back.
            worn: ``{material: meshes}`` as it was sent (:meth:`MapBakeHost.worn`).
            strip_prefix: What every file's name starts with that is no material's.
            source_packing: The layout each material's maps are packed into again
                (:meth:`_split_packed`). A material with none of its own (a new one, for
                the only set) takes the commonest.
            texture_dir: The folder the maps were to land in. One elsewhere is a copy that
                could not be verified, still in a scratch folder that is swept later: it
                is wired, and said.
            aliases: The name each material's files carry (:meth:`texture_set_aliases`).

        Returns:
            ``{source material: the material made}``.
        """
        maps = [str(path).replace("\\", "/") for path in maps]
        sets = self._grouped(
            maps, list(worn), strip_prefix=strip_prefix, aliases=aliases, log=self.logger.warning
        )
        if not sets:
            self.logger.warning(
                "No baked maps could be matched to source materials; skipping material assignment."
            )
            return {}
        source_packing = source_packing or {}
        # As common as each other: by name, so the same bake packs the same way twice.
        counts = Counter(source_packing.values())
        commonest = min(counts, key=lambda layout: (-counts[layout], str(layout)), default=None)
        made: Dict[str, str] = {}
        for material, files in sets.items():
            wearers = self.HOST.wearers(worn.get(material) or [])
            if not wearers:
                self.logger.warning(
                    f"Baked set '{material}': no surviving target meshes; maps left on disk unassigned."
                )
                continue
            stranded = [
                file
                for file in files
                if texture_dir and not FileUtils.is_under(os.path.abspath(file), os.path.abspath(texture_dir))
            ]
            if stranded:
                self.logger.warning(
                    f"Baked set '{material}': {len(stranded)} map(s) are being wired from the bake "
                    f"scratch folder, not '{texture_dir}' -- their copy could not be verified. That "
                    f"folder is swept on a later bake; {self.HOST.KEEP}:\n  " + "\n  ".join(stranded)
                )
            name = self.baked_material_name(material)
            # On a re-bake the material is the last bake's; the layout was recorded
            # against either name.
            packed = source_packing.get(material) or source_packing.get(self.source_material_name(material)) or commonest
            packing = self.PACKING_FLAGS.get(packed or "", {})
            if packing:
                self.logger.info(
                    f"Restoring source texture template '{packed}' for '{name}' (baked components repack on wire)."
                )
            dressed = self.HOST.dress(material, name, files, wearers, packing, self.logger)
            if dressed:
                made[material] = dressed
        return made

    @staticmethod
    def _grouped(
        maps: Sequence[str],
        materials: Sequence[str],
        strip_prefix: str = "",
        aliases: Optional[Mapping[str, str]] = None,
        log: Optional[Callable[..., None]] = None,
    ) -> Dict[str, List[str]]:
        """``{material: its files among *maps*}``, by the material's name in the file's.

        The longest name wins, so ``mat`` never takes ``mat_metal``'s files. The only
        material takes them all: a bake of one set names none.

        Parameters:
            maps: The files.
            materials: The materials baked.
            strip_prefix: Taken off each file's name first, so a scene named like a
                material does not match it.
            aliases: The name a material's files carry, where it is not its own.
            log: Told the files that match no material, which nothing will wear.
        """
        if not maps:
            return {}
        if len(materials) == 1:
            return {materials[0]: list(maps)}
        aliases = aliases or {}
        filed = sorted(((aliases.get(m, m).lower(), m) for m in materials), key=lambda row: len(row[0]), reverse=True)
        prefix = strip_prefix.lower()
        sets: Dict[str, List[str]] = {}
        unmatched: List[str] = []
        for path in maps:
            stem = os.path.splitext(os.path.basename(path))[0].lower()
            if prefix and stem.startswith(prefix):
                stem = stem[len(prefix) :]
            material = next((m for token, m in filed if token in stem), None)
            (unmatched if material is None else sets.setdefault(material, [])).append(path)
        if unmatched and log:
            log(
                "Baked outputs with no matching material name: %s",
                ", ".join(os.path.basename(path) for path in unmatched),
            )
        return sets


class MapBakeTool(_MapBakeInternal):
    """The host's side of a texture bake another app makes (see the module).

    Reads these settings of the script's: ``HIGH_SUFFIX``, ``LOW_SUFFIX`` and
    ``SUFFIX_INCLUDE_CHILDREN`` (sources and targets told apart by name, where the scene
    names no sources), ``AUTO_CAGE`` and ``ASSIGN_MATERIAL``; fills ``CAGE_STANDOFFS`` and
    ``CAGE_HOST_DIAGONAL``. What it notes for the way back it keeps on the request:
    ``source_packing``, ``bake_assignments``, ``texture_set_aliases``, and ``texture_dir``
    where the caller names none.
    """

    #: The name a script asks for it by.
    NAME: str = "bake"
    #: Who answers for the scene.
    HOST: ClassVar[MapBakeHost] = PureMapBakeHost()
    #: The app that bakes, as the log calls it.
    APP: str = "the baker"
    #: Marks a material made of a bake.
    BAKED_SUFFIX: str = "_BAKED"
    #: The furthest a source may stand off its target, as a part of the target's
    #: diagonal, and still be the same surface.
    COINCIDENT_FRACTION: float = 1e-4
    #: Packed map type -> what the hosts' shader builders are told to pack it again. A type
    #: without a row is wired as its separate maps.
    PACKING_FLAGS: Dict[str, Dict[str, bool]] = {
        "MSAO": {"mask_map": True},
        "ORM": {"orm_map": True},
        "Metallic_Smoothness": {"metallic_smoothness": True},
        "Albedo_Transparency": {"albedo_transparency": True},
    }

    def __init__(self, bridge: Any):
        self.bridge = bridge
        self.logger = bridge.logger

    # ------------------------------------------------------------------ the tool
    def produce(self, objects: List[Any], request: Any) -> Optional[Any]:
        """The targets' model, the sources' beside it and the manifest of both, with what
        the script needs to pair them; ``None`` where there is nothing to bake onto or a
        file could not be written, said."""
        targets, sources = self.HOST.split(objects, request.params, self.logger)
        if sources and not targets:
            self.logger.error(
                "The export scope resolved to Bake Source set members only "
                "-- there is no bake target. Select the target "
                "geometry (the source set rides along automatically)."
            )
            return None
        payload = self.bridge.model_payload(targets, request)
        if payload is None:
            return None
        if sources:
            if not self._send_sources(sources, payload, request):
                return None
        # The sources' materials are what the transferred maps are sampled from.
        manifest = self.bridge.material_manifest([*targets, *sources])
        # The run's scratch, never the hand-off or the texture folder: these are the
        # bake's input, and no project keeps them.
        name = StrUtils.sanitize(request.get("output_name"), preserve_case=True)
        request.extras["source_packing"] = self._split_packed(
            manifest, self.bridge._scratch_dir(request, f"{name}_staging")
        )
        self.bridge.write_manifest(payload, manifest)

        worn = self.HOST.worn(targets)
        request.extras["bake_assignments"] = worn
        # Worked out once: the files are named by it and matched by it.
        request.extras["texture_set_aliases"] = self.texture_set_aliases(worn, log=self.logger.warning)
        if not request.get("texture_dir"):
            request.extras["texture_dir"] = self.HOST.texture_dir()

        asked = self.bridge.merge_params(request.params)
        if not sources:
            sources, targets = self._paired(targets, asked, payload)
        if asked.get("AUTO_CAGE"):  # a typed offset reads neither, and measuring takes time
            request.params.update(self._cage(sources, targets))
        return payload

    def land(self, result: Dict[str, Any], objects: List[Any], payload: Any, request: Any) -> Optional[Dict[str, Any]]:
        """The maps that came back made into materials on the targets (``ASSIGN_MATERIAL``,
        on unless it is turned off), added to *result* as ``materials``. A failure here is
        said and the result stands: the bake itself is done."""
        if result.get("outputs") and request.params.get("ASSIGN_MATERIAL", True):
            try:
                made = self._assign(
                    result["outputs"],
                    request.get("bake_assignments") or {},
                    strip_prefix=request.get("output_name") or "",
                    source_packing=request.get("source_packing"),
                    texture_dir=result.get("texture_dir") or "",
                    aliases=request.get("texture_set_aliases"),
                )
                if made:
                    result["materials"] = made
            except Exception:  # noqa: BLE001 - the maps are on disk whatever the scene does
                self.logger.error("Baked-material assignment failed:\n" + traceback.format_exc())
        return result

    # ------------------------------------------------------------------ names
    @classmethod
    def source_material_name(cls, name: str) -> str:
        """The material *name* was baked from: itself, sanitized, without the
        :attr:`BAKED_SUFFIX` of any bake. Its map files carry this name, whether it is
        baked the first time or the fifth."""
        name = StrUtils.sanitize(str(name), preserve_case=True)
        while name.endswith(cls.BAKED_SUFFIX):
            name = name[: -len(cls.BAKED_SUFFIX)]
        return name

    @classmethod
    def baked_material_name(cls, name: str) -> str:
        """What the material made of *name*'s bake is called, the same on every bake."""
        return f"{cls.source_material_name(name)}{cls.BAKED_SUFFIX}"

    @classmethod
    def texture_set_aliases(cls, materials: Iterable[str], log: Optional[Callable[..., None]] = None) -> Dict[str, str]:
        """``{material: the name its map files carry}``, for each whose files are not
        named after it.

        A baker names its files after the material it baked, which on a re-bake is the last
        bake's: filed under the source's name (:meth:`source_material_name`) they replace
        that bake's files, where a second set would be left beside them. Two materials
        that would share a name (``M`` and ``M_BAKED``, in a partial re-bake) would lose a
        set, so the second keeps its own, and *log* is told.

        Parameters:
            materials: The materials baked.
            log: A ``warning(message, *args)``.
        """
        taken = {str(material) for material in materials}
        aliases: Dict[str, str] = {}
        collided: List[Tuple[str, str]] = []
        for material in map(str, materials):
            source = cls.source_material_name(material)
            if source == material:
                continue
            if source in taken:
                collided.append((material, source))
                continue
            aliases[material] = source
            taken.add(source)
        if collided and log:
            log(
                "Map filenames would collide in this bake (%s), so %s keeps "
                "its suffixed map names -- rename the material if you want the "
                "clean name back.",
                "; ".join(f"'{material}' would file under '{source}', already taken" for material, source in collided),
                "each" if len(collided) > 1 else "it",
            )
        return aliases

    @staticmethod
    def pairs(
        meshes: Iterable[Sequence[str]],
        high_suffix: str,
        low_suffix: str,
        include_children: bool = True,
        log: Optional[Callable[..., None]] = None,
    ) -> Dict[str, str]:
        """``{mesh: "source" or "target"}``, by the ending of its name or of the nearest
        parent's that has one; a mesh with neither is left out.

        Parameters:
            meshes: Each mesh's name, then its parents' up to the root.
            high_suffix: What a source's name ends with; ``""`` for none.
            low_suffix: What a target's name ends with; ``""`` for none.
            include_children: Whether a parent's name counts for what is under it.
            log: A ``warning(message, *args)``, told the names found on both sides, which
                are left out: a name alone cannot tell those apart.
        """
        found: Dict[str, str] = {}
        both = set()
        for names in meshes:
            for name in names if include_children else names[:1]:
                if high_suffix and name.endswith(high_suffix):
                    side = "source"
                elif low_suffix and name.endswith(low_suffix):
                    side = "target"
                else:
                    continue
                if found.setdefault(names[0], side) != side:
                    both.add(names[0])
                break
        if both and log:
            log(
                "Bake-pairs sidecar: %d mesh name(s) appear on BOTH the source "
                "and target side and were dropped (%s). Name-based pairing "
                "cannot disambiguate them -- define the Bake Source set in the "
                "panel's Bake Source row instead.",
                len(both),
                ", ".join(sorted(both)[:8]),
            )
        return {name: side for name, side in found.items() if name not in both}

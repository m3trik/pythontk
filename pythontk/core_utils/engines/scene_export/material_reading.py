# !/usr/bin/python
# coding=utf-8
"""A material as its reader states it: :class:`MaterialReading`.

A reader of a host's shading network returns a READING: the material's name,
its shading family, its values in that family's vocabulary, and each image by
the logical channel it drives -- with how the image reaches the channel, where
the graph says more than "all of it". It is what
:meth:`MaterialFamilies.statement` reduces to glTF's model for a delivery, and,
with what binds it to a scene (the objects that wear it, the carrier's name for
it, the source shader's type, what the reader could not place, the images no
map states), the entry a hand-off's manifest holds for a material
(:meth:`MaterialReading.entry`). One shape, declared here, so a delivery and a
hand-off describe one material in one vocabulary; a receiver asks
:meth:`MaterialReading.placement` how its engine takes one.

Nothing here is a vocabulary of its own:

- a channel is a logical channel of :class:`~pythontk.MapRegistry` (the base
  ones and every lobe, named after OpenPBR's parameters), which is also what
  both hosts' shader builders wire from;
- a family and its values are :class:`MaterialFamilies`';
- a map's path is in ``UsdUVTexture``'s terms: the ``output`` read (``rgb``,
  ``r``, ``g``, ``b``, ``a``) and the ``scale`` and ``bias`` on it, which state
  an inversion (-1, 1) or a gain. What those cannot say (two images mixed into
  one channel, a procedural) no reading states: a reader lists it in
  ``unread``.
"""

import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.textures.image_sequence import ImageSequence
from pythontk.core_utils.engines.textures.uv_placement import UvPlacement
from pythontk.core_utils.schema_spec import SchemaSpec
from pythontk.file_utils.tiled_path import TiledPath

_field = SchemaSpec.spec_field

#: ``UsdUVTexture``'s outputs: what of an image a channel reads.
MAP_OUTPUTS = ("rgb", "r", "g", "b", "a")

#: What a map can name of the nodes its image passes on its way to the channel: the
#: image's own, the one that places it on the UVs, and each kind of node between
#: (``MaterialWalk.KINDS``). A host's node type is never a word here.
MAP_NODES = ("image", "placement", "separate", "invert", "normal_map", "bump", "multiply")

#: Shader types that are not a family's own name, by the family they read as:
#: the glTF converter's manifest entries (``GltfScene``), and the one surface shader an app
#: may have for the whole family. None is a shader a material returns as.
SHADER_TYPE_FAMILIES = {"gltf_pbr": "pbr", "principled_bsdf": "pbr"}


def _channel_errors(value: Any) -> List[str]:
    """A channel is one the map registry names."""
    from pythontk.core_utils.engines.textures.map_registry import MapRegistry

    if isinstance(value, str) and MapRegistry.resolve_type_from_channel(value) is None:
        return [f"{value!r} is no logical channel of the map registry"]
    return []


def _name_errors(value: Any) -> List[str]:
    """A name is of a node a map can pass (:data:`MAP_NODES`)."""
    if not isinstance(value, Mapping):
        return []
    return [f"{key!r} is no node a map names ({', '.join(MAP_NODES)})" for key in value if key not in MAP_NODES]


def _map_errors(value: Any) -> List[str]:
    """A channel is driven by one map."""
    channels = [m.get("channel") for m in value or () if isinstance(m, dict)]
    twice = sorted({c for c in channels if c and channels.count(c) > 1})
    return [f"the channel {c!r} is driven by more than one map" for c in twice]


@dataclass
class MaterialMapPlacement(SchemaSpec):
    """How a map lies on its surface's UVs (0, 0 at the bottom left): scaled, then turned
    about 0, 0, then moved (or as ``about`` says), and which of its UV sets they are
    (``ptk.UvPlacement``)."""

    TYPED = True

    scale: Tuple[float, float] = _field(help="How often it repeats along U and V; absent: once.")
    rotation: float = _field(help="Degrees, counterclockwise; absent: none.")
    offset: Tuple[float, float] = _field(help="How far it is moved; absent: not at all.")
    set: str = _field(help="The UV set it reads, by name; absent: the surface's first.", example="lightmap")
    about: Tuple[float, float] = _field(
        help=(
            "The point it is turned about once it is scaled and moved, stated where the scene "
            "moves its turn, or moves it under one; absent: turned about 0, 0, then moved."
        ),
        example=[0.5, 0.5],
    )
    shares: str = _field(
        help="The channel of the map whose placement lays this one too, one node for both; absent: a placement of its own.",
        validate=_channel_errors,
        example="baseColor",
    )


@dataclass
class MaterialMapTint(SchemaSpec):
    """What an image gives is multiplied by, then what is added to it, before the map reads
    it (``UsdUVTexture``'s ``scale`` and ``bias``): a red, a green and a blue, or one number
    where the map reads the image as one (its alpha, its gray value)."""

    TYPED = True

    scale: List[float] = _field(help="Three numbers, or one; absent: 1.", example=[1.0, 0.5, 0.25])
    bias: List[float] = _field(help="Three numbers, or one; absent: 0.", example=[0.0, 0.0, 0.1])
    shares: str = _field(
        help="The channel of the map whose tint this one is too, one node for both, where the scene moves it; absent: its own.",
        validate=_channel_errors,
        example="baseColor",
    )


@dataclass
class MaterialMapSequence(SchemaSpec):
    """Which image of a numbered sequence a map shows, by the number in the files' names: the
    ``file`` it states is one of them (``ptk.ImageSequence``)."""

    TYPED = True

    image: int = _field(help="The number it shows always, or at 'start'.", required=True, example=12)
    start: int = _field(help="The frame it plays from, the next image at each frame after; absent: it stands still.", example=1)
    count: int = _field(
        help="How many images it plays, then stands at the last; absent: without end.",
        validate=lambda value: [] if value is None or value > 0 else ["a sequence plays one image or more"],
        example=48,
    )
    cyclic: bool = _field(help="It starts over at its end.")
    shares: str = _field(
        help="The channel of the map whose image this is too, one node for both, where the scene moves its number; absent: its own.",
        validate=_channel_errors,
        example="baseColor",
    )


@dataclass
class MaterialMap(SchemaSpec):
    """One image driving one channel, and how it reaches it."""

    TYPED = True

    channel: str = _field(
        help=(
            "The logical channel it drives, as the map registry names it "
            "(baseColor, roughness, normal, coat, sheenColor, ...)."
        ),
        required=True,
        validate=_channel_errors,
        example="roughness",
    )
    file: str = _field(
        help="The image: a path, or a file name.", required=True, example="C:/tex/crate_ORM.png"
    )
    output: str = _field(
        help=(
            "What of the image the channel reads, in UsdUVTexture's terms; "
            "absent: the whole image."
        ),
        choices=MAP_OUTPUTS,
        example="g",
    )
    scale: float = _field(
        help=(
            "UsdUVTexture's scale on that output; absent: 1. With a bias of 1, "
            "-1 states an inverted map (a gloss map driving roughness)."
        )
    )
    bias: float = _field(help="UsdUVTexture's bias on that output; absent: 0.")
    map_type: str = _field(
        help=(
            "The image's map type in the map registry where the graph shows it "
            "packed (ORM, MSAO, ...): read off the graph, never the file's name."
        ),
        example="ORM",
    )
    uv: MaterialMapPlacement = _field(
        help="How it lies on the surface's UVs, and on which set of them; absent: as the first set is."
    )
    tint: MaterialMapTint = _field(
        help="What the image itself is scaled and offset by, before the map reads it; absent: as it is."
    )
    sequence: MaterialMapSequence = _field(
        help="Which image of a sequence it shows, where its image is one of many; absent: the one file."
    )
    names: Dict[str, str] = _field(
        help=(
            "The names a person gave the nodes it passes, by what each is (MAP_NODES): "
            "its image's, the one that places it, and each between the image and the "
            "channel. Absent, or a node not named: the receiver's own name for it."
        ),
        validate=_name_errors,
        example={"image": "crate_ORM_tex", "placement": "crate_tiled"},
    )


@dataclass
class MaterialReading(SchemaSpec):
    """A material as its reader states it, and what binds it to a scene."""

    TYPED = True

    name: str = _field(help="The material's name as the scene names it.", required=True)
    family: str = _field(
        help="Its shading family: whose vocabulary 'props' is in (MaterialFamilies.FAMILIES).",
        required=True,
        choices=tuple(MaterialFamilies.FAMILIES),
        example="pbr",
    )
    props: Dict[str, Any] = _field(
        help=(
            "Its values in the family's vocabulary (MaterialFamilies' class "
            "docstring); a value the host does not carry is left out."
        ),
        example={"base_color": [0.8, 0.2, 0.1], "roughness": 0.35},
    )
    maps: List[MaterialMap] = _field(
        help="Each image by the channel it drives; a channel is driven by one.",
        nested=[MaterialMap],
        validate=_map_errors,
    )
    unlit: bool = _field(
        help=(
            "The scene shades it unlit: its shader draws its base color as it is (an app's "
            "unlit model), or what wears it does (a projected shadow's plane)."
        )
    )
    # ---- what binds a reading to a scene: a hand-off manifest's entry
    objects: List[str] = _field(help="The objects that wear it, as the carrier names them.")
    shader_type: str = _field(
        help="The source shader's own type, for a receiver that builds its like.",
        example="standardSurface",
    )
    group: str = _field(
        help=(
            "The name a person gave what binds it to its surfaces (a shading group, "
            "a material's output node); absent: the receiver's own name for it."
        ),
        example="crate_set",
    )
    unread: List[str] = _field(
        help=(
            "What the reader met and could not place, a sentence each (two "
            "images mixed into one channel, a procedural), for a receiver to name."
        )
    )
    files: List[str] = _field(
        help=(
            "The material's images no map states (its reader could not place "
            "them): a receiver places each by its file's name."
        )
    )

    #: A hand-off entry's keys, in the order it is written.
    _ENTRY_ORDER = (
        "name",
        "family",
        "props",
        "maps",
        "unlit",
        "files",
        "objects",
        "shader_type",
        "group",
        "unread",
    )

    #: What a map can name of its nodes (:data:`MAP_NODES`), for a host that states or
    #: reads one.
    MAP_NODES = MAP_NODES

    @classmethod
    def check(cls, reading: Any) -> List[str]:
        """What *reading* breaks of this shape, one line each; empty when a
        consumer reads it (``validate``'s errors: a missing name or family, a
        family the model does not hold, a channel the map registry does not
        name or a second map on one, an output UsdUVTexture has not)."""
        return list(cls.validate(reading).errors)

    # ------------------------------------------------- a hand-off's entry
    @staticmethod
    def _same_file(file: Any) -> str:
        """*file* as two spellings of one path compare."""
        return os.path.normcase(os.path.normpath(str(file)))

    @classmethod
    def entry(
        cls,
        reading: Mapping[str, Any],
        files: Iterable[str] = (),
        spell: Optional[Callable[[str], Optional[str]]] = None,
        objects: Optional[Iterable[str]] = None,
        shader_type: Optional[str] = None,
        images: Optional[int] = None,
    ) -> Dict[str, Any]:
        """The entry a hand-off's manifest holds for a material: *reading*,
        bound to the scene it is sent from.

        Parameters:
            reading: The material as its reader states it; left as it was.
            files: Every image file of the material, as the receiver opens
                each. Those no map states are the entry's ``files``.
            spell: ``spell(file)``: a stated map's file as the receiver opens
                it, or ``None`` where it is not on disk; the map then keeps the
                path its source names (a tile set's by its first tile), so the
                receiving material breaks where the source's does and a person
                relinks one path. Absent: as stated.
            objects: The objects that wear it, as the carrier names them.
            shader_type: The source shader's own type.
            images: How many images the material holds, where the sender
                counts them. Some, and none of them in the entry (no map, no
                file, nothing else unread): said in ``unread``, or its values
                would build the material with no word of them.
        """
        found: Dict[str, Any] = {key: value for key, value in reading.items() if key != "maps"}
        maps: List[Dict[str, Any]] = []
        unread = list(reading.get("unread") or ())
        for stated in reading.get("maps") or ():
            file = stated.get("file")
            if not file:
                unread.append(f"{stated.get('channel')}: its image has no file")
                continue
            if spell:
                file = spell(file) or TiledPath.representative(file) or file
            maps.append(dict(stated, file=file))
        held = {cls._same_file(stated["file"]) for stated in maps}
        loose: List[str] = []
        for file in files or ():
            if file and cls._same_file(file) not in held:
                held.add(cls._same_file(file))
                loose.append(str(file))
        if images and not (maps or loose or unread):
            unread.append(f"its {images} image(s) are not there to open")
        found["maps"] = maps
        found.update(
            files=loose,
            objects=list(objects) if objects is not None else None,
            shader_type=shader_type,
            unread=unread,
        )
        kept = {key: value for key, value in found.items() if key == "maps" or value not in (None, [], {}, "")}
        order = {key: index for index, key in enumerate(cls._ENTRY_ORDER)}
        return dict(sorted(kept.items(), key=lambda item: order.get(item[0], len(order))))

    @classmethod
    def from_entry(cls, entry: Mapping[str, Any]) -> Dict[str, Any]:
        """*entry* in this shape: a copy of itself, or, of the shape hand-offs
        wrote before the reading (``{name, shader_type, fbx_material,
        objects, files, slots}``, read under a notice until its release),
        what a receiver made of it.

        That shape's ``slots`` said which file fed a channel and never how,
        and a receiver used one only for a file whose name said no map type,
        on a channel no named file already held: so those alone are stated
        maps (read whole), and every other file is left to its name.
        """
        if "maps" in entry:
            return dict(entry)
        from pythontk.core_utils.deprecation import Deprecation

        # Manifests 1 and 2 wrote it. HandoffManifest.OLDEST refuses those
        # documents whole, so only a caller reading an entry of its own still
        # reaches here; the window opened 2026-12-04 and 0.29.0 shipped inside it.
        Deprecation.warn(
            "A hand-off manifest's material entry of the shape before the reading (manifest version 1 or 2)",
            "the entry an export writes now (export the scene again)",
            remove_in="0.30.0",
            since="2026-12-04",
            kind="value",
        )
        from pythontk.core_utils.engines.textures.map_factory._map_factory import MapFactory
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        files = [str(file) for file in entry.get("files") or () if file]
        slots = {channel: str(file) for channel, file in (entry.get("slots") or {}).items() if file}
        types = MapFactory.resolve_map_types(list(dict.fromkeys(files + list(slots.values()))))
        named = {map_type for map_type in types.values() if map_type}
        maps = [
            {"channel": channel, "file": file}
            for channel, file in slots.items()
            if types.get(file) is None
            and MapRegistry.resolve_type_from_channel(channel) not in (None, *named)
        ]
        shader_type = entry.get("shader_type")
        return cls.entry(
            {"name": entry.get("name") or "", "family": cls.family_of(shader_type) or "pbr", "maps": maps},
            files=files,
            objects=entry.get("objects"),
            shader_type=shader_type,
        )

    @classmethod
    def placement(
        cls,
        entry: Mapping[str, Any],
        built: Optional[Callable[[Mapping[str, Any]], bool]] = None,
    ) -> Dict[str, Any]:
        """How a receiver's engine takes *entry* (of either shape,
        :meth:`from_entry`): ``{"named", "stated", "left"}``.

        - ``named``: the files it classifies by name, as it does a folder of
          textures, with whatever it prepares of them. A stated map's file is
          one where its name says what the reading states of it
          (``MapRegistry.channel_reads``; a scalar read whole or from red is
          one read) and may say more: only a name tells a packing a sampler
          hides. So is each of the entry's ``files``.
        - ``stated``: every other map, for the engine to build from its path
          (the output read, an inversion), its image used where it lives.
        - ``left``: the ``files`` named for a channel a map drives: an image
          the source left unwired never takes a stated map's place.

        Parameters:
            entry: The manifest's entry for the material.
            built: ``built(stated)``: whether the receiving shader builds that
                map as stated, from the image as it is. A file whose every map
                it builds needs no name and nothing prepared: its maps are
                ``stated``, and what else its name says of it, which nothing
                states, is not read. One whose name tells a component its
                stated read does not (a host that feeds a scalar from an
                image's red states that read whole) keeps its name. Absent:
                none is built so (a shader that binds images its engine
                prepares), and a name places all it can.
        """
        from pythontk.core_utils.engines.textures.map_factory._map_factory import MapFactory
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        entry = cls.from_entry(entry)
        maps = [stated for stated in entry.get("maps") or () if stated.get("file") and stated.get("channel")]
        loose = [str(file) for file in entry.get("files") or () if file]
        types = MapFactory.resolve_map_types(list(dict.fromkeys([str(m["file"]) for m in maps] + loose)))
        registry = MapRegistry()

        def read_of(stated: Mapping[str, Any], channel: str) -> Dict[str, Any]:
            """A read as two of them compare: whole, or from red for a scalar, is one."""
            found = MaterialFamilies.read_of(stated)
            held = registry.get(MapRegistry.resolve_type_from_channel(channel))
            if found.get("output") == "r" and held is not None and held.mode == "L":
                found.pop("output")
            return found

        by_file: Dict[str, List[Mapping[str, Any]]] = {}
        for stated in maps:
            by_file.setdefault(str(stated["file"]), []).append(stated)
        named: List[str] = []
        as_stated: List[Mapping[str, Any]] = []
        for file, own in by_file.items():
            says = MapRegistry.channel_reads(types.get(file))
            says_the_same = all(
                m["channel"] in says and read_of(m, m["channel"]) == read_of(says[m["channel"]], m["channel"])
                for m in own
            )
            # Built as stated only where the name tells no more of a read than its map states.
            # A name never tells how an image is tiled, or which of a sequence shows: such a one
            # is built as stated or not at all.
            as_built = (
                built is not None
                and says_the_same
                and (
                    any(m.get("uv") or m.get("sequence") for m in own)
                    or all(MaterialFamilies.read_of(m) == MaterialFamilies.read_of(says[m["channel"]]) for m in own)
                )
                and all(built(m) for m in own)
            )
            if says_the_same and not as_built:
                named.append(file)
            else:
                as_stated.extend(own)
        driven = {str(stated["channel"]) for stated in maps}
        left: List[str] = []
        for file in loose:
            (left if driven & set(MapRegistry.channel_reads(types.get(file))) else named).append(file)
        return {"named": named, "stated": [stated for stated in maps if stated in as_stated], "left": left}

    @classmethod
    def plan(
        cls,
        entry: Mapping[str, Any],
        placed: Mapping[str, Any],
        *,
        prepared: bool = True,
        ambient_occlusion: bool = True,
        exists: Callable[[str], bool] = os.path.isfile,
        unresolved: str = "",
    ) -> Dict[str, Any]:
        """What a receiver builds of *entry* once its maps are *placed*
        (:meth:`placement`), decided once for every host:
        ``{"files", "maps", "props", "builds", "said"}``.

        - ``files``: the named files on disk, for the engine that prepares them.
        - ``maps``: the stated maps, and each named one no file of ``files`` covers
          and no stated map drives: a lost image a name alone places is built as
          that name tells it, under the ``names`` the entry states of its nodes.
        - ``props``: the entry's values.
        - ``builds``: False where nothing is left to build (no file, no map, no value).
        - ``said``: ``(level, text)`` for the log, ``"info"`` or ``"warning"``: a
          file left unwired, files not on disk, a material that stays untextured.
          Never silent: an untextured material with no word of why costs a
          debugging session; one that never had an image is its values, and warns
          of nothing.

        Parameters:
            entry: The manifest's entry for the material.
            placed: :meth:`placement` of it, for the receiving shader.
            prepared: Whether the receiver's engine prepares the named files; else
                every named map is built as its name tells it.
            ambient_occlusion: False leaves out the occlusion maps and every map
                whose image is lost (a bake reads neither).
            exists: ``exists(file)``: whether an image is on disk.
            unresolved: What the receiver adds where the entry names no image at
                all: where its images usually are.
        """
        named = list(placed["named"])
        listed = named + [m["file"] for m in placed["stated"]]
        missing = [f for f in dict.fromkeys(listed) if not exists(f)]
        files = [f for f in named if prepared and f not in missing]
        maps = list(placed["stated"])
        driven = {m["channel"] for m in maps}
        # What a person named of a map's nodes is its own, however the map is built.
        given = {
            (str(m.get("channel")), str(m.get("file"))): m["names"]
            for m in cls.from_entry(entry).get("maps") or ()
            if m.get("names")
        }
        for told in cls.named_maps(named):
            if told["channel"] not in driven and told["file"] not in files:
                names = given.get((told["channel"], told["file"]))
                maps.append(dict(told, names=dict(names)) if names else told)
        if not ambient_occlusion:
            maps = [m for m in maps if m["channel"] != "ambientOcclusion" and m["file"] not in missing]
        props = dict(entry.get("props") or {})
        said: List[Tuple[str, str]] = [
            ("info", f"{file} is left unwired: it is named for a channel a stated map drives.")
            for file in placed["left"]
        ]
        if not files and not maps:
            stays = "is built from its values alone" if props else "stays untextured"
            unread = list(entry.get("unread") or ())
            if missing:
                said.append(("warning", f"manifest texture file(s) missing on disk, e.g. {missing[0]} -- material {stays}."))
            elif not props:
                said.append(("warning", " ".join(part for part in (
                    "no texture paths resolved during conversion --", unresolved, "Material stays untextured.") if part)))
            elif unread:
                said.append(("warning", (
                    f"none of its images could be placed ({len(unread)} not read at its source, "
                    f"e.g. {unread[0]}) -- material {stays}.")))
        else:
            kept = {m["file"] for m in maps}
            for how, lost in (
                ("the material names it all the same", [f for f in missing if f in kept]),
                ("left out", [f for f in missing if f not in kept]),
            ):
                if lost:
                    said.append(("warning", f"{len(lost)} texture file(s) not on disk, e.g. {lost[0]} -- {how}."))
        return {"files": files, "maps": maps, "props": props, "builds": bool(files or maps or props), "said": said}

    @classmethod
    def named_maps(cls, files: Iterable[str]) -> List[Dict[str, Any]]:
        """The maps the names of *files* tell, as a reading states them
        (``MapRegistry.channel_reads``): for a receiver that builds maps from
        their images as they are and has nothing but names to go by
        (:meth:`placement`'s ``named``).

        The files are read as one set, reduced as a folder of textures is (one
        file per type, a packed image over the separate maps it holds, one
        normal map) with nothing extracted or written. A file whose name says
        no channel gives none.
        """
        from pythontk.core_utils.engines.textures.map_factory._map_factory import MapFactory
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        by_type: Dict[str, str] = {}
        for file, map_type in MapFactory.resolve_map_types([str(file) for file in files]).items():
            if map_type:
                by_type.setdefault(map_type, file)
        MapFactory.filter_redundant_maps(by_type, extract_missing=False)
        MapFactory.resolve_normal_maps(by_type, convert=False)
        maps: Dict[str, Dict[str, Any]] = {}
        for map_type, file in by_type.items():
            for channel, read in MapRegistry.channel_reads(map_type).items():
                maps.setdefault(channel, {"channel": channel, "file": file, **read})
        return list(maps.values())

    @classmethod
    def playing(cls, reading: Mapping[str, Any]) -> Dict[str, Any]:
        """What of *reading* a scene may move as it plays, whole at every frame, so two frames'
        are held number to number: its ``props``, where each map lies (``uv``: ``{channel:
        {"scale", "rotation", "offset"}}``, and ``about`` where it names a point: a
        :class:`UvPlacement`'s), the ``tint`` of each that has one (``{channel: {"scale",
        "bias"}}``), and the number each that shows a sequence stands at, or starts from
        (``sequence``: ``{channel: {"image"}}``)."""
        lies = {str(stated["channel"]): UvPlacement.of(stated.get("uv")) for stated in reading.get("maps") or ()}
        uv = {
            channel: {"scale": list(at.scale), "rotation": at.rotation, "offset": list(at.offset), **({"about": list(at.about)} if at.about else {})}
            for channel, at in lies.items()
        }
        maps = {str(stated["channel"]): stated for stated in reading.get("maps") or ()}
        tint = {channel: cls.tint_of(stated) for channel, stated in maps.items() if stated.get("tint")}
        shown = {channel: {"image": ImageSequence.of(stated["sequence"]).image} for channel, stated in maps.items() if stated.get("sequence")}
        return {"props": dict(reading.get("props") or {}), "uv": uv, **({"tint": tint} if tint else {}), **({"sequence": shown} if shown else {})}

    @staticmethod
    def tint_of(stated: Mapping[str, Any]) -> Dict[str, List[float]]:
        """The whole tint of the map *stated*: its ``scale`` and its ``bias``, as many numbers
        each; ``{}`` where it has none.

        Example:
            >>> MaterialReading.tint_of({"channel": "opacity", "tint": {"scale": [0.5]}})
            {'scale': [0.5], 'bias': [0.0]}
        """
        said = stated.get("tint") or {}
        count = max(len(said.get("scale") or ()), len(said.get("bias") or ()))
        return {word: [float(v) for v in said.get(word) or [plain] * count] for word, plain in (("scale", 1.0), ("bias", 0.0))} if count else {}

    @classmethod
    def moved(cls, plays: Sequence[Mapping[str, Any]], what: str = "uv") -> Dict[str, Set[str]]:
        """``{channel: the words of where its map lies that differ among *plays*}``, a reading
        at each frame (:meth:`playing`): ``scale.x``, ``offset.y``, ``rotation``; of its
        ``tint``, or its ``sequence``, by *what*. A map that is still is left out.

        Example:
            >>> MaterialReading.moved([{"uv": {"baseColor": {"offset": [0.0, 0.0]}}}, {"uv": {"baseColor": {"offset": [0.5, 0.0]}}}])
            {'baseColor': {'offset.x'}}
        """
        found: Dict[str, Set[str]] = {}
        first = (plays[0].get(what) or {}) if plays else {}
        for held in plays:
            for channel, lies in (held.get(what) or {}).items():
                for word, value in lies.items():
                    was = (first.get(channel) or {}).get(word)
                    if isinstance(value, (list, tuple)) and isinstance(was, (list, tuple)):
                        differ = {f"{word}.{part}" for part, one, two in zip("xyz", value, was) if abs(one - two) > 1e-6}
                    else:
                        differ = {word} if value != was else set()
                    if differ:
                        found.setdefault(channel, set()).update(differ)
        return found

    @staticmethod
    def moved_values(plays: Sequence[Mapping[str, Any]]) -> Set[str]:
        """The names of the values (``props``) that differ among *plays* (:meth:`playing`).

        Example:
            >>> MaterialReading.moved_values([{"props": {"metallic": 0.0, "roughness": 1.0}}, {"props": {"metallic": 0.5, "roughness": 1.0}}])
            {'metallic'}
        """
        first = (plays[0].get("props") or {}) if plays else {}
        return {name for held in plays for name, value in (held.get("props") or {}).items() if value != first.get(name)}

    @classmethod
    def without_base_weight(cls, entry: Mapping[str, Any]) -> Dict[str, Any]:
        """*entry* with its base weight in the base color it scales, the value and the map that
        drives it: what a shader with no base weight of its own is given.

        Example:
            >>> MaterialReading.without_base_weight({"props": {"base_color": [0.5, 0.2, 0.0], "base_weight": 0.5}})["props"]
            {'base_color': [0.25, 0.1, 0.0]}
        """
        props = dict(entry.get("props") or {})
        return cls._base_by({**entry, "props": props} if props else entry, float(props.pop("base_weight", 1.0)))

    @classmethod
    def with_base_weight(cls, entry: Mapping[str, Any], weight: float) -> Dict[str, Any]:
        """*entry* with *weight* told apart from its base color again
        (:meth:`without_base_weight`). A weight of 0 is told apart from no color.

        Example:
            >>> MaterialReading.with_base_weight({"props": {"base_color": [0.25, 0.1, 0.0]}}, 0.5)["props"]
            {'base_color': [0.5, 0.2, 0.0], 'base_weight': 0.5}
        """
        if not weight:
            return dict(entry)
        found = cls._base_by(entry, 1.0 / weight)
        return {**found, "props": {**(found.get("props") or {}), "base_weight": weight}}

    @classmethod
    def _base_by(cls, entry: Mapping[str, Any], by: float) -> Dict[str, Any]:
        """*entry* with *by* times its base color, the value and the map."""
        found = dict(entry)
        color = (entry.get("props") or {}).get("base_color")
        if by != 1.0 and color is not None:
            found["props"] = {**entry["props"], "base_color": [float(part) * by for part in color]}
        if by != 1.0 and entry.get("maps"):
            found["maps"] = [cls._map_by(stated, by) if stated.get("channel") == "baseColor" else stated for stated in entry["maps"]]
        return found

    @staticmethod
    def _map_by(stated: Mapping[str, Any], by: float) -> Dict[str, Any]:
        """The map *stated*, *by* times what it gave; one that is then its image as it is
        states no scale."""
        read = MaterialFamilies.read_of(stated)
        found = {key: value for key, value in stated.items() if key not in ("scale", "bias")}
        scale, bias = float(read.get("scale", 1.0)) * by, float(read.get("bias", 0.0)) * by
        if not math.isclose(scale, 1.0, rel_tol=1e-6):
            found["scale"] = scale
        if bias:
            found["bias"] = bias
        return found

    @staticmethod
    def family_of(shader_type: Optional[str]) -> Optional[str]:
        """The family a manifest entry's *shader_type* reads as: itself when it
        is a family's name, the family it is declared under
        (:data:`SHADER_TYPE_FAMILIES`), else ``None`` (a host's shader type:
        its reader names the family)."""
        if shader_type in MaterialFamilies.FAMILIES:
            return shader_type
        return SHADER_TYPE_FAMILIES.get(shader_type)

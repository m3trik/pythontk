# !/usr/bin/python
# coding=utf-8
"""A material's node graph as one document, for every host: :class:`MaterialGraph`.

A host captures a material's graph as plain data and builds a material from
that data again. This is the one form the data takes, whatever host wrote it:
its shape and version, what is wrong with a document, how two documents differ
(what a rebuilt graph lost), and which fresh file each of its images takes
when a saved graph is rebuilt on another texture set.

It is one FORM, not one vocabulary of nodes. A node's ``type`` and the names
of its values, settings, outputs and sockets stay the host's own words
(``app`` says whose), since a graph is rebuilt in the host that saved it. What
is common is the structure:

- the material: its ``name``, its own ``settings`` and custom ``properties``;
- each node by an ``id`` unique in its document: its ``type``; its ``values``
  (each unlinked input or attribute by name); its ``settings`` (what a node
  holds that is no socket: an enum, a ramp's stops, a curve's points, as plain
  lists and mappings); its ``outputs`` (a constant node's value); a ``label``;
  the ``parent`` frame it sits in; its ``location``; an ``image`` for a node
  that reads one (its map type in :class:`~pythontk.MapRegistry`, its color
  space, its tiles, whether it is stored in the scene file, and, when a
  capture keeps files, its ``file``); and a ``tree`` for a group, which is a
  document of its own;
- each link by named ``output`` and ``input``, never by position; where a
  host's plugs have a child per component, an end that is one says which plug
  it is a component of (``output_of``, ``input_of``).

A host maps this onto the walk's graph (:class:`~pythontk.MaterialWalk`) with a
small table of its own node types, so the reading of a network and the saving
of one start from the same capture.

Weighed (CODE_STANDARD section 15): MaterialX and UsdShade, the open forms of
a shading graph. Each states a graph in a node library of its own (MaterialX's
standard nodes, a renderer's registry for UsdShade), so a host's node types
would reach either only through a definition written for each, and come back
whole only where both ends hold it. A capture is rebuilt in the host that
saved it, so it keeps the host's words, as plain data. Where a material leaves
its host the open terms carry it: :class:`~pythontk.MaterialReading` states it
in OpenPBR's channels and ``UsdUVTexture``'s terms, for USD and glTF.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Tuple

from pythontk.core_utils.schema_spec import SchemaSpec

_field = SchemaSpec.spec_field


@dataclass
class MaterialGraphImage(SchemaSpec):
    """The image a node reads."""

    TYPED = True

    map_type: str = _field(
        help=(
            "What the image is, as the map registry names it (Base_Color, Normal, "
            "ORM, ...): what a saved graph rebinds a fresh file by."
        ),
        example="Base_Color",
    )
    colorspace: str = _field(help="Its color space, in the host's own name for it.", example="sRGB")
    file: str = _field(
        help=(
            "The file, when the capture keeps files; a tiled image's holds the tile "
            "token in place of the number."
        )
    )
    tiles: List[int] = _field(help="A tiled image's tile numbers.", example=[1001, 1002])
    stored: bool = _field(help="The image is held inside the scene file, with or without a file on disk.")


@dataclass
class MaterialGraphNode(SchemaSpec):
    """One node of the graph, in its host's own words."""

    TYPED = True

    id: str = _field(help="Its name in this document; unique in it.", required=True)
    type: str = _field(help="The host's own type for the node.", required=True)
    label: str = _field(help="The label a person gave it.")
    parent: str = _field(help="The id of the frame it sits in.")
    location: List[float] = _field(help="Where it sits in the editor: layout, not meaning.")
    values: Dict[str, Any] = _field(help="Each unlinked input or attribute, by its name.")
    settings: Dict[str, Any] = _field(
        help=(
            "What the node holds that is no socket, by name: an enum, a flag, a "
            "ramp's stops or a curve's points as plain lists and mappings."
        )
    )
    outputs: Dict[str, Any] = _field(help="A constant node's value, by its output's name.")
    image: MaterialGraphImage = _field(help="The image it reads.", nested=MaterialGraphImage)
    tree: Dict[str, Any] = _field(help="A group's own graph: a document of this shape.")


@dataclass
class MaterialGraphLink(SchemaSpec):
    """One link, by the names of what it joins."""

    TYPED = True

    source: str = _field(help="The id of the node it leaves.", required=True)
    output: str = _field(help="That node's output, by name.", required=True)
    target: str = _field(help="The id of the node it enters.", required=True)
    input: str = _field(help="That node's input, by name.", required=True)
    output_of: List[Any] = _field(
        help="Where the output is one component of a plug: that plug's name and which component, 0 to 2.",
        example=["outColor", 1],
    )
    input_of: List[Any] = _field(
        help="Where the input is one component of a plug: that plug's name and which component, 0 to 2.",
        example=["opacity", 0],
    )


@dataclass
class MaterialGraph(SchemaSpec):
    """A material's node graph, as one document."""

    TYPED = True

    #: The version a document of this shape states.
    VERSION = 1

    version: int = _field(help="The document's version: 1.", required=True, example=1)
    app: str = _field(help="The host whose node types these are, in its own word.", required=True)
    name: str = _field(help="The material's name.")
    settings: Dict[str, Any] = _field(help="The material's own settings, by name.")
    properties: Dict[str, Any] = _field(help="The custom properties a person gave the material.")
    nodes: List[MaterialGraphNode] = _field(
        help="Its nodes.", required=True, nested=[MaterialGraphNode]
    )
    links: List[MaterialGraphLink] = _field(help="Its links.", nested=[MaterialGraphLink])

    # ------------------------------------------------------------ soundness
    @classmethod
    def problems(cls, document: Any, where: str = "") -> List[str]:
        """What is wrong with *document*, a line each; empty when a host can
        build it: its shape, another version, an id twice, a link or a parent
        naming a node that is not there, and the same of every group's tree."""
        found = [where + line for line in cls.validate(document).errors]
        if not isinstance(document, Mapping):
            return found
        if document.get("version") != cls.VERSION:
            found.append(f"{where}version {document.get('version')!r} is not the {cls.VERSION} a host reads")
        ids: List[Any] = [n.get("id") for n in document.get("nodes") or () if isinstance(n, Mapping)]
        for twice in sorted({i for i in ids if ids.count(i) > 1}, key=str):
            found.append(f"{where}the id {twice!r} is given to more than one node")
        known = set(ids)
        for link in document.get("links") or ():
            for end in ("source", "target"):
                if isinstance(link, Mapping) and link.get(end) not in known:
                    found.append(f"{where}a link names a node that is not there: {link.get(end)!r}")
        for node in document.get("nodes") or ():
            if not isinstance(node, Mapping):
                continue
            if node.get("parent") is not None and node["parent"] not in known:
                found.append(f"{where}{node.get('id')}: its frame is not there: {node['parent']!r}")
            if node.get("tree") is not None:
                found.extend(cls.problems(node["tree"], f"{where}{node.get('id')}/"))
        return found

    # ------------------------------------------------------------ comparison
    @classmethod
    def diff(
        cls, saved: Mapping[str, Any], rebuilt: Mapping[str, Any], tolerance: float = 1e-6, layout: bool = False
    ) -> List[str]:
        """How *rebuilt* differs from *saved*, a line each; empty when a host
        built the graph that was saved.

        Nodes are matched by id and links as a set, so order is no difference;
        numbers within *tolerance* are equal. A node's ``location`` is layout
        and is compared only with *layout*. A group's tree is compared as the
        document it is.
        """
        return cls._diff(saved, rebuilt, tolerance, layout, "")

    @classmethod
    def _diff(cls, saved, rebuilt, tolerance, layout, where) -> List[str]:
        found: List[str] = []
        for key in ("app", "name", "settings", "properties"):
            found.extend(cls._value_diff(saved.get(key), rebuilt.get(key), tolerance, f"{where}{key}"))
        ours = {n.get("id"): n for n in saved.get("nodes") or ()}
        theirs = {n.get("id"): n for n in rebuilt.get("nodes") or ()}
        for node_id in sorted(set(ours) - set(theirs), key=str):
            found.append(f"{where}{node_id}: the node is gone")
        for node_id in sorted(set(theirs) - set(ours), key=str):
            found.append(f"{where}{node_id}: a node that was not saved")
        for node_id in sorted(set(ours) & set(theirs), key=str):
            a, b = ours[node_id], theirs[node_id]
            keys = ["type", "label", "parent", "values", "settings", "outputs", "image"] + (["location"] if layout else [])
            for key in keys:
                found.extend(cls._value_diff(a.get(key), b.get(key), tolerance, f"{where}{node_id}.{key}"))
            if (a.get("tree") is None) != (b.get("tree") is None):
                found.append(f"{where}{node_id}: its tree is {'gone' if a.get('tree') is not None else 'new'}")
            elif a.get("tree") is not None:
                found.extend(cls._diff(a["tree"], b["tree"], tolerance, layout, f"{where}{node_id}/"))

        def links(document) -> set:
            return {
                (link.get("source"), link.get("output"), link.get("target"), link.get("input"))
                for link in document.get("links") or ()
            }

        for link in sorted(links(saved) - links(rebuilt), key=str):
            found.append(f"{where}the link {link[0]}.{link[1]} -> {link[2]}.{link[3]} is gone")
        for link in sorted(links(rebuilt) - links(saved), key=str):
            found.append(f"{where}a link that was not saved: {link[0]}.{link[1]} -> {link[2]}.{link[3]}")
        return found

    @classmethod
    def _value_diff(cls, a: Any, b: Any, tolerance: float, where: str) -> List[str]:
        """The lines *b* differs from *a* by, each naming where."""
        if isinstance(a, Mapping) or isinstance(b, Mapping):
            a, b = ({} if a is None else a), ({} if b is None else b)
            if not (isinstance(a, Mapping) and isinstance(b, Mapping)):
                return [f"{where}: {a!r} became {b!r}"]
            found: List[str] = []
            for key in sorted(set(a) | set(b), key=str):
                found.extend(cls._value_diff(a.get(key), b.get(key), tolerance, f"{where}.{key}"))
            return found
        if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
            a, b = (() if a is None else a), (() if b is None else b)
            if not (isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))):
                return [f"{where}: {a!r} became {b!r}"]
            a, b = list(a), list(b)
            if len(a) != len(b):
                return [f"{where}: {len(a)} became {len(b)}"]
            found = []
            for index, (x, y) in enumerate(zip(a, b)):
                found.extend(cls._value_diff(x, y, tolerance, f"{where}[{index}]"))
            return found
        number = (int, float)
        if isinstance(a, number) and isinstance(b, number) and not isinstance(a, bool) and not isinstance(b, bool):
            return [] if abs(a - b) <= tolerance else [f"{where}: {a!r} became {b!r}"]
        return [] if a == b else [f"{where}: {a!r} became {b!r}"]

    # ------------------------------------------------------------ images
    @classmethod
    def images(cls, document: Mapping[str, Any], where: str = "") -> Iterator[Tuple[str, Dict[str, Any]]]:
        """``(path, image)`` for every node that reads an image, in document
        order, a group's own after the group: the path is the node's id, under
        its groups' ids (``wear/grime``)."""
        for node in document.get("nodes") or ():
            if isinstance(node.get("image"), Mapping):
                yield f"{where}{node.get('id')}", node["image"]
            if isinstance(node.get("tree"), Mapping):
                yield from cls.images(node["tree"], f"{where}{node.get('id')}/")

    @classmethod
    def rebind(cls, document: Mapping[str, Any], textures: Iterable[str]) -> Dict[str, str]:
        """``{image path: file}``: the fresh file each image of *document*
        takes from *textures*, by map type.

        The files are read as one set (``MapFactory.resolve_map_types``: a set
        named for a lobe keeps its base maps). The images of one map type take
        that type's files in order, so two of a type stay two; where there are
        fewer files than images the rest take the last, as the one file of a
        type always did. The tiles of one tile set are one file, the first
        given (a host tiles an image from one of its tiles). An image whose
        type no file has is left out.
        """
        from pythontk.core_utils.engines.textures.map_factory import MapFactory

        files = [str(t) for t in textures or () if t]
        by_type: Dict[str, List[str]] = {}
        sets = set()
        for path, map_type in MapFactory.resolve_map_types(files).items():
            token = MapFactory.get_tile_token(path)
            tile_set = "".join(path.rsplit(token, 1)) if token else path
            if map_type and tile_set not in sets:
                sets.add(tile_set)
                by_type.setdefault(map_type, []).append(path)
        taken: Dict[str, int] = {}
        bound: Dict[str, str] = {}
        for path, image in cls.images(document):
            pool = by_type.get(image.get("map_type") or "")
            if not pool:
                continue
            index = taken.get(image["map_type"], 0)
            bound[path] = pool[min(index, len(pool) - 1)]
            taken[image["map_type"]] = index + 1
        return bound

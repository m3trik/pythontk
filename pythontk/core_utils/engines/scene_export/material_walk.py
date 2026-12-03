# !/usr/bin/python
# coding=utf-8
"""A material's graph, as data, read into a reading: :class:`MaterialWalk`.

The one walk of a shading network. It never touches a live node: a host dumps
a material into plain data and the walk reads that, so the reading of a
network is written once, here, for every host and every use of it (a delivery,
a hand-off), and is tested with no host running
(:class:`~pythontk.MaterialCorpus`'s cases are graphs in this form).

The graph::

    {"nodes": [{"id": ..., "kind": ..., ...}, ...],
     "links": [(from node, its output, to node, its input), ...]}

A node's ``kind`` is one of :attr:`MaterialWalk.KINDS`: an ``image`` (its
``file``; ``tiles`` for a tiled one, the file then holding the tile token), a
``separate`` (a channel split), an ``invert``, a ``normal_map``, a ``bump``, a
``mix`` (two inputs into one, by a ``factor``), a ``pass`` (a node that hands on what it is
given: a reroute, or a correction no reading states), a ``group`` (a host's
sub-network whose one image, ``file``, reaches its output; a dump that can
open a group lists its nodes instead) and the ``shader``, whose inputs are the
logical channels of :class:`~pythontk.MapRegistry`. A host's dump maps its own
node types onto these and names each output and input as :attr:`OUTPUTS` and
:attr:`INPUTS` do; a node it has no kind for it lists as it is, and the walk
reports what that node feeds as unread.

The walk goes from each input of the shader back to the image that drives it,
and states how the image reaches the channel in ``UsdUVTexture``'s terms: the
output read (through a ``separate``, an image's own component output, or its
alpha) and a scale and bias (an ``invert`` is -1 and 1; two cancel). A
``bump`` makes its height map the ``bump`` channel, never the ``normal`` (the
normal's alone: another input fed through a bump has no map). A ``mix`` one
image feeds is that image's map; one two feed, or one whose factor a node
drives (a mask), is no map. What it
cannot state as one image on one channel (two images mixed, a kind it does
not know, an input nothing feeds, a channel two shaders read from different
files) it lists in the reading's ``unread``, by channel, and states no map
for.

A host need not draw this form by hand: :meth:`MaterialWalk.graph` maps its
capture of a material (a :class:`~pythontk.MaterialGraph` document that kept
its files) onto it, by a table of the host's own node types.
"""

from typing import Any, Dict, List, Mapping, Optional, Tuple


class MaterialWalk:
    """Reads a material's graph, as data, into a ``MaterialReading``."""

    #: The abstract node kinds a graph is drawn in.
    KINDS = ("image", "separate", "invert", "normal_map", "bump", "mix", "pass", "group", "shader")

    #: The outputs a node of each kind has; a shader has none. An image's
    #: ``r``, ``g`` and ``b`` are for a host whose image node gives each
    #: component an output of its own.
    OUTPUTS: Dict[str, Tuple[str, ...]] = {
        "image": ("rgb", "a", "r", "g", "b"),
        "separate": ("r", "g", "b"),
        "invert": ("out",),
        "normal_map": ("out",),
        "bump": ("out",),
        "mix": ("out",),
        "pass": ("out",),
        "group": ("out",),
        "shader": (),
    }

    #: The inputs a node of each kind takes; a shader's are logical channels.
    #: A bump's ``in`` is its height; its ``normal`` is a normal it perturbs.
    #: A mix's ``factor`` is how much of ``b`` it takes.
    INPUTS: Dict[str, Tuple[str, ...]] = {
        "image": (),
        "separate": ("in",),
        "invert": ("in",),
        "normal_map": ("in",),
        "bump": ("in", "normal"),
        "mix": ("a", "b", "factor"),
        "pass": ("in",),
        "group": (),
    }

    #: What a host's table (:meth:`graph`) calls the nodes of a group's own
    #: tree where it meets the graph around it: they are joins, never nodes
    #: of the walk's graph.
    GROUP_INPUT = "group_input"
    GROUP_OUTPUT = "group_output"

    @classmethod
    def read(
        cls,
        graph: Mapping[str, Any],
        name: str = "",
        family: str = "pbr",
        props: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """The reading of *graph* (module docstring): each image by the channel
        it drives and how it reaches it, and what could not be placed.

        Parameters:
            graph: ``{"nodes", "links"}``, a host's dump of one material.
            name: The material's name.
            family: Its shading family (``MaterialFamilies.FAMILIES``), as the
                host that dumped it knows it.
            props: Its values in that family's vocabulary.

        Returns:
            A ``MaterialReading``'s mapping: ``name``, ``family``, ``maps``,
            ``props`` when given, and ``unread`` when something was.
        """
        found, unread = cls._maps(graph)
        reading: Dict[str, Any] = {"name": name, "family": family, "maps": [stated for stated, _ in found]}
        if props:
            reading["props"] = dict(props)
        if unread:
            reading["unread"] = unread
        return reading

    @classmethod
    def images(cls, graph: Mapping[str, Any]) -> Dict[str, Any]:
        """``{channel: the id of the image node that drives it}`` for each map
        :meth:`read` states of *graph*, in its order: where a host finds the
        node behind a map (its placement, its image) in its own scene. A node
        of an opened group is named under its groups' ids (:meth:`graph`)."""
        return {stated["channel"]: node_id for stated, node_id in cls._maps(graph)[0]}

    @classmethod
    def _maps(cls, graph: Mapping[str, Any]) -> Tuple[List[Tuple[Dict[str, Any], Any]], List[str]]:
        """``(maps, unread)`` of *graph*: each map with the id of its image
        node, and a sentence for each channel no map is stated for."""
        nodes = {n.get("id"): n for n in graph.get("nodes") or ()}
        feeds: Dict[Tuple[Any, str], Tuple[Any, str]] = {}
        shader_links: List[Tuple[Any, str, str]] = []
        for src, output, dst, slot in graph.get("links") or ():
            if (nodes.get(dst) or {}).get("kind") == "shader":
                shader_links.append((src, output, slot))
            else:
                feeds[(dst, slot)] = (src, output)

        maps: List[Tuple[Dict[str, Any], Any]] = []
        unread: List[str] = list(graph.get("unread") or ())
        for src, output, channel in shader_links:
            found = cls._trace(nodes, feeds, src, output, channel)
            if isinstance(found, str):
                unread.append(f"{channel}: {found}")
            elif found[0] not in [stated for stated, _ in maps]:
                maps.append(found)
        # A channel is driven by one map: where two shaders of a graph read it
        # from different files, neither is the material's.
        channels = [stated["channel"] for stated, _ in maps]
        for twice in sorted({c for c in channels if channels.count(c) > 1}):
            maps = [found for found in maps if found[0]["channel"] != twice]
            unread.append(f"{twice}: more than one shader of the graph reads it, each from its own image")
        return maps, unread

    @classmethod
    def _trace(cls, nodes, feeds, node_id, output: str, channel: str):
        """The map that drives *channel* through ``node_id``'s *output*: a
        ``MaterialMap``'s mapping with the id of its image node, or a sentence
        saying why there is none."""
        component: Optional[str] = None
        scale, bias = 1.0, 0.0
        seen = set()
        while True:
            if node_id in seen:
                return "its network loops"
            seen.add(node_id)
            node = nodes.get(node_id)
            if node is None:
                return "nothing feeds it"
            kind = node.get("kind")
            if kind in ("image", "group"):
                if not node.get("file"):
                    return "its image names no file"
                stated: Dict[str, Any] = {"channel": channel, "file": node["file"]}
                if output in ("a", "r", "g", "b"):
                    if component is not None:
                        return (
                            "a component of an image's alpha is no map"
                            if output == "a"
                            else "a component of a component is no map"
                        )
                    stated["output"] = output
                elif component is not None:
                    stated["output"] = component
                if (scale, bias) != (1.0, 0.0):
                    stated["scale"], stated["bias"] = scale, bias
                return stated, node_id
            if kind == "separate":
                if component is not None:
                    return "a component of a component is no map"
                component, slot = output, "in"
            elif kind == "invert":
                scale, bias, slot = -scale, 1.0 - bias, "in"
            elif kind == "normal_map":
                slot = "in"
            elif kind == "bump":
                # Its height is a bump map; a normal it only perturbs stays the normal.
                if (node_id, "in") not in feeds:
                    slot = "normal"
                elif channel != "normal":
                    return "a height map drives it through a bump, and only the normal has a bump channel"
                else:
                    channel, slot = "bump", "in"
            elif kind == "pass":
                slot = "in"
            elif kind == "mix":
                fed = [s for s in ("a", "b") if (node_id, s) in feeds]
                if len(fed) != 1:
                    return "two images mixed into one channel" if fed else "nothing feeds it"
                if (node_id, "factor") in feeds:
                    return "a node drives how much of its image is mixed in, so the image alone is not its map"
                slot = fed[0]
            else:
                return f"it passes through a node this reading has no kind for ({kind})"
            upstream = feeds.get((node_id, slot))
            if upstream is None:
                return "nothing feeds it"
            node_id, output = upstream

    # ------------------------------------------------------- from a capture
    @classmethod
    def graph(
        cls,
        document: Mapping[str, Any],
        table: Mapping[str, Mapping[str, Any]],
        shader: Optional[str] = None,
    ) -> Dict[str, Any]:
        """*document* as the graph :meth:`read` takes, by a host's *table* of
        its own node types.

        Parameters:
            document: A host's capture of one material (a ``MaterialGraph``
                document whose images kept their files).
            table: ``{node type: {"kind", "outputs", "inputs"}}``: what a node
                of that type is (one of :attr:`KINDS`; :attr:`GROUP_INPUT` or
                :attr:`GROUP_OUTPUT` for the nodes of a group's own tree where
                it meets the graph around it), and the host's names for its
                outputs and inputs by this form's (:attr:`OUTPUTS`,
                :attr:`INPUTS`; a shader's inputs by logical channel). A
                ``kind`` may follow what the node holds: ``{"by": the name of
                one of its settings or values, "kinds": {what it holds, as
                text: kind}, "else": kind}``; no kind found is no kind.
            shader: The id of the node the material renders through, where a
                graph holds more than one of a shader's type; the others are
                then listed by their type. Absent: each is a shader.

        A node the table gives no kind is listed by its own type, so the walk
        names what it could not pass. A node with a ``tree`` (a group) is
        opened: its nodes are listed under its id (``wear/grime``) and its
        links joined to the graph's through the tree's input and output
        nodes. A link into a shader input the table names no channel for is
        left out and said in ``unread``. *document* is left as it was.
        """
        nodes: List[Dict[str, Any]] = []
        raw: List[Tuple[str, str, str, str]] = []
        kinds: Dict[str, Optional[str]] = {}
        entries: Dict[str, Mapping[str, Any]] = {}
        owner: Dict[str, Optional[str]] = {}  # a tree's input or output node -> its group
        cls._open(document, table, "", None, shader, nodes, raw, kinds, entries, owner)

        opened = "(group)"
        feeds = {(dst, slot): (src, output) for src, output, dst, slot in raw}
        outputs_of: Dict[str, List[str]] = {}
        for node_id, kind in kinds.items():
            if kind == cls.GROUP_OUTPUT and owner.get(node_id):
                outputs_of.setdefault(owner[node_id], []).append(node_id)

        def source(node_id: str, output: str, depth: int = 0) -> Optional[Tuple[str, str]]:
            """The node and output behind ``node_id``'s *output*, through any group."""
            kind = kinds.get(node_id)
            if depth > 64:
                return None
            if kind == opened:  # a group's output is what its tree's output node is fed
                for out_id in outputs_of.get(node_id, ()):
                    fed = feeds.get((out_id, output))
                    if fed:
                        return source(fed[0], fed[1], depth + 1)
                return None
            if kind == cls.GROUP_INPUT:  # a tree's input is what feeds its group's input of that name
                fed = feeds.get((owner.get(node_id), output))
                return source(fed[0], fed[1], depth + 1) if fed else None
            return node_id, output

        links: List[Tuple[str, str, str, str]] = []
        unread: List[str] = []
        for src, output, dst, slot in raw:
            if kinds.get(dst) in (opened, cls.GROUP_INPUT, cls.GROUP_OUTPUT):
                continue  # a join: followed from the node it reaches
            found = source(src, output)
            if found is None:
                continue
            given = (entries[dst].get("inputs") or {}).get(slot)
            if kinds.get(dst) == "shader" and given is None:
                unread.append(f"{slot}: no channel of a reading takes this input of the shader")
                continue
            links.append(
                (
                    found[0],
                    (entries[found[0]].get("outputs") or {}).get(found[1], found[1]),
                    dst,
                    slot if given is None else given,
                )
            )
        graph: Dict[str, Any] = {"nodes": nodes, "links": links}
        if unread:
            graph["unread"] = unread
        return graph

    @classmethod
    def _open(cls, document, table, prefix, group, shader, nodes, raw, kinds, entries, owner) -> None:
        """List *document*'s nodes and links under *prefix*, its groups' too."""
        for node in document.get("nodes") or ():
            node_id = f"{prefix}{node.get('id')}"
            entry = table.get(node.get("type")) or {}
            entries[node_id] = entry
            if isinstance(node.get("tree"), Mapping):
                kinds[node_id] = "(group)"
                cls._open(node["tree"], table, f"{node_id}/", node_id, shader, nodes, raw, kinds, entries, owner)
                continue
            kind = cls._kind_of(node, entry)
            if kind in (cls.GROUP_INPUT, cls.GROUP_OUTPUT):
                kinds[node_id], owner[node_id] = kind, group
                continue
            if kind == "shader" and shader is not None and node_id != shader:
                kind = None
            kinds[node_id] = kind
            listed: Dict[str, Any] = {"id": node_id, "kind": kind or node.get("type")}
            image = node.get("image")
            if kind == "image" and isinstance(image, Mapping):
                if image.get("file"):
                    listed["file"] = image["file"]
                if image.get("tiles"):
                    listed["tiles"] = list(image["tiles"])
            nodes.append(listed)
        for link in document.get("links") or ():
            raw.append(
                (f"{prefix}{link.get('source')}", link.get("output"), f"{prefix}{link.get('target')}", link.get("input"))
            )

    @staticmethod
    def _kind_of(node: Mapping[str, Any], entry: Mapping[str, Any]) -> Optional[str]:
        """The kind a table's *entry* gives *node*: its own, or the one that
        follows what the node holds."""
        kind = entry.get("kind")
        if not isinstance(kind, Mapping):
            return kind
        name = kind.get("by")
        held = (node.get("settings") or {}).get(name, (node.get("values") or {}).get(name))
        if held is None:
            return kind.get("else")
        return (kind.get("kinds") or {}).get(str(held), kind.get("else"))

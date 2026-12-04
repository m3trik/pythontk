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
``normal_map`` reads its image whole, whichever output feeds it. A
``bump`` makes its height map the ``bump`` channel, never the ``normal`` (the
normal's alone: another input fed through a bump has no map); the normal it
perturbs is still the normal's, read as a map of its own. A ``mix`` one
image feeds is that image's map; one two feed, or one whose factor a node
drives (a mask), is no map. What it
cannot state as one image on one channel (two images mixed, a kind it does
not know, an input nothing feeds, a channel read from more than one image) it
lists in the reading's ``unread``, by channel, and states no map for.

A shader node may hold ``plain``, ``{channel: component}``: the component its
host reads a plain map of that channel by (a host that feeds a scalar from an
image's red). A map that reaches the channel by exactly that component is
stated as the whole image, so the same material reads the same in every host.

A shader node may hold ``props`` too: its values in its family's vocabulary
(``MaterialFamilies.VALUE_CHANNELS``), which the reading states where no map
drives the value's channel.

A host need not draw this form by hand: :meth:`MaterialWalk.graph` maps its
capture of a material (a :class:`~pythontk.MaterialGraph` document that kept
its files) onto it, by a table of the host's own node types. The same table
says which input of a shader holds which value, so one row reads a shader's
values (:meth:`MaterialWalk.graph`) and sets them (:meth:`MaterialWalk.inputs`).

Weighed (CODE_STANDARD section 15): a MaterialX document as the walk's input.
The walk needs its nine kinds, which a host's dump maps its own nodes onto
with a small table; MaterialX would be a new dependency of pythontk (numpy and
Pillow are its only ones) for the same nine nodes. What the walk returns is
in the open terms (:class:`~pythontk.MaterialReading`).
"""

from typing import Any, Dict, List, Mapping, Optional, Tuple

from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies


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
            props: Its values in that family's vocabulary, which stand over
                those the graph's shader holds.

        Returns:
            A ``MaterialReading``'s mapping: ``name``, ``family``, ``maps``,
            ``props`` (the shader's own values, less each on a channel a map
            drives, under those given) when there are any, and ``unread``
            when something was.
        """
        found, unread = cls._maps(graph)
        reading: Dict[str, Any] = {"name": name, "family": family, "maps": [stated for stated, _ in found]}
        channels = MaterialFamilies.VALUE_CHANNELS.get(family) or {}
        driven = {stated["channel"] for stated, _ in found}
        held: Dict[str, Any] = {}
        for node in graph.get("nodes") or ():
            if node.get("kind") == "shader":
                held.update(node.get("props") or {})
        held = {value: number for value, number in held.items() if channels.get(value) not in driven}
        held.update(props or {})
        if held:
            reading["props"] = held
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
        plain: Dict[str, Any] = {}
        for node in nodes.values():
            if node.get("kind") == "shader":
                plain.update(node.get("plain") or {})
        # A bump over a normal is two maps: its trace queues the one under it.
        traces = list(shader_links)
        for src, output, channel in traces:
            under: List[Tuple[Any, str]] = []
            found = cls._trace(nodes, feeds, src, output, channel, plain.get(channel), under)
            traces.extend(queued for queued in ((s, o, "normal") for s, o in under) if queued not in traces)
            if isinstance(found, str):
                # Past a bump with a normal under it, what failed is the bump's height map.
                unread.append(f"{'bump' if under else channel}: {found}")
            elif found[0] not in [stated for stated, _ in maps]:
                maps.append(found)
        # A channel is driven by one map: where it is read from more than one
        # (two shaders of a graph, or a component each), none is the material's.
        channels = [stated["channel"] for stated, _ in maps]
        for twice in sorted({c for c in channels if channels.count(c) > 1}):
            maps = [found for found in maps if found[0]["channel"] != twice]
            unread.append(f"{twice}: it is read from more than one image, or from one in more than one way")
        return maps, unread

    @classmethod
    def _trace(cls, nodes, feeds, node_id, output: str, channel: str, plain: Optional[str] = None, under=None):
        """The map that drives *channel* through ``node_id``'s *output*: a
        ``MaterialMap``'s mapping with the id of its image node, or a sentence
        saying why there is none. *plain* is the component the host reads a
        plain map of the channel by (a shader's ``plain``). A bump passed on
        the way to its height map lists in *under* what feeds the normal it
        perturbs, ``(node, its output)``: the normal's own map, to trace next."""
        component: Optional[str] = None
        scale, bias = 1.0, 0.0
        whole = False  # past a normal map: the image is the map, whatever feeds it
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
                if whole:
                    pass
                elif output in ("a", "r", "g", "b"):
                    if component is not None:
                        return (
                            "a component of an image's alpha is no map"
                            if output == "a"
                            else "a component of a component is no map"
                        )
                    stated["output"] = output
                elif component is not None:
                    stated["output"] = component
                if plain is not None and stated.get("output") == plain:
                    del stated["output"]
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
                whole, slot = True, "in"
            elif kind == "bump":
                # Its height is a bump map; the normal it perturbs stays the normal.
                if (node_id, "in") not in feeds:
                    slot = "normal"
                elif channel != "normal":
                    return "a height map drives it through a bump, and only the normal has a bump channel"
                else:
                    if under is not None and (node_id, "normal") in feeds:
                        under.append(feeds[(node_id, "normal")])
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
                document whose images kept their files). A link may say that
                an end is one component of a plug: ``output_of`` or
                ``input_of``, ``[the plug, 0, 1 or 2]``, for a host whose
                plugs have a child per component.
            table: ``{node type: {"kind", "outputs", "inputs", "plain",
                "values"}}``: what a node of that type is (one of :attr:`KINDS`;
                :attr:`GROUP_INPUT` or :attr:`GROUP_OUTPUT` for the nodes of a
                group's own tree where it meets the graph around it), the
                host's names for its outputs and inputs by this form's
                (:attr:`OUTPUTS`, :attr:`INPUTS`; a shader's inputs by logical
                channel), and for a shader the component its host reads a
                plain map of a channel by (``plain``, as the walk's graph
                holds it). A name's answer may be ``{"name": this form's,
                "invert": True}`` for an end that carries the inverse (a
                transparency for an opacity). A ``kind``, or a name's answer,
                may follow what the node holds: ``{"by": the name of one of
                its settings or values, "when": {what it holds, as text: the
                answer}, "else": the answer}``; no answer is no kind, or no
                such end. A shader's ``values`` are ``{the host's name for an
                input: the value of the family it holds}`` (``base_color``),
                or ``{"name": the value, "scale": what the host's number is
                multiplied by to state it}`` where the host keeps another
                unit: its ``props`` are those inputs' numbers, where the
                document states one and nothing feeds the input (a color is
                its three components).
            shader: The id of the node the material renders through, where a
                graph holds more than one of a shader's type; the others are
                then listed by their type. Absent: each is a shader.

        A node the table gives no kind is listed by its own type, so the walk
        names what it could not pass; so is an output its type's row does not
        name. A node with a ``tree`` (a group) is opened: its nodes are listed
        under its id (``wear/grime``) and its links joined to the graph's
        through the tree's input and output nodes. A link into a shader input
        the table names no channel for is left out and said in ``unread``;
        into one its row lists with no channel (``None``: an input the host
        feeds for itself, no map of the material), left out and not said.

        A component end is named by its own plug where the row names it (an
        image's red), else by the plug it is a component of: on a shader's
        input it is that input; on another node it is a lane of the node, read
        on its own (one node inverting two maps, a component each), or, where
        the node is fed whole, that component of what it gives. *document* is
        left as it was.
        """
        nodes: List[Dict[str, Any]] = []
        raw: List[Tuple[Any, ...]] = []
        kinds: Dict[str, Optional[str]] = {}
        entries: Dict[str, Mapping[str, Any]] = {}
        held: Dict[str, Mapping[str, Any]] = {}  # a node's own entry in the document
        owner: Dict[str, Optional[str]] = {}  # a tree's input or output node -> its group
        cls._open(document, table, "", None, shader, nodes, raw, kinds, entries, held, owner)
        # A shader's values: what its inputs hold, where nothing feeds them
        # (whole, or by a component).
        fed: Dict[str, set] = {}
        for _, _, _, dst, slot, in_part in raw:
            fed.setdefault(dst, set()).update((slot, in_part[0]) if in_part else (slot,))
        for stated in nodes:
            rows = (entries.get(stated["id"]) or {}).get("values")
            if stated.get("kind") == "shader" and rows:
                props = cls._props(held[stated["id"]], rows, fed.get(stated["id"], ()))
                if props:
                    stated["props"] = props

        opened = "(group)"
        feeds = {(dst, slot): (src, output, part) for src, output, part, dst, slot, _ in raw}
        outputs_of: Dict[str, List[str]] = {}
        for node_id, kind in kinds.items():
            if kind == cls.GROUP_OUTPUT and owner.get(node_id):
                outputs_of.setdefault(owner[node_id], []).append(node_id)

        def source(node_id: str, output: str, part: Any, depth: int = 0) -> Optional[Tuple[str, str, Any]]:
            """The node, output and component behind ``node_id``'s *output*, through any group."""
            kind = kinds.get(node_id)
            if depth > 64:
                return None
            if kind == opened:  # a group's output is what its tree's output node is fed
                for out_id in outputs_of.get(node_id, ()):
                    fed = feeds.get((out_id, output))
                    if fed:
                        return source(*fed, depth + 1)
                return None
            if kind == cls.GROUP_INPUT:  # a tree's input is what feeds its group's input of that name
                fed = feeds.get((owner.get(node_id), output))
                return source(*fed, depth + 1) if fed else None
            return node_id, output, part

        def named(node_id: str, names: str, name: str, part: Any) -> Tuple[Optional[str], bool, Optional[int]]:
            """``(this form's name, inverted, component)`` of an end: its own
            plug's where the row names it, else the plug's it is a component of."""
            row = (entries.get(node_id) or {}).get(names) or {}
            node = held.get(node_id) or {}
            own = cls._answer(node, row.get(name))
            component = None
            if own is None and part:
                own, component = cls._answer(node, row.get(part[0])), int(part[1])
            if isinstance(own, Mapping):
                return own.get("name"), bool(own.get("invert")), component
            return own, False, component

        steps = ("image", "shader", None)  # kinds with no lanes: a component of theirs is named outright
        ends: List[Tuple[Tuple[str, str, Optional[int]], bool, Tuple[str, str, Optional[int]], bool]] = []
        unread: List[str] = []
        for src, output, out_part, dst, slot, in_part in raw:
            if dst not in kinds or kinds[dst] in (opened, cls.GROUP_INPUT, cls.GROUP_OUTPUT):
                continue  # into no node, or a join: followed from the node it reaches
            found = source(src, output, out_part)
            if found is None:
                continue
            src, output, out_part = found
            given, into_inverse, lane = named(dst, "inputs", slot, in_part)
            if kinds.get(dst) == "shader":
                if given is None:
                    # One its row lists with no channel is set aside: fed by the host for itself.
                    if slot not in ((entries.get(dst) or {}).get("inputs") or {}):
                        unread.append(f"{slot}: no channel of a reading takes this input of the shader")
                    continue
                lane = None
            elif kinds.get(dst) in steps:
                lane = None
            out, from_inverse, component = named(src, "outputs", output, out_part)
            if out is None:
                if (entries.get(src) or {}).get("outputs"):
                    # An output its row does not name: no kind reads it.
                    unknown = f"{src}.{output}"
                    if unknown not in kinds:
                        kinds[unknown] = None
                        nodes.append({"id": unknown, "kind": f"{held[src].get('type')}.{output}"})
                    src, out, component = unknown, "out", None
                else:
                    out = output
            if kinds.get(src) == "image":
                component = None  # an image's components are outputs of their own
            ends.append(((src, out, component), from_inverse, (dst, slot if given is None else given, lane), into_inverse))

        lanes = {(dst, lane) for _, _, (dst, _, lane), _ in ends if lane is not None}
        listed = {node["id"]: node for node in nodes}
        links: List[Tuple[str, str, str, str]] = []

        def made(node_id: str, kind: str, like: Optional[str] = None) -> str:
            """A node the document does not hold, listed once."""
            if node_id not in listed:
                listed[node_id] = dict(listed[like], id=node_id) if like else {"id": node_id, "kind": kind}
                nodes.append(listed[node_id])
            return node_id

        for (src, out, component), from_inverse, (dst, slot, lane), into_inverse in ends:
            if component is not None:
                if (src, component) in lanes and src in listed:
                    src = made(f"{src}#{component}", "", like=src)
                else:  # fed whole: that component of what the node gives
                    split = made(f"{src}>{component}", "separate")
                    if (src, out, split, "in") not in links:
                        links.append((src, out, split, "in"))
                    src, out = split, "rgb"[component]
            if from_inverse:
                flipped = made(f"{src}~{out}", "invert")
                if (src, out, flipped, "in") not in links:
                    links.append((src, out, flipped, "in"))
                src, out = flipped, "out"
            if lane is not None:
                dst = made(f"{dst}#{lane}", "", like=dst)
            if into_inverse:
                flipped = made(f"{dst}~{slot}~{src}~{out}", "invert")
                links.append((src, out, flipped, "in"))
                src, out = flipped, "out"
            links.append((src, out, dst, slot))
        # A node's whole inputs are each of its lanes' too (a mix's factor).
        for node_id, lane in sorted(lanes, key=str):
            lane_id = f"{node_id}#{lane}"
            fed = {slot for _, _, dst, slot in links if dst == lane_id}
            links.extend(
                (src, out, lane_id, slot) for src, out, dst, slot in list(links) if dst == node_id and slot not in fed
            )
        graph: Dict[str, Any] = {"nodes": nodes, "links": links}
        if unread:
            graph["unread"] = unread
        return graph

    @classmethod
    def _open(cls, document, table, prefix, group, shader, nodes, raw, kinds, entries, held, owner) -> None:
        """List *document*'s nodes and links under *prefix*, its groups' too."""
        for node in document.get("nodes") or ():
            node_id = f"{prefix}{node.get('id')}"
            entry = table.get(node.get("type")) or {}
            entries[node_id], held[node_id] = entry, node
            if isinstance(node.get("tree"), Mapping):
                kinds[node_id] = "(group)"
                cls._open(node["tree"], table, f"{node_id}/", node_id, shader, nodes, raw, kinds, entries, held, owner)
                continue
            kind = cls._answer(node, entry.get("kind"))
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
            if kind == "shader" and entry.get("plain"):
                listed["plain"] = dict(entry["plain"])
            nodes.append(listed)
        for link in document.get("links") or ():
            raw.append(
                (
                    f"{prefix}{link.get('source')}",
                    link.get("output"),
                    link.get("output_of"),
                    f"{prefix}{link.get('target')}",
                    link.get("input"),
                    link.get("input_of"),
                )
            )

    # ------------------------------------------------------------- values
    @classmethod
    def inputs(
        cls,
        row: Optional[Mapping[str, Any]],
        props: Optional[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """What a shader's inputs hold for a reading's *props*, by the shader's
        row of a host's table: ``{the host's name for an input: its number}``,
        in the host's unit. The other way of what :meth:`graph` reads by the
        row's ``values``, so a value read and set by one row is the same number.

        Parameters:
            row: The shader's row (``{"values": ...}``, :meth:`graph`).
            props: A reading's values in its family's vocabulary.

        A value the row names no input for is left out, but for a weight of a
        color (base, emission): it goes into its color, which is what such a
        shader shows. Every
        input the row names for a value is listed (two names of one value: a
        host sets the one its version has). A color is three numbers; the
        host fits the number to the input (a scalar into a color fills it),
        and sets none a node feeds: a reading states no value on a channel
        one of its maps drives (:meth:`read`), and an input the host fed some
        other way is the host's to see.
        """
        rows = [(name, *cls._value_row(answer)) for name, answer in ((row or {}).get("values") or {}).items()]
        held = {value: cls._number(number) for value, number in (props or {}).items()}
        for weight_of, color_of in (("base_weight", "base_color"), ("emission_weight", "emission_color")):
            weight, color = held.get(weight_of), held.get(color_of)
            takes_weight = any(value == weight_of for _, value, _ in rows)
            if not takes_weight and isinstance(weight, float) and isinstance(color, list):
                held[color_of] = [component * weight for component in color]
        found: Dict[str, Any] = {}
        for name, value, scale in rows:
            number = held.get(value)
            if number is None or not scale:
                continue
            found[name] = [component / scale for component in number] if isinstance(number, list) else number / scale
        return found

    @classmethod
    def _props(cls, node: Mapping[str, Any], rows: Mapping[str, Any], fed) -> Dict[str, Any]:
        """The values *node* holds, by its row's ``values`` (*rows*): each
        input's number under the value it holds, less an input in *fed* (a
        node feeds it) and one the node states no number for; where two inputs
        hold one value, the first the row names."""
        stated = node.get("values") or {}
        props: Dict[str, Any] = {}
        for name, answer in rows.items():
            if name in fed or name not in stated:
                continue
            value, scale = cls._value_row(answer)
            number = cls._number(stated[name], scale)
            if value and number is not None:
                props.setdefault(value, number)
        return props

    @staticmethod
    def _value_row(answer: Any) -> Tuple[Optional[str], float]:
        """``(the family's value, the scale that states it)`` of one answer of
        a row's ``values``."""
        if isinstance(answer, Mapping):
            return answer.get("name"), float(answer.get("scale", 1.0))
        return answer, 1.0

    @staticmethod
    def _number(value: Any, scale: float = 1.0) -> Any:
        """*value* times *scale* as a reading states a number: a float, or a
        color's three; ``None`` for what is neither. A host may hand a
        compound back as a list of one, and a color with an alpha."""

        def is_number(item: Any) -> bool:
            return isinstance(item, (int, float)) and not isinstance(item, bool)

        if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
            value = value[0]
        if is_number(value):
            return float(value) * scale
        if isinstance(value, (list, tuple)) and len(value) >= 3 and all(is_number(item) for item in value[:3]):
            return [float(item) * scale for item in value[:3]]
        return None

    @classmethod
    def asks(cls, table: Mapping[str, Mapping[str, Any]]) -> Tuple[str, ...]:
        """The names *table*'s choices follow (each ``by``) and its shaders'
        values are read from (each of a row's ``values``), once each, sorted:
        what a host's listing of a node must state for :meth:`graph` to read
        it, where stating every value a node holds costs too much."""
        found = set()

        def within(answer: Any) -> None:
            if not isinstance(answer, Mapping):
                return
            if "by" in answer:
                found.add(str(answer["by"]))
                for held in (*(answer.get("when") or {}).values(), answer.get("else")):
                    within(held)

        for row in table.values():
            within(row.get("kind"))
            for names in ("outputs", "inputs"):
                for answer in (row.get(names) or {}).values():
                    within(answer)
            found.update(str(name) for name in row.get("values") or ())
        return tuple(sorted(found))

    @staticmethod
    def _answer(node: Mapping[str, Any], answer: Any) -> Any:
        """What a table's *answer* is for *node*: itself, or the one that
        follows what the node holds (``{"by", "when", "else"}``)."""
        if not isinstance(answer, Mapping) or "by" not in answer:
            return answer
        name = answer.get("by")
        value = (node.get("settings") or {}).get(name, (node.get("values") or {}).get(name))
        if value is None:
            return answer.get("else")
        return (answer.get("when") or {}).get(str(value), answer.get("else"))

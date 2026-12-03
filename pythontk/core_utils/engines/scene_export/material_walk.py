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
``mix`` (two inputs into one), a ``group`` (a host's sub-network whose one
image, ``file``, reaches its output; a dump that can open a group lists its
nodes instead) and the ``shader``, whose inputs are the logical channels of
:class:`~pythontk.MapRegistry`. A host's dump maps its own node types onto
these and names each output and input as :attr:`OUTPUTS` and :attr:`INPUTS`
do; a node it has no kind for it lists as it is, and the walk reports what
that node feeds as unread.

The walk goes from each input of the shader back to the image that drives it,
and states how the image reaches the channel in ``UsdUVTexture``'s terms: the
output read (through a ``separate``, or an image's own alpha) and a scale and
bias (an ``invert`` is -1 and 1; two cancel). A ``bump`` makes its height map
the ``bump`` channel, never the ``normal``. What it cannot state as one image
on one channel (a ``mix``, a kind it does not know, an input nothing feeds) it
lists in the reading's ``unread``, by channel, and states no map for.
"""

from typing import Any, Dict, List, Mapping, Optional, Tuple


class MaterialWalk:
    """Reads a material's graph, as data, into a ``MaterialReading``."""

    #: The abstract node kinds a graph is drawn in.
    KINDS = ("image", "separate", "invert", "normal_map", "bump", "mix", "group", "shader")

    #: The outputs a node of each kind has; a shader has none.
    OUTPUTS: Dict[str, Tuple[str, ...]] = {
        "image": ("rgb", "a"),
        "separate": ("r", "g", "b"),
        "invert": ("out",),
        "normal_map": ("out",),
        "bump": ("out",),
        "mix": ("out",),
        "group": ("out",),
        "shader": (),
    }

    #: The inputs a node of each kind takes; a shader's are logical channels.
    #: A bump's ``in`` is its height; its ``normal`` is a normal it perturbs.
    INPUTS: Dict[str, Tuple[str, ...]] = {
        "image": (),
        "separate": ("in",),
        "invert": ("in",),
        "normal_map": ("in",),
        "bump": ("in", "normal"),
        "mix": ("a", "b"),
        "group": (),
    }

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
        nodes = {n.get("id"): n for n in graph.get("nodes") or ()}
        feeds: Dict[Tuple[Any, str], Tuple[Any, str]] = {}
        shader_links: List[Tuple[Any, str, str]] = []
        for src, output, dst, slot in graph.get("links") or ():
            if (nodes.get(dst) or {}).get("kind") == "shader":
                shader_links.append((src, output, slot))
            else:
                feeds[(dst, slot)] = (src, output)

        maps: List[Dict[str, Any]] = []
        unread: List[str] = []
        for src, output, channel in shader_links:
            found = cls._trace(nodes, feeds, src, output, channel)
            if isinstance(found, str):
                unread.append(f"{channel}: {found}")
            else:
                maps.append(found)

        reading: Dict[str, Any] = {"name": name, "family": family, "maps": maps}
        if props:
            reading["props"] = dict(props)
        if unread:
            reading["unread"] = unread
        return reading

    @classmethod
    def _trace(cls, nodes, feeds, node_id, output: str, channel: str):
        """The map that drives *channel* through ``node_id``'s *output*: a
        ``MaterialMap``'s mapping, or a sentence saying why there is none."""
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
                if output == "a":
                    if component is not None:
                        return "a component of an image's alpha is no map"
                    stated["output"] = "a"
                elif component is not None:
                    stated["output"] = component
                if (scale, bias) != (1.0, 0.0):
                    stated["scale"], stated["bias"] = scale, bias
                return stated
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
                if (node_id, "in") in feeds:
                    channel, slot = "bump", "in"
                else:
                    slot = "normal"
            elif kind == "mix":
                return "two images mixed into one channel"
            else:
                return f"it passes through a node this reading has no kind for ({kind})"
            upstream = feeds.get((node_id, slot))
            if upstream is None:
                return "nothing feeds it"
            node_id, output = upstream

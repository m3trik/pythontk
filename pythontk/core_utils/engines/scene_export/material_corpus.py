# !/usr/bin/python
# coding=utf-8
"""The shading-graph cases every reader of a shading network is held to:
:class:`MaterialCorpus`.

A reader turns a host's shading network into a reading
(:class:`~pythontk.MaterialReading`). Several readers exist, in more than one
package, and they have drifted apart before: one followed a channel split
that another did not. So what a reader must find is stated once, here, as
data no host is named in: each case is a small graph of abstract nodes (an
``image``, a channel ``separate``, an ``invert``, a ``normal_map``, a
``bump``, a ``mix``, a ``multiply``, a ``pass``, a ``group``, the ``shader``)
with the maps a correct reading holds for it. An image its host reads as
data, not as color, says so (``data``). A host supplies only a builder that makes the case in
its own nodes; every reader is then run over what the builder made and judged
by one rule (:meth:`MaterialCorpus.verdict`).

A case's ``needs`` names what a host must have to build it (``group``: node
groups; ``packed``: an image stored inside the scene file; ``tiles``: tiled
images; ``split``: a channel-split node of its own, where a host whose scalar
inputs are always fed by one component of an image cannot tell "another
component" from "the whole image"); a host without one leaves the case out.
"""

import os
import struct
import zlib
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk


def _case(
    name: str,
    about: str,
    nodes: Sequence[Tuple[str, str, Dict[str, Any]]],
    links: Sequence[Tuple[str, str, str, str]],
    expect: Sequence[Dict[str, Any]],
    unread: Sequence[str] = (),
    needs: Sequence[str] = (),
) -> Dict[str, Any]:
    return {
        "name": name,
        "about": about,
        "nodes": [{"id": i, "kind": kind, **extra} for i, kind, extra in nodes],
        "links": [tuple(link) for link in links],
        "expect": [dict(e) for e in expect],
        "unread": list(unread),
        "needs": tuple(needs),
    }


_SURFACE = ("surface", "shader", {})


class MaterialCorpus:
    """Shading-graph cases, their expected readings, and the rule that judges
    what a reader stated."""

    #: The form a case's graph is drawn in is the walk's own (``MaterialWalk``):
    #: its node kinds, and each kind's outputs and inputs.
    KINDS = MaterialWalk.KINDS
    OUTPUTS = MaterialWalk.OUTPUTS
    INPUTS = MaterialWalk.INPUTS

    #: What a host may or may not be able to build.
    FEATURES = ("group", "packed", "tiles", "split")

    #: The token a tiled image's path holds in place of its tile number.
    TILE_TOKEN = "<UDIM>"

    CASES: Tuple[Dict[str, Any], ...] = (
        _case(
            "whole_image",
            "An image drives base color with all of itself.",
            [("tex", "image", {"file": "T_BaseColor.png"}), _SURFACE],
            [("tex", "rgb", "surface", "baseColor")],
            [{"channel": "baseColor", "file": "T_BaseColor.png"}],
        ),
        _case(
            "color_and_alpha",
            "One image: its color drives base color, its alpha drives opacity.",
            [("tex", "image", {"file": "T_Cutout.png"}), _SURFACE],
            [("tex", "rgb", "surface", "baseColor"), ("tex", "a", "surface", "opacity")],
            [
                {"channel": "baseColor", "file": "T_Cutout.png"},
                {"channel": "opacity", "file": "T_Cutout.png", "output": "a"},
            ],
        ),
        _case(
            "normal_map",
            "An image drives the normal through a normal-map node.",
            [("tex", "image", {"file": "T_Normal.png"}), ("nrm", "normal_map", {}), _SURFACE],
            [("tex", "rgb", "nrm", "in"), ("nrm", "out", "surface", "normal")],
            [{"channel": "normal", "file": "T_Normal.png"}],
        ),
        _case(
            "bump",
            "A height image drives the normal through a bump node: a bump, not a normal map.",
            [("tex", "image", {"file": "T_Height.png"}), ("bmp", "bump", {}), _SURFACE],
            [("tex", "rgb", "bmp", "in"), ("bmp", "out", "surface", "normal")],
            [{"channel": "bump", "file": "T_Height.png"}],
        ),
        _case(
            "bump_over_a_normal_map",
            "A height image details a normal map through a bump: two maps, the bump and the normal under it.",
            [
                ("hgt", "image", {"file": "T_Detail_Height.png"}),
                ("tex", "image", {"file": "T_Under_Normal.png"}),
                ("nrm", "normal_map", {}),
                ("bmp", "bump", {}),
                _SURFACE,
            ],
            [
                ("hgt", "rgb", "bmp", "in"),
                ("tex", "rgb", "nrm", "in"),
                ("nrm", "out", "bmp", "normal"),
                ("bmp", "out", "surface", "normal"),
            ],
            [
                {"channel": "bump", "file": "T_Detail_Height.png"},
                {"channel": "normal", "file": "T_Under_Normal.png"},
            ],
        ),
        _case(
            "packed_by_channel",
            "A packed image, split: its green drives roughness, its blue drives metallic.",
            [("tex", "image", {"file": "T_Packed_ORM.png"}), ("split", "separate", {}), _SURFACE],
            [
                ("tex", "rgb", "split", "in"),
                ("split", "g", "surface", "roughness"),
                ("split", "b", "surface", "metallic"),
            ],
            [
                {"channel": "roughness", "file": "T_Packed_ORM.png", "output": "g"},
                {"channel": "metallic", "file": "T_Packed_ORM.png", "output": "b"},
            ],
        ),
        _case(
            "another_component",
            "A split image whose red drives roughness: not the layout a packed map has by convention.",
            [("tex", "image", {"file": "T_Masks.png"}), ("split", "separate", {}), _SURFACE],
            [("tex", "rgb", "split", "in"), ("split", "r", "surface", "roughness")],
            [{"channel": "roughness", "file": "T_Masks.png", "output": "r"}],
            needs=("split",),
        ),
        _case(
            "inverted",
            "A gloss image drives roughness through an invert.",
            [("tex", "image", {"file": "T_Gloss.png"}), ("inv", "invert", {}), _SURFACE],
            [("tex", "rgb", "inv", "in"), ("inv", "out", "surface", "roughness")],
            [{"channel": "roughness", "file": "T_Gloss.png", "scale": -1.0, "bias": 1.0}],
        ),
        _case(
            "one_image_two_channels",
            "One image drives base color and roughness, each with all of itself.",
            [("tex", "image", {"file": "T_Shared.png"}), _SURFACE],
            [("tex", "rgb", "surface", "baseColor"), ("tex", "rgb", "surface", "roughness")],
            [
                {"channel": "baseColor", "file": "T_Shared.png"},
                {"channel": "roughness", "file": "T_Shared.png"},
            ],
        ),
        _case(
            "mixed",
            "Two images mixed into base color: no reading states a map for it; it is unread.",
            [
                ("a", "image", {"file": "T_MixA.png"}),
                ("b", "image", {"file": "T_MixB.png"}),
                ("blend", "mix", {}),
                _SURFACE,
            ],
            [("a", "rgb", "blend", "a"), ("b", "rgb", "blend", "b"), ("blend", "out", "surface", "baseColor")],
            [],
            unread=("baseColor",),
        ),
        _case(
            "tinted",
            "An image mixed with a constant (a tint, a factor) drives base color: the image is the map.",
            [("tex", "image", {"file": "T_Tinted.png"}), ("blend", "mix", {}), _SURFACE],
            [("tex", "rgb", "blend", "a"), ("blend", "out", "surface", "baseColor")],
            [{"channel": "baseColor", "file": "T_Tinted.png"}],
        ),
        _case(
            "occlusion_into_base_color",
            "An occlusion image multiplied into base color, as a shader with no occlusion input is given one: "
            "two maps, told by which image the host reads as data.",
            [
                ("tex", "image", {"file": "T_Occluded_BaseColor.png"}),
                ("ao", "image", {"file": "T_Occluded_AO.png", "data": True}),
                ("occ", "multiply", {}),
                _SURFACE,
            ],
            [("tex", "rgb", "occ", "a"), ("ao", "rgb", "occ", "b"), ("occ", "out", "surface", "baseColor")],
            [
                {"channel": "baseColor", "file": "T_Occluded_BaseColor.png"},
                {"channel": "ambientOcclusion", "file": "T_Occluded_AO.png"},
            ],
        ),
        _case(
            "packed_occlusion",
            "A packed image: its red multiplied into base color, its green driving roughness, its blue metallic.",
            [
                ("tex", "image", {"file": "T_Lit_BaseColor.png"}),
                ("orm", "image", {"file": "T_Lit_ORM.png", "data": True}),
                ("split", "separate", {}),
                ("occ", "multiply", {}),
                _SURFACE,
            ],
            [
                ("tex", "rgb", "occ", "a"),
                ("orm", "rgb", "split", "in"),
                ("split", "r", "occ", "b"),
                ("occ", "out", "surface", "baseColor"),
                ("split", "g", "surface", "roughness"),
                ("split", "b", "surface", "metallic"),
            ],
            [
                {"channel": "baseColor", "file": "T_Lit_BaseColor.png"},
                {"channel": "roughness", "file": "T_Lit_ORM.png", "output": "g"},
                {"channel": "metallic", "file": "T_Lit_ORM.png", "output": "b"},
                {"channel": "ambientOcclusion", "file": "T_Lit_ORM.png", "output": "r"},
            ],
        ),
        _case(
            "through_a_pass",
            "An image drives base color through a node that hands it on (a reroute, a correction).",
            [("tex", "image", {"file": "T_Passed.png"}), ("via", "pass", {}), _SURFACE],
            [("tex", "rgb", "via", "in"), ("via", "out", "surface", "baseColor")],
            [{"channel": "baseColor", "file": "T_Passed.png"}],
        ),
        _case(
            "lobe",
            "An image drives a lobe the delivery model has no role for: the coat's weight.",
            [("tex", "image", {"file": "T_Coat.png"}), _SURFACE],
            [("tex", "rgb", "surface", "coat")],
            [{"channel": "coat", "file": "T_Coat.png"}],
        ),
        _case(
            "tiled",
            "A tiled image (two tiles) drives base color: one map, named by its tile token.",
            [("tex", "image", {"file": "T_Tiled.<UDIM>.png", "tiles": (1001, 1002)}), _SURFACE],
            [("tex", "rgb", "surface", "baseColor")],
            [{"channel": "baseColor", "file": "T_Tiled.<UDIM>.png"}],
            needs=("tiles",),
        ),
        _case(
            "in_a_group",
            "The image sits inside a node group whose output drives base color.",
            [("grp", "group", {"file": "T_Grouped.png"}), _SURFACE],
            [("grp", "out", "surface", "baseColor")],
            [{"channel": "baseColor", "file": "T_Grouped.png"}],
            needs=("group",),
        ),
        _case(
            "packed_in_the_file",
            "The image is stored inside the scene file, with no file of its own on disk.",
            [("tex", "image", {"file": "T_Stored.png", "packed": True}), _SURFACE],
            [("tex", "rgb", "surface", "baseColor")],
            [{"channel": "baseColor", "file": "T_Stored.png"}],
            needs=("packed",),
        ),
    )

    # ------------------------------------------------------------ the cases
    @classmethod
    def names(cls, features: Optional[Iterable[str]] = None) -> List[str]:
        """The cases' names, in order: all of them, or those a host with
        *features* (of :attr:`FEATURES`) can build."""
        have = None if features is None else set(features)
        return [c["name"] for c in cls.CASES if have is None or set(c["needs"]) <= have]

    @classmethod
    def case(cls, name: str) -> Dict[str, Any]:
        """The case called *name*.

        Raises:
            KeyError: No case has that name.
        """
        for found in cls.CASES:
            if found["name"] == name:
                return found
        raise KeyError(f"{name!r} is no case of the corpus (known: {', '.join(cls.names())}).")

    @classmethod
    def images(cls, case: Mapping[str, Any]) -> Dict[str, List[str]]:
        """``{the file a node names: the files on disk it stands for}``: itself,
        or one per tile where it holds :attr:`TILE_TOKEN`."""
        found: Dict[str, List[str]] = {}
        for node in case["nodes"]:
            name = node.get("file")
            if not name:
                continue
            tiles = node.get("tiles") or ()
            found[name] = [name.replace(cls.TILE_TOKEN, str(t)) for t in tiles] if tiles else [name]
        return found

    @classmethod
    def write_images(cls, case: Mapping[str, Any], folder: str) -> Dict[str, str]:
        """Write every image *case* names into *folder* as a 4 x 4 PNG (a tiled
        one as a file per tile), each a color of its own.

        Returns:
            ``{file name on disk: its path}``, in the case's order.
        """
        os.makedirs(folder, exist_ok=True)
        written: Dict[str, str] = {}
        for files in cls.images(case).values():
            for name in files:
                path = os.path.join(folder, name)
                seed = zlib.crc32(name.encode("utf-8"))
                rgba = bytes(((seed >> 16) & 0xFF, (seed >> 8) & 0xFF, seed & 0xFF, 255))
                with open(path, "wb") as fh:
                    fh.write(cls._png(rgba, 4))
                written[name] = path
        return written

    @staticmethod
    def _png(rgba: bytes, size: int) -> bytes:
        """A *size* x *size* PNG of one color, written by hand: a host's
        builder writes the case images inside the host, whose Python need not
        carry Pillow, and one color needs only the format's three chunks."""

        def chunk(kind: bytes, data: bytes) -> bytes:
            body = kind + data
            return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

        header = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
        rows = (b"\x00" + rgba * size) * size
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")

    # ------------------------------------------------------------ its own check
    @classmethod
    def problems(cls, cases: Optional[Iterable[Mapping[str, Any]]] = None) -> List[str]:
        """What is wrong with the corpus itself (or with *cases*), a line each:
        a name twice, a node of no kind, a link naming a node or a socket that
        is not there, an expectation on a channel no link reaches."""
        found: List[str] = []
        seen = set()
        for case in cls.CASES if cases is None else cases:
            name = case.get("name")
            if name in seen:
                found.append(f"{name}: named twice")
            seen.add(name)
            kinds = {}
            for node in case.get("nodes") or ():
                if node.get("kind") not in cls.KINDS:
                    found.append(f"{name}: node {node.get('id')!r} is of no kind ({node.get('kind')!r})")
                kinds[node.get("id")] = node.get("kind")
                if node.get("kind") in ("image", "group") and not node.get("file"):
                    found.append(f"{name}: node {node.get('id')!r} names no file")
            reached = set()
            for src, output, dst, slot in case.get("links") or ():
                if src not in kinds or dst not in kinds:
                    found.append(f"{name}: a link names a node that is not there ({src} -> {dst})")
                    continue
                if output not in cls.OUTPUTS.get(kinds[src], ()):
                    found.append(f"{name}: {src} ({kinds[src]}) has no output {output!r}")
                if kinds[dst] == "shader":
                    reached.add(slot)
                elif slot not in cls.INPUTS.get(kinds[dst], ()):
                    found.append(f"{name}: {dst} ({kinds[dst]}) has no input {slot!r}")
            for wanted in list(case.get("expect") or ()) + [{"channel": c} for c in case.get("unread") or ()]:
                channel = wanted.get("channel")
                # A bump reaches the shader's normal input, and an occlusion its base
                # color's: the channel is what the path makes it.
                through = {"bump": "normal", **{made: of for of, made in MaterialWalk.MULTIPLIED.items()}}
                if channel not in reached and through.get(channel) not in reached:
                    found.append(f"{name}: expects {channel!r}, which no link reaches")
            if set(case.get("needs") or ()) - set(cls.FEATURES):
                found.append(f"{name}: needs a feature that is none of {cls.FEATURES}")
        return found

    # ------------------------------------------------------------ the rule
    @classmethod
    def verdict(
        cls, case: Mapping[str, Any], stated: Union[Mapping[str, Any], Iterable[Mapping[str, Any]]]
    ) -> Dict[str, Any]:
        """What a reader stated is worth against *case*.

        Parameters:
            case: A corpus case.
            stated: ``{channel: file}``, which says which file drives a channel
                and no more; or a reading's ``maps``, each then held to its
                path too (the output read, a scale, a bias).

        Files are compared by name, case ignored.

        Returns:
            ``{"result", "missing", "wrong", "extra", "path"}``: ``reads``
            (every expected map and nothing else), ``partly`` (some, none
            wrong), ``one tile`` (a tiled image named by a single tile's
            file), ``nothing`` (maps were expected and none stated), ``wrong``
            (a channel on another file, a channel that should hold none, or a
            map on its file by another path); and the channels each way.
        """

        def key(path: Any) -> str:
            return os.path.basename(str(path).replace("\\", "/")).casefold()

        def route(entry: Mapping[str, Any]) -> Dict[str, Any]:
            return {k: entry[k] for k in ("output", "scale", "bias") if entry.get(k) is not None}

        expected = {e["channel"]: key(e["file"]) for e in case["expect"]}
        routes = {}
        if not isinstance(stated or {}, Mapping):
            routes = {str(m["channel"]): route(m) for m in stated}
            stated = {m["channel"]: m.get("file") for m in stated}
        given = {str(c): key(f) for c, f in (stated or {}).items() if f}
        tile = {
            c: [key(f) for f in cls.images(case).get(e["file"], [])]
            for c, e in ((e["channel"], e) for e in case["expect"])
            if cls.TILE_TOKEN in e["file"]
        }
        missing = sorted(c for c in expected if c not in given)
        extra = sorted(c for c in given if c not in expected)
        single = sorted(c for c in expected if c in given and given[c] != expected[c] and given[c] in tile.get(c, ()))
        wrong = sorted(c for c in expected if c in given and given[c] != expected[c] and c not in single)
        path = sorted(
            e["channel"]
            for e in case["expect"]
            if e["channel"] in routes and e["channel"] not in wrong and routes[e["channel"]] != route(e)
        )
        if wrong or extra or path:
            result = "wrong"
        elif single:
            result = "one tile"
        elif not missing:
            result = "reads"
        elif len(missing) == len(expected):
            result = "nothing"
        else:
            result = "partly"
        return {"result": result, "missing": missing, "wrong": wrong, "extra": extra, "path": path}

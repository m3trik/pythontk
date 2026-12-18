# !/usr/bin/python
# coding=utf-8
"""What the materials of a ``.ma`` are, read from its text (:class:`MaMaterials`)."""

import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk
from pythontk.core_utils.engines.textures.uv_placement import UvPlacement
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shaders import MaShaders
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.tiled_path import TiledPath
from pythontk.file_utils.workspace import Workspace

# Nodes that hand on what they are given, by the input and the outputs that do
# it: the corrections no reading states, and a projection of the image.
_PASS_NODES: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "gammaCorrect": ("value", ("outValue",)),
    "luminance": ("value", ("outValue",)),
    "clamp": ("input", ("output",)),
    "colorCorrect": ("inColor", ("outColor",)),
    "aiColorCorrect": ("input", ("outColor",)),
    "remapHsv": ("color", ("outColor",)),
    "remapColor": ("color", ("outColor",)),
    "remapValue": ("inputValue", ("outValue", "outColor")),
    "projection": ("image", ("outColor",)),
    "stencil": ("image", ("outColor",)),
}

# A file node's alpha: the image's own, or its gray value where the node
# derives alpha from luminance (an image with no alpha channel).
_ALPHA = {"by": "alphaIsLuminance", "when": {"True": "rgb"}, "else": "a"}

# The channels a ShaderFX sampler reads from its texture's red, though its
# slot binds the whole image (``MaShaders``: a ``TEX_*`` slot samples only
# through its compound plug).
_SAMPLER_SCALARS = ("roughness", "metallic", "ambientOcclusion", "opacity")

# Inputs fed for the shader's own sake, which are no map of the material: a
# ShaderFX graph's lighting lookups, and the attributes the engine parks a
# packed image on so an FBX writer keeps it (``GameShader``).
_SET_ASIDE: Dict[str, Tuple[str, ...]] = {
    "StingrayPBS": ("TEX_global_diffuse_cube", "TEX_global_specular_cube", "TEX_brdf_lut"),
    **{
        node_type: ("Metallic_Smoothness_Map", "ORM_Map", "MSAO_Map")
        for node_type in ("standardSurface", "aiStandardSurface", "openPBRSurface")
    },
}


def _shader_rows() -> Dict[str, Dict[str, Any]]:
    """Each shader type ``MaShaders`` declares, as a row of the walk's
    table: its slots by logical channel (the alternates a node may carry
    instead too), a slot declared on ``outTransparency`` as the inverse of the
    opacity it holds, the scalars it reads a plain map of from the red, a
    channel it samples off another slot's image by a selector
    (``MaShaders.SELECTED_SOURCES``: that slot then holds both
    channels, and the channel's own slots are passed by), the
    inputs set aside (``None``: no channel, and nothing to say of them), and
    the attributes that hold its values (``MaShaders.value_attrs``),
    one kept in another unit with its scale (``VALUE_SCALES``)."""
    rows: Dict[str, Dict[str, Any]] = {}
    for node_type, attrs in MaShaders.SHADER_ATTRS.items():
        slots = [(channel, slot) for channel, slot in attrs._asdict().items() if slot]
        slots += [
            (channel, slot)
            for (kind, channel), alternates in MaShaders.SLOT_ALTERNATES.items()
            if kind == node_type
            for slot in alternates
        ]
        inputs: Dict[str, Any] = {}
        plain: Dict[str, str] = {}
        for channel, (attr, plug) in slots:
            inputs[attr] = {"name": channel, "invert": True} if plug == "outTransparency" else channel
            if plug == "outColorR" or (attr.startswith("TEX_") and channel in _SAMPLER_SCALARS):
                plain[channel] = "r"
        for (kind, channel), (selector, selects, slot, output) in MaShaders.SELECTED_SOURCES.items():
            if kind != node_type:
                continue
            chosen = str(selects)
            for attr, answer in list(inputs.items()):
                if answer == channel:
                    inputs[attr] = {"by": selector, "when": {chosen: None}, "else": channel}
            inputs[slot] = [inputs[slot], {"by": selector, "when": {chosen: {"name": channel, "output": output}}}]
        inputs.update(dict.fromkeys(_SET_ASIDE.get(node_type, ())))
        rows[node_type] = {"kind": "shader", "inputs": inputs, "plain": plain}
        values = MaShaders.value_attrs(node_type)
        scales = MaShaders.VALUE_SCALES.get(node_type, {})
        if values:
            rows[node_type]["values"] = {
                attr: {"name": value, "scale": scales[value]} if value in scales else value
                for attr, value in values.items()
            }
    return rows


class MaMaterials:
    """The materials of a ``.ma``, each read into what a hand-off states of it.

    Example:
        >>> scene = MaTextScene(MaText.load("O:/prop.ma"))
        >>> MaMaterials(scene, "O:/prop.ma").entry(scene.named("brass")[0], ["door"])
        {"name": "brass", "maps": [{"channel": "baseColor", "file": ...}], ...}

    Parameters:
        scene: The text.
        path: The file it was read from: its project is where the images named relative to
            one are.
    """

    #: Maya's node types in the walk's terms (``MaterialWalk.graph``):
    #: what each is, and its plugs by the walk's names. A file's alpha is its
    #: gray value where the node
    #: derives it from luminance, and its ``outTransparency`` the inverse of
    #: that; a ``bump2d`` is a normal map in either tangent mode, else a bump;
    #: a ``blendColors`` is its one image's map, and so is a ``multiplyDivide``
    #: that multiplies (or Arnold's ``aiMultiply``), but into the base color:
    #: there the image Maya reads as
    #: data (a file node in ``Raw``) is the occlusion a surface shader has no
    #: input for, and what the multiply's other input holds is the color under
    #: it (its ``values``); a shader reads a plain scalar map from its red, and an
    #: input of its own that it lists with no channel is no map of the material.
    #: A StingrayPBS whose ``use_opacity_map`` is 1 reads its opacity off the
    #: color map's alpha: its color slot then holds both channels.
    #: A shader's ``values`` are the attributes that hold what a reading states
    #: of it beside its maps, read and set by this one row.
    NODE_TABLE: Dict[str, Dict[str, Any]] = {
        "file": {
            "kind": "image",
            "outputs": {
                "outColor": "rgb",
                "outColorR": "r",
                "outColorG": "g",
                "outColorB": "b",
                "outAlpha": _ALPHA,
                "outTransparency": {
                    "by": "alphaIsLuminance",
                    "when": {"True": {"name": "rgb", "invert": True}},
                    "else": {"name": "a", "invert": True},
                },
            },
            "data": {"by": "colorspace", "when": {"Raw": True}},
        },
        "reverse": {"kind": "invert", "inputs": {"input": "in"}, "outputs": {"output": "out"}},
        "bump2d": {
            "kind": {"by": "bumpInterp", "when": {"1": "normal_map", "2": "normal_map"}, "else": "bump"},
            "inputs": {"bumpValue": "in", "normalCamera": "normal"},
            "outputs": {"outNormal": "out"},
        },
        "aiNormalMap": {"kind": "normal_map", "inputs": {"input": "in"}, "outputs": {"outValue": "out"}},
        "blendColors": {
            "kind": "mix",
            "inputs": {"color1": "a", "color2": "b", "blender": "factor"},
            "outputs": {"output": "out"},
        },
        "multiplyDivide": {
            "kind": {"by": "operation", "when": {"1": "multiply"}},
            "inputs": {"input1": "a", "input2": "b"},
            "outputs": {"output": "out"},
            "values": {"input1": "a", "input2": "b"},
        },
        "aiMultiply": {
            "kind": "multiply",
            "inputs": {"input1": "a", "input2": "b"},
            "outputs": {"outColor": "out"},
            "values": {"input1": "a", "input2": "b"},
        },
        **{
            node_type: {"kind": "pass", "inputs": {taken: "in"}, "outputs": {given: "out" for given in gives}}
            for node_type, (taken, gives) in _PASS_NODES.items()
        },
        **_shader_rows(),
    }

    #: What the table's choices follow and its shaders' values are read from:
    #: the attributes a listing states of a node.
    ASKED: Tuple[str, ...] = MaterialWalk.asks(NODE_TABLE)

    #: What a placement does beside tiling, turning and moving (``UvPlacement``): each at rest.
    UNPLACED: Dict[str, Any] = {
        "coverage": (1.0, 1.0),
        "translateFrame": (0.0, 0.0),
        "rotateFrame": 0.0,
        "mirrorU": False,
        "mirrorV": False,
        "wrapU": True,
        "wrapV": True,
        "stagger": False,
    }
    #: An image that ships with Maya (the lookups a StingrayPBS reads): no file of the scene's.
    BUNDLED = re.compile(r"[/\\](?:autodesk[/\\]maya\d*|maya\.app)[/\\]", re.IGNORECASE)

    def __init__(self, scene: MaTextScene, path: Optional[str] = None):
        self.scene, self.text = scene, scene.scene
        self.project = Workspace.for_scene(path) if path else None
        self._order = {channel: i for i, channel in enumerate(MaShaders.logical_channels())}

    # ------------------------------------------------------------------ what is stated
    def entry(self, shader: MaNode, objects: Optional[Iterable[str]] = None, name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The entry a hand-off holds for *shader* (``MaterialReading.entry``); ``None`` where
        there is nothing to state: no map, no file, no value.

        Parameters:
            objects: The objects that wear it, by the names they are handed over by.
            name: What it is handed over as; its own by default.
        """
        reading = dict(self.reading(shader), name=name or shader.name)
        files = [self.file(node) for node in self.network(shader) if node.type == "file"]
        files = [file for file in files if file and not self.BUNDLED.search(file)]
        if not (reading["maps"] or files or reading.get("props")):
            return None
        left = [line for node in self.network(shader) if node.type == "place2dTexture" for line in self._unplaced(node)]
        if left:
            reading["unread"] = [*(reading.get("unread") or ()), *left]
        return MaterialReading.entry(reading, files=files, objects=objects, shader_type=shader.type)

    def reading(self, shader: MaNode) -> Dict[str, Any]:
        """*shader* read into a ``MaterialReading``'s mapping, its maps in the order of
        ``MaShaders.logical_channels``; no maps of a type the table does not hold."""
        reading = MaterialWalk.read(self.graph(shader), name=shader.name)
        reading["maps"].sort(key=lambda stated: self._order.get(stated["channel"], len(self._order)))
        return reading

    def graph(self, shader: MaNode) -> Dict[str, Any]:
        """*shader*'s network in the form ``MaterialWalk`` reads."""
        if shader.type not in MaShaders.SHADER_ATTRS:
            return {"nodes": [], "links": []}
        nodes = self.network(shader)
        document = {
            "nodes": [self._listed(node) for node in nodes],
            "links": [link for node in nodes for link in self._links(node)],
        }
        return MaterialWalk.graph(document, self.NODE_TABLE, shader=self.scene.name(shader))

    # ------------------------------------------------------------------ the network
    def network(self, shader: MaNode) -> List[MaNode]:
        """*shader* and every node that feeds it, the nearest first."""
        found: Dict[int, MaNode] = {}
        going = [shader]
        while going:
            node = going.pop(0)
            if node.id not in found:
                found[node.id] = node
                going += [self.text.nodes[uid] for plug, (uid, _out) in node.sources.items() if not self._is_reference(node, plug)]
        return list(found.values())

    def _is_reference(self, node: MaNode, plug: str) -> bool:
        return (self.text.row(node, MaText.leaf(plug)) or ("", ""))[1] == "message"

    def _listed(self, node: MaNode) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": self.scene.name(node), "type": node.type}
        held = {attr: self.scene.get(node, attr) for attr in self.ASKED if self.text.row(node, attr)}
        if held:
            out["values"] = held
        if node.type == "file":
            out["image"] = {"colorspace": self.scene.get(node, "colorSpace") or "", "file": self.file(node)}
            placed = self._placed(node).stated()
            if placed:
                out["image"]["uv"] = placed
        return out

    def _placed(self, node: MaNode) -> UvPlacement:
        """How the image of the ``file`` *node* lies: by the placement it takes its UVs
        from, else by its own values, and on the UV set a chooser names."""
        source = node.sources.get("uvCoord")
        held = self.text.nodes[source[0]] if source else node
        if held.type not in ("place2dTexture", "file"):
            return UvPlacement()
        placed = UvPlacement.from_centered(*(self.scene.get(held, attr) for attr in ("repeatUV", "offset", "rotateUV")))
        source = held.sources.get("uvCoord")
        chooser = self.text.nodes[source[0]] if source and held is not node else None
        if chooser is not None and chooser.type == "uvChooser":
            named = next((end for plug, end in chooser.sources.items() if plug.startswith("uvSets")), None)
            if named:
                placed = placed._replace(uv_set=str(self.scene.get(self.text.nodes[named[0]], named[1]) or ""))
        return placed

    def _unplaced(self, node: MaNode) -> List[str]:
        """What the ``place2dTexture`` *node* does to its images that a reading has no word for."""
        held = {attr: self.scene.get(node, attr) for attr in self.UNPLACED}
        held = {attr: tuple(value) if isinstance(value, (list, tuple)) else value for attr, value in held.items()}
        return [f"{self.scene.name(node)}.{attr} is left out" for attr, plain in self.UNPLACED.items() if held[attr] not in (None, plain)]

    def _links(self, node: MaNode) -> List[Dict[str, Any]]:
        """What is wired into *node*, past the nodes Maya puts between two units."""
        out: List[Dict[str, Any]] = []
        for plug, (uid, given) in node.sources.items():
            source = self.text.nodes[uid]
            while source.type == "unitConversion" and "input" in source.sources:
                uid, given = source.sources["input"]
                source = self.text.nodes[uid]
            if self._is_reference(node, plug):
                continue
            link = {"source": self.scene.name(source), "output": given, "target": self.scene.name(node), "input": plug}
            for key, end, attr in (("output_of", source, given), ("input_of", node, plug)):
                part = self._component(end, attr)
                if part:
                    link[key] = part
            out.append(link)
        return out

    def _component(self, node: MaNode, plug: str) -> Optional[List[Any]]:
        """``[the plug, which component]`` where *plug* is one component of a color or a
        vector (``outColorG`` is ``["outColor", 1]``)."""
        leaf = MaText.leaf(plug)
        row = self.text.row(node, leaf)
        above = row and row[3]
        if not above or not (self.text.row(node, above) or ("", ""))[1].startswith("3"):
            return None
        return [plug[: -len(leaf)] + above, self.text.children_of(node, above).index(leaf)]

    # ------------------------------------------------------------------ its files
    def file(self, node: MaNode) -> str:
        """The image a ``file`` node reads, as this machine opens it: where the file names it,
        else in its own project (the root first, then its image folder, as Maya looks)."""
        said = os.path.expandvars(str(self.scene.get(node, "fileTextureName") or "")).replace("\\", "/")
        if not said:
            return ""
        whole = os.path.isabs(said)
        # ``<project>//<file in it>``: what Maya writes of a file of the project's.
        inside = said.partition("//")[2] if whole else said
        if self.project is None or (whole and (not inside or TiledPath.tiles(said))):
            return self._plain(said)
        tries = [self._plain(os.path.join(folder, inside)) for folder in (self.project.root, self.project.source_images_dir)]
        return next((path for path in tries if TiledPath.tiles(path)), self._plain(said) if whole else tries[0])

    @staticmethod
    def _plain(path: str) -> str:
        return os.path.abspath(path).replace("\\", "/") if os.path.isabs(path) else path

    # ------------------------------------------------------------------ all of them
    def sections(self, worn: Mapping[str, Iterable[MaNode]]) -> Tuple[List[Dict[str, Any]], List[str]]:
        """``(entries, names)``: the entry of each material that has one, and every material
        *worn* (``{object: its materials}``), whichever has an entry or none."""
        objects: Dict[int, List[str]] = {}
        for wearer, shaders in worn.items():
            for shader in shaders:
                held = objects.setdefault(shader.id, [])
                if wearer not in held:
                    held.append(wearer)
        shaders = [self.text.nodes[uid] for uid in objects]
        entries = [self.entry(shader, objects[shader.id]) for shader in shaders]
        return [entry for entry in entries if entry], [shader.name for shader in shaders]

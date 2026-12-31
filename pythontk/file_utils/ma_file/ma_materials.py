# !/usr/bin/python
# coding=utf-8
"""What the materials of a ``.ma`` are, read from its text (:class:`MaMaterials`)."""

import math
import os
import re
from types import MappingProxyType
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.rig_graph.rig_model import RigNode
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk
from pythontk.core_utils.engines.textures.image_sequence import ImageSequence
from pythontk.core_utils.engines.textures.uv_placement import UvPlacement
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_sequences import MaSequences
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
# derives alpha from luminance (an image with no alpha channel), which its alpha's gain
# and offset are of, as its color's are not.
_ALPHA = {"by": "alphaIsLuminance", "when": {"True": "gray"}, "else": "a"}
_CLEAR = {"by": "alphaIsLuminance", "when": {"True": {"name": "gray", "invert": True}}, "else": {"name": "a", "invert": True}}


def _inverted(plain: Any, turned: Any) -> Dict[str, Any]:
    """An output of a file node: *plain*, or *turned* where its *Invert* is on."""
    return {"by": "invert", "when": {"True": turned}, "else": plain}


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
        node_type: ("Metallic_Smoothness_Map", "ORM_Map", "MSAO_Map", "MRAO_Map")
        for node_type in ("standardSurface", "aiStandardSurface", "openPBRSurface")
    },
}


#: Maya's classic shaders' own attributes in the ``pbr`` family's words, which
#: ``MaShaders.value_attrs`` leaves to an FBX: ``{shader type: a row's values}``.
_LAMBERT: Dict[str, Any] = {
    "color": "base_color",
    "diffuse": "base_weight",
    "incandescence": "emission_color",
    "transparency": {"name": "opacity", "form": "inverse"},
}
_CLASSIC: Dict[str, Dict[str, Any]] = {
    "lambert": _LAMBERT,
    "blinn": {**_LAMBERT, "specularColor": "specular_color", "eccentricity": "roughness"},
    "phong": {**_LAMBERT, "specularColor": "specular_color", "cosinePower": {"name": "roughness", "form": "shininess"}},
    "phongE": {**_LAMBERT, "specularColor": "specular_color", "roughness": "roughness"},
    "surfaceShader": {"outColor": "base_color", "outTransparency": {"name": "opacity", "form": "inverse"}},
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
    the attributes that hold its values (``MaShaders.value_attrs``, or
    :data:`_CLASSIC`), one kept in another unit with its scale (``VALUE_SCALES``)."""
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
        elif node_type in _CLASSIC:
            rows[node_type]["values"] = _CLASSIC[node_type]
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
    #: of it beside its maps, read and set by this one row. A multiply of one
    #: number (``multDoubleLinear``) multiplies as the color's does: an image
    #: times a number is that image's map with a gain.
    NODE_TABLE: Dict[str, Dict[str, Any]] = {
        "file": {
            "kind": "image",
            "outputs": {
                **{
                    plug: _inverted(part, {"name": part, "invert": True})
                    for plug, part in (("outColor", "rgb"), ("outColorR", "r"), ("outColorG", "g"), ("outColorB", "b"))
                },
                "outAlpha": _inverted(_ALPHA, _CLEAR),
                "outTransparency": _inverted(_CLEAR, _ALPHA),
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
        "multDoubleLinear": {
            "kind": "multiply",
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

    #: What a classic shader is by its type, where no attribute of it says so: a
    #: Lambert draws no highlight, and what glows does so as its color says.
    UNSAID: Dict[str, Dict[str, float]] = {
        "lambert": {"emission_weight": 1.0, "specular_weight": 0.0},
        "blinn": {"emission_weight": 1.0, "specular_weight": 1.0},
        "phong": {"emission_weight": 1.0, "specular_weight": 1.0},
        "phongE": {"emission_weight": 1.0, "specular_weight": 1.0},
        "surfaceShader": {"specular_weight": 0.0},
    }

    #: What the table's choices follow and its shaders' values are read from:
    #: the attributes a listing states of a node.
    ASKED: Tuple[str, ...] = MaterialWalk.asks(NODE_TABLE)

    #: What a placement does beside tiling, turning and moving the image: each at rest. Its frame
    #: (:attr:`FRAMED`) is told with how the image lies, where it can be (:meth:`_framed`).
    UNPLACED: Dict[str, Any] = {
        "coverage": (1.0, 1.0),
        "translateFrame": (0.0, 0.0),
        "rotateFrame": 0.0,
        "mirrorU": False,
        "mirrorV": False,
        "wrapU": True,
        "wrapV": True,
        "stagger": False,
        "noiseUV": (0.0, 0.0),
    }
    #: How an image is shown past its edges where it does not go on beside itself, each word by
    #: what its placement holds for it (:meth:`seen`).
    BEYOND: Dict[str, Dict[str, Any]] = {"clip": {"wrapU": False, "wrapV": False}, "mirror": {"mirrorU": True, "mirrorV": True}}
    #: What a ``file`` node draws past the edges of a clipped image, its luminance for an alpha:
    #: nothing where it is black.
    PAST = "defaultColor"
    #: What is said of a clipped image that ends elsewhere than the frame *Wrap* cuts, which
    #: *Repeat UV* tiles inside (measured, Maya 2025): one no frame is the picture of
    #: (``UvPlacement.framed``).
    CUT = "cut off in Maya at the edges of its frame, not where the image ends"
    #: What is said of a frame smaller than the UVs' square that *Wrap* repeats: once each unit.
    GAPS = "coverage leaves gaps between its images, which are closed"
    #: What a normal map's node does to it that no reading has a word for, by its type: how
    #: strong it is, and which way each of its colors leans.
    LEANS: Dict[str, Tuple[str, ...]] = {
        "aiNormalMap": ("strength", "order", "invertX", "invertY", "invertZ", "colorToSigned", "tangentSpace"),
        "bump2d": ("aiFlipR", "aiFlipG", "aiSwapTangents"),
    }
    #: The nodes on an image's way that never give it back as it is: each lays it on a surface
    #: its own way, not as the UVs say.
    RELAYS: Tuple[str, ...] = ("projection", "stencil")
    #: How an image is shown between its pixels where it is not smoothed, by what its node holds
    #: for it: its pixels as they are (*Filter Type*: *Off*).
    FILTERS: Dict[str, Dict[str, Any]] = {"nearest": {"filterType": 0}}
    #: An image that ships with Maya (the lookups a StingrayPBS reads): no file of the scene's.
    BUNDLED = re.compile(r"[/\\](?:autodesk[/\\]maya\d*|maya\.app)[/\\]", re.IGNORECASE)
    #: What gives a number of the scene's, one a frame: by what a type is (Maya's own
    #: inheritance: an attribute of a DAG node, a curve's value, what an animation layer
    #: makes of one), and the types nothing above them says it of.
    SCENE_KINDS: Tuple[str, ...] = ("dagNode", "animCurve", "animBlendNodeBase")
    SCENE_TYPES: Tuple[str, ...] = ("expression", "time")
    #: What answers for one sample of a surface, whatever feeds it, by a word of its
    #: type's classification (Maya's own): never the scene's number.
    SAMPLED: Tuple[str, ...] = ("texture", "shader/surface", "shader/volume", "rendernode", "particle", "placement", "light")

    def __init__(self, scene: MaTextScene, path: Optional[str] = None):
        self.scene, self.text = scene, scene.scene
        self.project = Workspace.for_scene(path) if path else None
        self._of_scene: Dict[int, bool] = {}  # a node -> whether what it gives is the scene's number

    # ------------------------------------------------------------------ what is stated
    def entry(self, shader: MaNode, objects: Optional[Iterable[str]] = None, name: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """The entry a hand-off holds for *shader* (``MaterialReading.entry``); ``None`` where
        there is nothing to state: no map, no file, no value.

        Parameters:
            objects: The objects that wear it, by the names they are handed over by.
            name: What it is handed over as; its own by default.
        """
        reading = dict(self.reading(shader), name=name or MaText.given(shader))
        files = [self.file(node) for node in self.network(shader) if node.type == "file"]
        files = [file for file in files if file and not self.BUNDLED.search(file)]
        if not (reading["maps"] or files or reading.get("props")):
            return None
        left = [line for node in self.network(shader) if node.type == "place2dTexture" for line in self._unplaced(node)]
        left += [f"{self.scene.name(node)}.{self.PAST} is left out" for node in self.network(shader) if node.type == "file" and self._edged(node)]
        left += [f"{self.scene.name(node)}: {self.CUT}" for node in self.network(shader) if node.type == "file" and self._cut(node)]
        left += [f"{self.scene.name(node)}.bumpDepth is left out" for node in self.network(shader) if node.type == "bump2d" and not 0.0 <= float(self.scene.get(node, "bumpDepth")) <= 1.0]
        left += [f"{self.scene.name(node)} plays a set of tiles, which shows its first" for node in self.network(shader) if node.type == "file" and self.scene.get(node, MaSequences.ON) and self.scene.get(node, "uvTilingMode")]
        left += [f"{self.scene.name(node)}: what this {node.type} does to its image is left out" for node in self.network(shader) if self._alters(node)]
        left += [f"{self.scene.name(node)}.{attr} is left out" for node in self.network(shader) for attr in self._leans(node)]
        left += [f"{self.scene.name(node)}.exposure is left out" for node in self.network(shader) if node.type == "file" and self._brightness(node) is None]
        if left:
            reading["unread"] = [*(reading.get("unread") or ()), *left]
        group = self.group_of(shader)
        named = self.given_name(self.scene.name(group), group.type, shader.name) if group is not None else None
        if named:
            reading["group"] = named
        source = self.scene.get(shader, MaShaders.SOURCE) if MaShaders.SOURCE in shader.added else None
        return MaterialReading.entry(reading, files=files, objects=objects, shader_type=source or shader.type)

    def group_of(self, shader: MaNode) -> Optional[MaNode]:
        """The shading group that wears *shader*: the first its surface feeds."""
        fed = (self.text.nodes[uid] for ends in shader.outs.values() for uid, _plug in ends)
        return next((node for node in fed if node.type == "shadingEngine"), None)

    @staticmethod
    def given_name(name: str, node_type: str, shader: str = "") -> Optional[str]:
        """*name* where a person gave it to a node of *node_type*; ``None`` where it is the
        one Maya makes up: the type and a number (``file1``), or, for a shading group, its
        *shader*'s name and ``SG`` (``brassSG``).

        A name an app makes up does not cross a hand-off: the receiver's own stands for
        it, so neither app's made-up names reach the other. The one rule a reader of a
        ``.ma`` and one of the open scene tell a name by.

        Example:
            >>> MaMaterials.given_name("crate_tex", "file"), MaMaterials.given_name("file12", "file")
            ('crate_tex', None)
        """
        leaf, of = map(MaText.own_name, (name, shader))
        made = MaShaders.group_name(of) if node_type == "shadingEngine" and of else node_type
        return None if re.fullmatch(rf"{re.escape(made)}\d*", leaf) else name

    def reading(self, shader: MaNode) -> Dict[str, Any]:
        """*shader* read into a ``MaterialReading``'s mapping, its maps in the order of
        ``MaShaders.logical_channels``; no maps of a type the table does not hold."""
        return self.complete(MaterialWalk.read(self.graph(shader), name=shader.name), shader.type)

    @classmethod
    def complete(cls, reading: Dict[str, Any], shader_type: str) -> Dict[str, Any]:
        """*reading* (``MaterialWalk.read``'s) of a shader of *shader_type*, with what it is by
        its type alone (:attr:`UNSAID`, unlit) and its maps in the order of
        ``MaShaders.logical_channels``: the one rule a reader of a ``.ma`` and one of the
        open scene follow. Returns it.

        Example:
            >>> MaMaterials.complete({"maps": []}, "lambert")["props"]
            {'emission_weight': 1.0, 'specular_weight': 0.0}
        """
        if cls.UNSAID.get(shader_type):
            reading["props"] = {**(reading.get("props") or {}), **cls.UNSAID[shader_type]}
        if shader_type == MaShaders.UNLIT:
            reading["unlit"] = True
        order = {channel: i for i, channel in enumerate(MaShaders.logical_channels())}
        reading["maps"].sort(key=lambda stated: order.get(stated["channel"], len(order)))
        return reading

    def graph(self, shader: MaNode) -> Dict[str, Any]:
        """*shader*'s network in the form ``MaterialWalk`` reads."""
        if shader.type not in MaShaders.SHADER_ATTRS:
            return {"nodes": [], "links": []}
        nodes = self.network(shader)
        given: Dict[str, str] = {}
        document = {
            "nodes": [self._listed(node) for node in nodes],
            "links": [link for node in nodes for link in self._links(node, given)],
        }
        # What the scene gives the network: each plug a value of its own.
        document["nodes"] += [{"id": plug, "type": node_type, "kind": "value"} for plug, node_type in given.items()]
        return MaterialWalk.graph(document, self.NODE_TABLE, shader=self.scene.name(shader))

    def gains(self, shader: MaNode) -> Dict[str, Tuple[str, str]]:
        """``{channel: (a node's name, its input)}``: where the gain of each map of
        *shader*'s that has one is held (``MaterialWalk.gains``), the input by its own
        name (``input2``, a color's three parts as one): what the scene sets or drives to
        fade the map."""
        nodes = {self.scene.name(node): node for node in self.network(shader)}
        held: Dict[str, Tuple[str, str]] = {}
        for channel, (node_id, slot) in MaterialWalk.gains(self.graph(shader)).items():
            node = nodes.get(node_id)
            named = MaterialWalk.input_named(self.NODE_TABLE.get(node.type) or {}, slot) if node else None
            if named:
                held[channel] = node_id, named
        return held

    def driven(self, shader: MaNode) -> Dict[str, Tuple[str, str, float, float]]:
        """``{the plug of the material it is: (a node's name, its attribute, a scale, an
        offset)}`` of each number of *shader*'s own (``RigNode.VALUE``), and each that lays a
        map of it (``RigNode.PLACED``), tints it (``RigNode.TINT``) or says which image of a
        sequence it shows (``RigNode.IMAGE``), that something of the scene's works out: the number
        there times the scale, plus the offset, is the plug's (``MaterialWalk.units``). One
        keyed in time alone is no rig's: it is stated as it plays (``MaReading.replays``). An
        opacity is one number, by one plug for its three parts; with others it is none's
        (:meth:`held_still`)."""
        ends = {
            ".".join(filter(None, (value, RigNode.VALUE, part))): (shader, plug, scale, offset)
            for attr, (value, scale, offset) in MaterialWalk.units(self.NODE_TABLE.get(shader.type)).items()
            for part, plug in ([("", attr)] if value == "opacity" else self._parts(shader, attr))
            if value != "opacity" or self._fed_alike(shader, attr)
        }
        for channel, node in self._laid(shader).items():
            ends.update({f"{channel}.{RigNode.PLACED}.{word}": end for word, end in self._places(node).items()})
        for channel, (node, held) in self._tinted(shader).items():
            for word, attr in held.items():
                parts = self._parts(node, attr)
                ends.update({".".join(filter(None, (channel, RigNode.TINT, word, part))): (node, plug, 1.0, 0.0) for part, plug in parts})
        ends.update({f"{channel}.{RigNode.IMAGE}": self._numbered(node) for channel, node in self._sequenced(shader).items()})
        movers = {plug: self._mover(node, attr) for plug, (node, attr, *_unit) in ends.items()}
        driven = [plug for plug, mover in movers.items() if mover is not None and not mover.is_time_curve]
        return {plug: (self.scene.name(ends[plug][0]), *ends[plug][1:]) for plug in driven}

    def _parts(self, node: MaNode, attr: str) -> List[Tuple[str, str]]:
        """``(x, y or z, its plug)`` of each number of the color *attr*; *attr* alone, of no
        part, where it is one number."""
        parts = tuple((self.scene.declared(node, attr) or {}).get("children") or ())
        return list(zip("xyz", parts)) if parts else [("", attr)]

    def _fed_alike(self, node: MaNode, attr: str) -> bool:
        """Whether one plug feeds each part of the color *attr*."""
        fed = [self.scene.source(node, plug) for _part, plug in self._parts(node, attr)]
        return None not in fed and len({(source.id, plug) for source, plug in fed}) == 1

    def _mover(self, node: MaNode, attr: str) -> Optional[MaNode]:
        """What of the scene's moves *attr* of *node* (:meth:`of_scene`), a color by the first of
        its parts; ``None`` for nothing."""
        fed = self.scene.source(node, self._parts(node, attr)[0][1])
        return fed[0] if fed is not None and self.of_scene(fed[0]) else None

    def _rigged(self, node: MaNode, plug: str) -> bool:
        """Whether something of the scene's but keys in time gives *plug*, one number of *node*."""
        fed = self.scene.source(node, plug)
        return fed is not None and self.of_scene(fed[0]) and not fed[0].is_time_curve

    #: Where a ``place2dTexture`` lays an image, each by the word a reading states it by
    #: (``UvPlacement``): its own numbers, where the turn is told about the middle.
    PLACES: Dict[str, str] = {
        "repeatU": "scale.x",
        "repeatV": "scale.y",
        "offsetU": "offset.x",
        "offsetV": "offset.y",
        "rotateUV": "rotation",
    }

    def _laid(self, shader: MaNode) -> Dict[str, MaNode]:
        """``{channel: the ``place2dTexture`` that lays its map}`` of each map a reading of
        *shader* states: one that lays several by the first (a map's ``shares``)."""
        nodes = {self.scene.name(node): node for node in self.network(shader)}
        laid: Dict[str, MaNode] = {}
        for channel, name in MaterialWalk.images(self.graph(shader)).items():
            placer = self._layer(nodes[name]) if name in nodes else None
            if placer is not None and placer.id not in {node.id for node in laid.values()}:
                laid[channel] = placer
        return laid

    def seen(self, shader: MaNode) -> Dict[str, Dict[str, Any]]:
        """``{channel: {word: value}}``: how each map a reading of *shader* states is seen, where
        that is not as Maya makes it: its ``filter`` (``"nearest"``), what is ``beyond`` its
        edges (:attr:`BEYOND`), and the ``depth`` of a bump. A reading has no word for it; a
        writer states it again (*seen* of ``MaShading.material``)."""
        nodes, out = {self.scene.name(node): node for node in self.network(shader)}, {}
        for channel, name in MaterialWalk.images(self.graph(shader)).items():
            image, said = nodes.get(name), {}
            if image is None:
                continue
            placer = self._placer(image)
            smooth = next((word for word, holds in self.FILTERS.items() if all(self.scene.get(image, attr) == value for attr, value in holds.items())), None)
            if smooth:
                said["filter"] = smooth
            beyond = self._beyond(placer) if placer is not None else None
            if beyond:
                said["beyond"] = beyond
            fed = (self.text.nodes[uid] for ends in image.outs.values() for uid, _plug in ends) if channel == "bump" else ()
            depth = next((float(self.scene.get(node, "bumpDepth")) for node in fed if node.type == "bump2d"), 1.0)
            if depth != 1.0:
                said["depth"] = depth
            if said:
                out[channel] = said
        return out

    def _beyond(self, node: MaNode) -> Optional[str]:
        """The word of :attr:`BEYOND` that says all the ``place2dTexture`` *node* does past the
        edges of its images; ``None`` where none does."""
        held = {attr: bool(self.scene.get(node, attr)) for held in self.BEYOND.values() for attr in held}
        plain = {attr: self.UNPLACED[attr] for attr in held}
        return next((word for word, holds in self.BEYOND.items() if held == {**plain, **holds}), None)

    def _edged(self, image: MaNode) -> bool:
        """Whether the ``file`` node *image* is clipped, and draws a color past its edges."""
        placer = self._placer(image)
        return placer is not None and self._beyond(placer) == "clip" and any(self.scene.get(image, self.PAST) or ())

    def _cut(self, image: MaNode) -> bool:
        """Whether the ``file`` node *image* is clipped elsewhere than where it ends (:attr:`CUT`)."""
        placer = self._placer(image)
        if placer is None or self._beyond(placer) != "clip" or self._framed_by(placer) is not None:
            return False
        placer = self._layer(image)  # whose numbers it takes as they are
        return any(self._mover(placer, attr) for attr in self.PLACES) or not self._inside(placer).fills

    def _placer(self, image: MaNode) -> Optional[MaNode]:
        """The ``place2dTexture`` the ``file`` node *image* takes its UVs from."""
        source = image.sources.get("uvCoord")
        held = self.text.nodes[source[0]] if source else None
        return held if held is not None and held.type == "place2dTexture" else None

    def _layer(self, image: MaNode) -> Optional[MaNode]:
        """The ``place2dTexture`` whose numbers lay the ``file`` node *image*: the one it takes
        its UVs from (:meth:`_placer`), or the one that takes them from (:meth:`_leader`)."""
        placer, passed = self._placer(image), set()
        while placer is not None and placer.id not in passed:
            passed.add(placer.id)
            placer = self._leader(placer) or placer
        return placer

    def _leader(self, placer: MaNode) -> Optional[MaNode]:
        """The ``place2dTexture`` that *placer* takes all it lays its images by from, as it is or
        as its frame worked out of it, on the same UV set, neither in another frame. Two such differ in what is past the
        edges alone, which another app may hold on the image: there they are one."""
        by = self._framed_by(placer)
        if by is None:
            ends = [(attr, self.scene.source(placer, attr)) for attr in self.PLACES]
            by = ends[0][1] and ends[0][1][0]
            if by is None or by.type != placer.type or any(end is None or end[0] is not by or end[1] != attr for attr, end in ends) or self._framed(placer) is not None:
                return None
        return by if self._framed(by) is None and self._uv_set(by) == self._uv_set(placer) else None

    def _framed_by(self, placer: MaNode) -> Optional[MaNode]:
        """The ``place2dTexture`` whose numbers an expression works the whole frame of *placer*
        out of (``MaShading``), where the two lay an image alike; ``None`` for none."""
        fed: Dict[Tuple[int, str], MaNode] = {}
        driver = self.scene.values.driver
        going = [driver(placer, attr) for attr in self.FRAME]
        while going:
            end = going.pop()
            if end is None:
                return None
            node, plug, _by = end
            if node.type == "expression":
                going += [driver(node, f"input[{k}]") for k in self.scene.indices(node, "input")]
            else:
                fed[node.id, plug] = node
        by = next(iter(fed.values()))
        if by.type != placer.type or by is placer or set(fed) != {(by.id, attr) for attr in self.PLACES}:
            return None
        framed = self.placement_of(self._numbers(placer))
        near = framed is not None and all(math.isclose(a, b, abs_tol=1e-4) for at in ((0, 0), (1, 0), (0, 1)) for a, b in zip(framed.at(*at), self._inside(by).at(*at)))
        return by if near else None

    #: What a ``file`` node does to the color it gives, and to its alpha, by the words of a
    #: map's tint (``MaterialMapTint``).
    TINTS: Dict[str, Dict[str, str]] = {
        "rgb": {"scale": "colorGain", "bias": "colorOffset"},
        "a": {"scale": "alphaGain", "bias": "alphaOffset"},
    }

    def _tint(self, node: MaNode) -> Dict[str, Any]:
        """What the ``file`` *node* scales and offsets its image by, as an image's entry says it
        (``MaterialWalk.graph``): its color's and its alpha's, each where it is not as it is
        or the scene moves it. A level's gain of 2 is the unit a weight is read in. A node's
        *Invert* comes before both, and is stated after them (``NODE_TABLE``): what is offset
        is then what gives the same."""
        found: Dict[str, Any] = {}
        plain = {"scale": 2.0 if MaShaders.is_level(self.file(node) or "") else 1.0, "bias": 0.0}
        for side, words in self.TINTS.items():
            held = {word: [float(self.scene.get(node, plug)) for _part, plug in self._parts(node, attr)] for word, attr in words.items()}
            if side == "rgb":
                held["scale"] = [scale * (self._brightness(node) or 1.0) for scale in held["scale"]]
            if self.scene.get(node, "invert"):  # (1 - x) * scale + bias, as 1 - (x * scale + what this is)
                held["bias"] = [1.0 - scale - bias for scale, bias in zip(held["scale"], held["bias"])]
            moves = any(self._mover(node, plug) for attr in words.values() for _part, plug in self._parts(node, attr))
            if moves or any(value != plain[word] for word, parts in held.items() for value in parts):
                found.setdefault("tint", {})[side] = held
                found["tint_moves"] = found.get("tint_moves", False) or moves
        return found

    def _tinted(self, shader: MaNode) -> Dict[str, Tuple[MaNode, Dict[str, str]]]:
        """``{channel: (the node that tints its image, {"scale" or "bias": its attribute})}``
        of each map of *shader* with a tint (``MaterialWalk.tints``)."""
        nodes, graph = {self.scene.name(node): node for node in self.network(shader)}, self.graph(shader)
        counts = {told["channel"]: len(told["tint"].get("scale") or ()) for told in MaterialWalk.read(graph)["maps"] if told.get("tint")}
        found: Dict[str, Tuple[MaNode, Dict[str, str]]] = {}
        for channel, (name, slots) in MaterialWalk.tints(graph).items():
            node = nodes[name]
            named = {word: MaterialWalk.input_named(self.NODE_TABLE[node.type], slot) for word, slot in slots.items()}
            found[channel] = node, named or self.TINTS["a" if counts[channel] == 1 else "rgb"]
        return found

    def _sequence(self, node: MaNode) -> Optional[ImageSequence]:
        """Which image of a numbered sequence the ``file`` *node* shows (:class:`MaSequences`);
        ``None`` where it shows the one file it names. One Maya plays without end plays from a
        frame no later than the file's first, so that a reader that starts one somewhere starts
        it in time, wherever a number before its first is an image's."""
        if not self.scene.get(node, MaSequences.ON) or self.scene.get(node, "uvTilingMode"):
            return None
        number, offset = (int(self.scene.get(node, attr) or 0) for attr in (MaSequences.NUMBER, MaSequences.OFFSET))
        plays = self._plays(node)
        if plays is None:
            return ImageSequence(number + offset)
        first = int(self.scene.span()[0])
        if plays.count is None and offset > 0 and first < plays.start - 1:
            offset, plays = offset + first - plays.start, plays._replace(start=first)
        return plays._replace(image=offset + 1)

    def _plays(self, node: MaNode) -> Optional[ImageSequence]:
        """What plays the ``file`` *node* by itself, its first image numbered 1
        (``MaSequences.read``); ``None`` where nothing does, or something else sets its number."""
        fed = self.scene.source(node, MaSequences.NUMBER)
        if fed is None or fed[0].type != "expression" or fed[0].sources.keys() - {"time"}:
            return None
        return MaSequences.read(str(self.scene.get(fed[0], "internalExpression") or ""))

    def _numbered(self, node: MaNode) -> Tuple[MaNode, str, float, float]:
        """Where the number the ``file`` *node* shows, or starts from, is held: ``(it, an
        attribute, a scale, an offset)``, as :meth:`driven` tells one: its Image Number, or its
        Frame Offset where it plays by itself or that alone moves."""
        if self._plays(node) is not None:
            return node, MaSequences.OFFSET, 1.0, 1.0
        held = {attr: float(self.scene.get(node, attr) or 0) for attr in (MaSequences.NUMBER, MaSequences.OFFSET)}
        moves = self._mover(node, MaSequences.OFFSET) is not None and self._mover(node, MaSequences.NUMBER) is None
        return (node, MaSequences.OFFSET, 1.0, held[MaSequences.NUMBER]) if moves else (node, MaSequences.NUMBER, 1.0, held[MaSequences.OFFSET])

    def _sequenced(self, shader: MaNode) -> Dict[str, MaNode]:
        """``{channel: its ``file`` node}`` of each map a reading of *shader* states that shows
        an image of a sequence: one of several maps by the first (a map's ``shares``)."""
        nodes, found = {self.scene.name(node): node for node in self.network(shader)}, {}
        for channel, name in MaterialWalk.images(self.graph(shader)).items():
            if name in nodes and nodes[name] not in found.values() and self._sequence(nodes[name]) is not None:
                found[channel] = nodes[name]
        return found

    def placements(self, shader: MaNode) -> List[MaNode]:
        """The ``place2dTexture`` of each map a reading of *shader* states."""
        return list(self._laid(shader).values())

    def players(self, shader: MaNode) -> List[MaNode]:
        """Each node whose numbers a reading of *shader* states as they play: itself, what lays
        and what tints its maps, and what says which image of a sequence one shows."""
        found = [shader, *self.placements(shader), *(node for node, _held in self._tinted(shader).values()), *self._sequenced(shader).values()]
        return list({node.id: node for node in found}.values())

    def held_still(self, shader: MaNode) -> List[str]:
        """Each number of *shader*'s network the scene moves that no reading states as it
        plays, ``<node>.<attribute>``."""
        lying = {(node.id, plug) for node in self.placements(shader) for name in self._movable(node) for plug in (name, self.text.row(node, name)[3])}
        led = [node for node in self.network(shader) if node.type == "place2dTexture" and self._framed_by(node) is not None]
        lying |= {(node.id, plug) for node in led for plug in self.FRAME}
        for node, tint in self._tinted(shader).values():
            lying |= {(node.id, plug) for attr in tint.values() for plug in (attr, *(plug for _part, plug in self._parts(node, attr)))}
        for node in self._sequenced(shader).values():  # both add up to it: a rig may set the one alone
            held = self._numbered(node)[1]
            lying |= {(node.id, attr) for attr in (MaSequences.NUMBER, MaSequences.OFFSET) if attr == held or self._plays(node) or not self._rigged(node, attr)}
        gains = {end for name, attr in self.gains(shader).values() for end in ((name, attr), *((name, attr + axis) for axis in "XYZ"))}
        held = []
        for node in self.network(shader):
            row = self.NODE_TABLE.get(node.type) or {} if node is shader else {}
            split = [attr for attr, (value, *_unit) in MaterialWalk.units(row).items() if value == "opacity" and not self._fed_alike(node, attr)]
            split = [attr for attr in split if any(self._rigged(node, plug) for _part, plug in self._parts(node, attr))]
            stated = {plug for attr in row.get("values") or () if attr not in split for plug in (attr, *((self.scene.declared(node, attr) or {}).get("children") or ()))}
            for plug, (uid, _out) in node.sources.items():
                if self.of_scene(self.text.nodes[uid]) and not self._is_reference(node, plug) and plug not in stated and (node.id, plug) not in lying and (self.scene.name(node), plug) not in gains:
                    held.append(f"{node.name}.{plug}")
        return sorted(held)

    # ------------------------------------------------------------------ the network
    def network(self, shader: MaNode) -> List[MaNode]:
        """*shader* and every node of its material that feeds it, the nearest first. What
        the scene past the material gives it (:meth:`of_scene`) is none of them: a
        material driven by a rig ends where the rig begins."""
        found: Dict[int, MaNode] = {}
        going = [shader]
        while going:
            node = going.pop(0)
            if node.id not in found:
                found[node.id] = node
                sources = (self.text.nodes[uid] for plug, (uid, _out) in node.sources.items() if not self._is_reference(node, plug))
                going += [source for source in sources if not self.of_scene(source)]
        return list(found.values())

    def of_scene(self, node: MaNode, _seen: Tuple[int, ...] = ()) -> bool:
        """Whether what *node* gives is a number of the scene's, one a frame and the
        same over a surface: an attribute of a DAG node, a curve, an expression, the
        clock (:attr:`SCENE_KINDS`, :attr:`SCENE_TYPES`), and any node fed by nothing
        but those that samples no surface (:attr:`SAMPLED`). A node nothing feeds is
        none: a sampler, a placement, a constant of the material's own."""
        known = self._of_scene.get(node.id)
        if known is None:
            if self.scene_leaf(node.type, self.text.types.kinds(node.type)):
                known = True
            elif node.id in _seen:
                return False  # a loop: not said of the nodes still being asked
            else:
                sources = [self.text.nodes[uid] for plug, (uid, _out) in node.sources.items() if not self._is_reference(node, plug)]
                known = (
                    bool(sources)
                    and not self.samples(self.text.types.classification(node.type))
                    and all(self.of_scene(source, (*_seen, node.id)) for source in sources)
                )
            self._of_scene[node.id] = known
        return known

    @classmethod
    def scene_leaf(cls, node_type: str, kinds: Iterable[str]) -> bool:
        """Whether a node of *node_type*, which is each of *kinds* (its type's
        inheritance), gives a number of the scene's whatever feeds it
        (:attr:`SCENE_TYPES`, :attr:`SCENE_KINDS`): the rule :meth:`of_scene` starts
        from, for a host that asks it of its own live nodes."""
        return node_type in cls.SCENE_TYPES or any(kind in kinds for kind in cls.SCENE_KINDS)

    @classmethod
    def samples(cls, classification: str) -> bool:
        """Whether a type of this *classification* (the host's own, its parts joined by
        ``:``) answers for one sample of a surface (:attr:`SAMPLED`); how a type is drawn
        (``drawdb``, ``swatch``) says nothing of it."""
        parts = [part for part in classification.split(":") if not part.startswith(("drawdb", "swatch"))]
        return any(word in part for part in parts for word in cls.SAMPLED)

    def _is_reference(self, node: MaNode, plug: str) -> bool:
        return (self.text.row(node, MaText.leaf(plug)) or ("", ""))[1] == "message"

    def _listed(self, node: MaNode) -> Dict[str, Any]:
        out: Dict[str, Any] = {"id": self.scene.name(node), "type": node.type}
        named = self.given_name(self.scene.name(node), node.type)
        if named:
            out["name"] = named
        held = {attr: self.scene.get(node, attr) for attr in self.ASKED if self.text.row(node, attr)}
        if held:
            out["values"] = held
        if node.type == "file":
            out["image"] = {"colorspace": self.scene.get(node, "colorSpace") or "", "file": self.file(node)}
            placed = self._placed(node).stated()
            if placed:
                out["image"]["uv"] = placed
            placer = self._layer(node)
            if placer is not None:
                named = self.given_name(self.scene.name(placer), placer.type)
                if named:
                    out["image"]["placement"] = named
                out["image"]["moves"] = any(self._mover(placer, attr) for attr in self._movable(placer))
                if placed or out["image"]["moves"]:  # it does something: its maps share it
                    out["image"]["placer"] = self.scene.name(placer)
            out["image"].update(self._tint(node))
            sequence = self._sequence(node)
            if sequence is not None:
                out["image"].update(sequence=sequence.stated(), sequence_moves=self._mover(node, self._numbered(node)[1]) is not None)
        return out

    def _placed(self, node: MaNode) -> UvPlacement:
        """How the image of the ``file`` *node* lies: by the placement it takes its UVs
        from, else by its own values, and on the UV set a chooser names."""
        source = node.sources.get("uvCoord")
        held = self._layer(node) or (self.text.nodes[source[0]] if source else node)
        if held.type not in ("place2dTexture", "file"):
            return UvPlacement()
        placed, named = self._in_order(held), self._uv_set(held) if held is not node else ""
        return placed._replace(uv_set=named) if named else placed

    def _uv_set(self, placer: MaNode) -> str:
        """The UV set a chooser gives the ``place2dTexture`` *placer*, by name; none, the first."""
        source = placer.sources.get("uvCoord")
        chooser = self.text.nodes[source[0]] if source else None
        if chooser is None or chooser.type != "uvChooser":
            return ""
        named = next((end for plug, end in chooser.sources.items() if plug.startswith("uvSets")), None)
        return str(self.scene.get(self.text.nodes[named[0]], named[1]) or "") if named else ""

    #: What places the frame of a ``place2dTexture`` on the UVs, the image laid inside it; and
    #: each number of it.
    FRAMED: Tuple[str, ...] = ("coverage", "translateFrame", "rotateFrame")
    FRAME: Tuple[str, ...] = ("coverageU", "coverageV", "translateFrameU", "translateFrameV", "rotateFrame")

    def _inside(self, node: MaNode) -> UvPlacement:
        """How *node* lays an image inside its frame, moved first, then turned about the middle."""
        repeat, offset, turn = (self.scene.get(node, attr) for attr in ("repeatUV", "offset", "rotateUV"))
        return UvPlacement(tuple(map(float, repeat)), float(turn), tuple(map(float, offset)), about=UvPlacement.MIDDLE)

    @staticmethod
    def placement_of(numbers: Mapping[str, Any]) -> Optional[UvPlacement]:
        """How a ``place2dTexture`` lays an image, by its own attributes (``repeatUV``, ``offset``,
        ``rotateUV``, and its frame: ``coverage``, ``translateFrame``, ``rotateFrame``), each at
        rest where *numbers* leaves it out; ``None`` where the frame shears the image
        (``UvPlacement.within``). A coverage that is not over 0 covers the whole (measured, Maya 2025).

        Example:
            >>> MaMaterials.placement_of({"coverage": (0.5, 0.5), "translateFrame": (0.25, 0.0)}).stated()
            {'scale': [2.0, 2.0], 'offset': [-0.5, 0.0]}
        """
        inside = UvPlacement.from_centered(numbers.get("repeatUV", (1.0, 1.0)), numbers.get("offset", (0.0, 0.0)), numbers.get("rotateUV", 0.0))
        coverage = [size if size > 0.0 else 1.0 for size in numbers.get("coverage", (1.0, 1.0))]
        return inside.within(coverage, numbers.get("translateFrame", (0.0, 0.0)), numbers.get("rotateFrame", 0.0))

    def _numbers(self, node: MaNode) -> Dict[str, Any]:
        """The numbers the ``place2dTexture`` *node* lays an image by (:meth:`placement_of`)."""
        return {attr: self.scene.get(node, attr) for attr in ("repeatUV", "offset", "rotateUV", *self.FRAMED)}

    def _framed(self, node: MaNode) -> Optional[UvPlacement]:
        """How *node* lays an image on the UVs, its frame told with it (``UvPlacement.within``),
        about the point it turns about where the frame's turn moves. ``None`` where it has no
        frame, or one a reading has no words for: sheared, or of a coverage the scene moves, whose
        reciprocal the scale is."""
        if node.type != "place2dTexture":
            return None
        moves, numbers = [attr for attr in self.FRAME if self._mover(node, attr)], self._numbers(node)
        rests = all(tuple(numbers[attr]) == rest if isinstance(rest, tuple) else numbers[attr] == rest for attr, rest in self.UNPLACED.items() if attr in self.FRAMED)
        if not moves and rests or any(attr.startswith("coverage") for attr in moves):
            return None
        turns, placed = "rotateFrame" in moves, self.placement_of(numbers)
        if placed is None or turns and self.placement_of({**numbers, "rotateFrame": 45.0}) is None:
            return None
        return placed.turned_about(placed.at(*UvPlacement.MIDDLE)) if turns else placed

    def _alters(self, node: MaNode) -> bool:
        """Whether *node*, which a reading takes an image past as if it were not there, gives it
        back as another: set to anything but what its type rests at, which gives an image back as
        it is (measured, Maya 2025). A ``luminance`` does not count: a number reads its image so."""
        if node.type in self.RELAYS or node.type == "clamp":
            return node.type != "clamp" or any(v > 0.0 for v in self.scene.get(node, "min")) or any(v < 1.0 for v in self.scene.get(node, "max"))
        if node.type == "blendColors":  # whole where all of it is the side its image feeds
            fed = {plug[:6] for plug in node.sources if plug.startswith("color")}
            return len(fed) == 1 and "blender" not in node.sources and self.scene.get(node, "blender") != float(fed == {"color1"})
        if node.type not in _PASS_NODES or node.type == "luminance":
            return False
        if set(self.scene.values.settings(node)) - {_PASS_NODES[node.type][0], "renderPassMode"}:
            return True
        return any("a" in row[2] and self._bends(node, ramp) for ramp, row in self.text.types.rows(node.type).items())

    def _bends(self, node: MaNode, ramp: str) -> bool:
        """Whether the *ramp* of a ``remap`` *node* gives another number than it is given."""
        stops = [f"{ramp}[{index}].{ramp}_" for index in self.scene.indices(node, ramp)]
        told = "Color" if f"{ramp}_Color" in self.text.types.rows(node.type) else "FloatValue"
        held = [(self.scene.get(node, f"{stop}Position"), self.scene.get(node, stop + told), self.scene.get(node, f"{stop}Interp")) for stop in stops]
        straight = all(value in (place, [place] * 3) and ease == 1 for place, value, ease in held)
        return bool(held) and not (straight and {0.0, 1.0} <= {place for place, _value, _ease in held})

    def _leans(self, node: MaNode) -> List[str]:
        """What the normal map's *node* is set to that no reading has a word for (:attr:`LEANS`)."""
        if node.type not in self.LEANS or node.type == "bump2d" and not self.scene.get(node, "bumpInterp"):
            return []
        held = self.scene.values.settings(node)
        return [attr for attr in self.LEANS[node.type] if attr in held]

    def _brightness(self, node: MaNode) -> Optional[float]:
        """What the *Exposure* of the ``file`` *node* multiplies its color by, beside its gain
        (measured, Maya 2025); ``None`` where the scene moves either, which are no one number."""
        exposure = float(self.scene.get(node, "exposure"))
        moves = self._mover(node, "exposure") is not None
        moves |= exposure != 0.0 and any(self._mover(node, plug) for attr in self.TINTS["rgb"].values() for _part, plug in self._parts(node, attr))
        return None if moves else 2.0**exposure

    def _movable(self, node: MaNode) -> Tuple[str, ...]:
        """Each number of the ``place2dTexture`` *node* a reading states as it plays."""
        return (*self.PLACES, *(self.FRAME if self._framed(node) is not None else ()))

    def _in_order(self, node: MaNode) -> UvPlacement:
        """How *node* lays an image, told in the order that keeps each number that moves the
        one the scene moves: turned about the point it turns about where its turn moves, or
        where it is moved under a slanted one; else moved last (``UvPlacement.plain``)."""
        framed = self._framed(node)
        if framed is not None:
            return framed
        placed = self._inside(node)
        moved = {self.PLACES[attr].split(".")[0] for attr in self.PLACES if self._mover(node, attr)}
        if "rotation" not in moved and not ("offset" in moved and placed.slants):
            return placed.plain()
        return self._swung(node, placed) or placed

    def _places(self, node: MaNode) -> Dict[str, Tuple[MaNode, str, float, float]]:
        """``{each word of how the ``place2dTexture`` *node* lays its images: (a node, the
        attribute that is it, a scale, an offset)}``: its own numbers (:attr:`PLACES`). Told
        moved last, each part of its offset is the one number that moves that part alone: an
        input of the expression that works it out (:meth:`_hinge`), or, under a right angle,
        one of its own offsets. In a frame (:meth:`_framed`), each word by the one number that
        moves it alone."""
        if self._framed(node) is not None:
            return self._framed_places(node)
        placed, places = self._in_order(node), {word: (node, attr, 1.0, 0.0) for attr, word in self.PLACES.items()}
        about, (made, inputs) = placed.turned_about(UvPlacement.MIDDLE), self._hinge(node)
        if made is not None:
            ends = [(made, plug) for plug in inputs]
            told = lambda end: self._swung(node, about, {end[1]: self.scene.get(*end) + 1.0})  # noqa: E731
        elif placed.about is None and placed.rotation and not placed.slants:
            ends = [(node, "offsetU"), (node, "offsetV")]
            told = lambda end: about._replace(offset=tuple(v + (attr == end[1]) for v, (_n, attr) in zip(about.offset, ends))).plain()  # noqa: E731
        else:
            return places
        for axis in "xy":
            del places[f"offset.{axis}"]
        for end in ends:
            there = told(end)
            by = [b - a for a, b in zip(placed.offset, there.offset)] if there is not None and there.about == placed.about else []
            axis = next((i for i, v in enumerate(by) if abs(v) > 1e-6 and abs(by[1 - i]) <= 1e-6), None)
            if axis is not None:
                places[f"offset.{'xy'[axis]}"] = *end, round(by[axis], 9), round(placed.offset[axis] - by[axis] * self.scene.get(*end), 9)
        return places

    def _framed_places(self, node: MaNode) -> Dict[str, Tuple[MaNode, str, float, float]]:
        """:meth:`_places` of a *node* whose frame places its images: each number is moved by
        itself, and the word it moves is seen."""
        told = lambda placed: {"scale.x": placed.scale[0], "scale.y": placed.scale[1], "offset.x": placed.offset[0], "offset.y": placed.offset[1], "rotation": placed.rotation, "about": placed.about}  # noqa: E731
        stands, places = told(self._in_order(node)), {}
        for attr in (attr for attr in self._movable(node) if self._mover(node, attr)):
            turn, value = attr.startswith("rotate"), self.scene.get(node, attr)
            with self.scene.values.standing({node.id: {attr: math.radians(value + 1.0) if turn else value + 1.0}}):
                there = told(self._in_order(node))
            moved = [word for word, held in there.items() if (held != stands[word] if word == "about" else abs(held - stands[word]) > 1e-6)]
            if len(moved) == 1 and moved[0] != "about":
                by = round(there[moved[0]] - stands[moved[0]], 9)
                places[moved[0]] = node, attr, by, round(stands[moved[0]] - by * value, 9)
        return places

    def _hinge(self, node: MaNode) -> Tuple[Optional[MaNode], List[str]]:
        """``(the expression that works out both offsets of the ``place2dTexture`` *node* from
        the node's own turn, its other inputs)``: how one told in another order than Maya's is
        held here (``MaShading``); ``(None, [])`` where none does."""
        ends = [self.scene.source(node, attr) for attr in ("offsetU", "offsetV")]
        made = ends[0][0] if None not in ends and ends[0][0] is ends[1][0] else None
        if made is None or made.type != "expression":
            return None, []
        fed = {plug: self.scene.values.driver(made, plug) for plug in (f"input[{k}]" for k in self.scene.indices(made, "input"))}
        others = [plug for plug, end in fed.items() if end is None or end[:2] != (node, "rotateUV")]
        return (made, others) if len(others) < len(fed) else (None, [])

    def _swung(self, node: MaNode, placed: UvPlacement, held: Mapping[str, float] = MappingProxyType({})) -> Optional[UvPlacement]:
        """*placed*, how *node* lays its images, told about the point the expression that works
        its offset out (:meth:`_hinge`) swings it about, that expression's inputs at *held*;
        ``None`` where none does, or about no one point."""
        (made, _inputs), offsets = self._hinge(node), []
        for turn in (0.0, 90.0, 180.0) if made is not None else ():
            with self.scene.values.standing({node.id: {"rotateUV": math.radians(turn)}, made.id: held}):
                offsets.append(tuple(map(float, self.scene.get(node, "offset"))))
        return placed.swung(offsets) if offsets else None

    def _unplaced(self, node: MaNode) -> List[str]:
        """What the ``place2dTexture`` *node* does to its images that a reading has no word for."""
        held = {attr: self.scene.get(node, attr) for attr in self.UNPLACED}
        held = {attr: tuple(value) if isinstance(value, (list, tuple)) else value for attr, value in held.items()}
        held.update(dict.fromkeys(self.BEYOND.get(self._beyond(node) or "", ())))  # told apart (:meth:`seen`)
        gaps = []
        if self._framed_by(node) is not None or self._framed(node) is not None:
            gaps = [f"{self.scene.name(node)}.{self.GAPS}" for size, wrap in zip(self.scene.get(node, "coverage"), "UV") if 0.0 < size < 1.0 and self.scene.get(node, f"wrap{wrap}")][:1]
            held.update(dict.fromkeys(self.FRAMED))  # told with how it lies
        return gaps + [f"{self.scene.name(node)}.{attr} is left out" for attr, plain in self.UNPLACED.items() if held[attr] not in (None, plain)]

    def _links(self, node: MaNode, scene: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
        """What is wired into *node*, past the nodes Maya puts between two units. A plug
        of the scene's (:meth:`of_scene`) is a source of its own, by its whole name,
        listed in *scene* with its node's type."""
        out: List[Dict[str, Any]] = []
        for plug, (uid, given) in node.sources.items():
            source = self.text.nodes[uid]
            while source.type == "unitConversion" and "input" in source.sources:
                uid, given = source.sources["input"]
                source = self.text.nodes[uid]
            if self._is_reference(node, plug):
                continue
            link = {"source": self.scene.name(source), "output": given, "target": self.scene.name(node), "input": plug}
            ends = [("input_of", node, plug)]
            if self.of_scene(source):
                link.update(source=f"{link['source']}.{given}", output="out")
                if scene is not None:
                    scene[link["source"]] = source.type
            else:
                ends.append(("output_of", source, given))
            for key, end, attr in ends:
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
        path = self._found(said)
        # Named by the place of its number (``a.<f>.png``): one image of it stands for them all.
        return (TiledPath.representative(path) or path) if TiledPath.is_frame_sequence(path) else path

    def _found(self, said: str) -> str:
        """The path *said*, as the file spells it, where this machine has it (:meth:`file`)."""
        whole = FileUtils.is_absolute(said)  # on whichever system it was written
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
    def sections(self, worn: Mapping[str, Iterable[MaNode]], faults: Optional[Containment] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
        """``(entries, names)``: the entry of each material that has one, and every material
        *worn* (``{object: its materials}``), whichever has an entry or none, each named by its
        shader, whose name no other node has. *faults* holds a fault to the material it is met at;
        without it one is raised."""
        faults = faults or Containment(strict=True)
        objects: Dict[int, List[str]] = {}
        for wearer, shaders in worn.items():
            for shader in shaders:
                held = objects.setdefault(shader.id, [])
                if wearer not in held:
                    held.append(wearer)
        shaders = [self.text.nodes[uid] for uid in objects]
        entries = [
            faults.step(("material", shader.id), f"The material {shader.name} could not be read: it arrives plain", self.entry, shader, objects[shader.id], shader.name)
            for shader in shaders
        ]
        return [entry for entry in entries if entry], [shader.name for shader in shaders]

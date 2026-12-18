# !/usr/bin/python
# coding=utf-8
"""A material of a ``.ma``: the shader, what feeds it and the group that wears it."""

import os
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.textures.uv_placement import UvPlacement
from pythontk.file_utils.ma_file.ma_shaders import MaShaders
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class _Plug(NamedTuple):
    """An output, and whether it is a color (or one number)."""

    node: MaNode
    name: str
    whole: bool


class MaShading:
    """The materials of one ``.ma``, each a ``standardSurface`` built from what was read
    of it (``MaterialReading.entry``), its images named where they live.

    Example:
        >>> MaShading(scene).material("brass", {"props": {"metallic": 1.0}})
        <MaNode brassSG>
    """

    SHADER = "standardSurface"
    #: ``{channel: (the shader's input, the output of an image it takes)}``.
    SLOTS: Dict[str, Tuple[str, str]] = {name: slot for name, slot in MaShaders.SHADER_ATTRS[SHADER]._asdict().items() if slot}
    #: ``{the shader's input: the value of a reading it holds}``.
    VALUES: Dict[str, str] = MaShaders.value_attrs(SHADER)
    #: An image's own ways out, what Maya wires from its placement (equal names left out).
    PLACED = ("coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger", "wrapU", "wrapV", "repeatUV",
              "vertexUvOne", "vertexUvTwo", "vertexUvThree", "vertexCameraOne", "noiseUV", "offset", "rotateUV")  # fmt: skip
    #: ``{what a chooser of UV sets gives: the placement's input}``.
    CHOSEN = {"outUv": "uvCoord", "outVertexUvOne": "vertexUvOne", "outVertexUvTwo": "vertexUvTwo",
              "outVertexUvThree": "vertexUvThree", "outVertexCameraOne": "vertexCameraOne"}  # fmt: skip
    #: ``{the image node's input: the color manager's output}``.
    MANAGED = {"cme": "cme", "cmcf": "cfe", "cmcp": "cfp", "ws": "wsn"}
    NORMALS = ("normal", "coatNormal")
    #: A map's scale and bias as a node makes them: as it is, or inverted.
    TURNS = ((1.0, 0.0), (-1.0, 1.0))

    def __init__(self, scene: MaText):
        self.scene = scene
        self.notices: List[str] = []  #: What of a material was not built, each a sentence.
        #: The placements of each shading group's images that read a UV set by name, and the
        #: node that gives a placement another set than a mesh's first, with the meshes it has.
        self._by_set: Dict[int, List[Tuple[str, MaNode]]] = {}
        self._choosers: Dict[int, Tuple[MaNode, List[int]]] = {}

    # ------------------------------------------------------------------ the whole
    def material(self, name: str, entry: Optional[Mapping[str, Any]] = None) -> MaNode:
        """Build the material *name* from its *entry*, and return its shading group."""
        shader = self.scene.make(self.SHADER, name)
        maps = self.maps(entry) if entry else []
        stated = {str(m["channel"]): m for m in maps}
        into = {channel: (shader, attr) for channel, (attr, _out) in self.SLOTS.items()}
        if "ambientOcclusion" in stated:  # no input of its own: multiplied into the color
            over = self._utility("multiplyDivide")
            self.scene.put(over, "input1", 1.0, 1.0, 1.0, kind="float3")
            self._drive(_Plug(over, "output", True), *into["baseColor"])
            into["baseColor"], into["ambientOcclusion"] = (over, "input1"), (over, "input2")
        if "bump" in stated:  # over the normal map, where there is one
            over = self._utility("bump2d")
            self._drive(_Plug(over, "outNormal", True), *into["normal"])
            into["normal"], into["bump"] = (over, "normalCamera"), (over, "bumpValue")
        files: Dict[Any, Tuple[MaNode, MaNode]] = {}
        for stated_map in maps:
            why = self.refuses(stated_map) or self._map(stated_map, into, files)
            if why:
                self.notices.append(f"{name}: {stated_map['channel']}: {why}")
        if "opacity" in stated:  # a cutout leaf, not a solid
            self.scene.put(shader, "thinWalled", True)
        self._values(shader, into, (entry or {}).get("props") or {})
        group = self.group(shader)
        self._by_set[group.id] = [(uv.uv_set, placed) for (_path, _data, uv), (_image, placed) in files.items() if uv.uv_set]
        return group

    def read_sets(self, group: MaNode, shape: MaNode) -> None:
        """Have the images of *group*'s material that read a UV set by name
        (``UvPlacement.uv_set``) read it of the mesh *shape*, which wears it and names its
        sets (``MaParts.sets``). A mesh's first is read with nothing said."""
        for name, placed in self._by_set.get(group.id, ()):
            plug = next((p for p, said in shape.values.items() if said == name and p.endswith(".uvSetName")), "uvSet[0]")
            if plug.startswith("uvSet[0]"):
                continue
            chooser, shapes = self._choosers.get(placed.id) or (None, [])
            if chooser is None:
                chooser = self.scene.make("uvChooser", "uvChooser1")
                self._choosers[placed.id] = chooser, shapes
                for out, into in self.CHOSEN.items():
                    self.scene.wire(chooser, out, placed, into)
            if shape.id not in shapes:
                self.scene.wire(shape, plug, chooser, f"uvs[{len(shapes)}]")
                shapes.append(shape.id)

    @classmethod
    def maps(cls, entry: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        """The maps of *entry* to build: those it states, and what the names of its other
        files tell (``MaterialReading.placement``)."""
        placed = MaterialReading.placement(entry, built=lambda stated: not cls.refuses(stated))
        maps = list(placed["stated"])
        driven = {stated["channel"] for stated in maps}
        return maps + [told for told in MaterialReading.named_maps(placed["named"]) if told["channel"] not in driven]

    @classmethod
    def refuses(cls, stated: Mapping[str, Any]) -> Optional[str]:
        """Why the shader does not take the map *stated* from its image as it is;
        ``None`` where it does."""
        read, channel = MaterialFamilies.read_of(stated), str(stated.get("channel"))
        turn = read.get("scale", 1.0), read.get("bias", 0.0)
        if turn not in cls.TURNS:
            return f"a scale of {turn[0]:g} with a bias of {turn[1]:g} is no inversion, and no node here builds it"
        if channel not in cls.SLOTS and channel not in ("ambientOcclusion", "bump"):
            return "a standardSurface has no input for it"
        if channel in cls.NORMALS and (read.get("output") or turn != cls.TURNS[0]):
            return "a normal map is read whole, as it is"
        return None

    def group(self, shader: MaNode) -> MaNode:
        """The shading group that wears *shader*, made as Maya makes one: in its render
        partition, its shader in the list of materials."""
        ma = self.scene
        group = ma.make("shadingEngine", f"{shader.name}SG", None, 'setAttr ".ihi" 0', 'setAttr ".ro" yes')
        info = ma.make("materialInfo", "materialInfo1")
        ma.wire(shader, "oc", group, "ss")
        ma.wire(group, "msg", info, "sg")
        ma.wire(shader, "msg", info, "m")
        ma.wire(group, "pa", self._default("renderPartition"), "st", "-na")
        ma.wire(shader, "msg", self._default("defaultShaderList1"), "s", "-na")
        return group

    # ------------------------------------------------------------------ the maps
    def _map(self, stated: Mapping[str, Any], into: Mapping[str, Tuple[MaNode, str]], files: Dict[Any, Tuple[MaNode, MaNode]]) -> Optional[str]:
        """Wire one map into its place, its image shared with the material's others."""
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        channel, path = str(stated["channel"]), str(stated["file"])
        read = MaterialFamilies.read_of(stated)
        held = MapRegistry().get(MapRegistry.resolve_type_from_channel(channel))
        data = held is None or held.color_space != "sRGB"
        output = read.get("output")
        if output == "a":  # the same however the node reads the color
            data = next((was for file, was, _uv in files if file == os.path.normcase(path)), data)
        uv = UvPlacement.of(stated.get("uv"))
        key = os.path.normcase(path), data, uv
        if key not in files:
            files[key] = self.image(path, data, uv)
        image = files[key][0]
        if channel in self.NORMALS:
            bump = self._utility("bump2d")
            self.scene.put(bump, "bumpInterp", 1)  # a tangent-space normal, read through this link
            self.scene.wire(image, "outAlpha", bump, "bumpValue")
            self._drive(_Plug(bump, "outNormal", True), *into[channel])
            return None
        plain = "outAlpha" if channel == "bump" else self.SLOTS.get(channel, ("", "outColor"))[1]
        out = f"outColor{output.upper()}" if output and output != "a" else "outAlpha" if output else plain
        if out == "outAlpha" and not output:
            self.scene.put(image, "alphaIsLuminance", True)
        source = _Plug(image, out, out == "outColor")
        if "scale" in read:
            turned = self._utility("reverse")
            self.scene.wire(image, out, turned, "input" if source.whole else "inputX")
            source = _Plug(turned, "output" if source.whole else "outputX", source.whole)
        if channel == "specularWeight" and self._is_level(path):
            self.scene.put(image, "colorGain", 2.0, 2.0, 2.0, kind="float3")
            self.scene.put(image, "alphaGain", 2.0)
        self._drive(source, *into[channel])
        return None

    @staticmethod
    def _is_level(path: str) -> bool:
        """Whether *path* is named as a specular level: 0.5 is the common reflection there,
        where the shader's weight has 1."""
        from pythontk.core_utils.engines.textures.map_factory._map_factory import MapFactory

        return MapFactory.resolve_map_type(path) == "Specular_Level"

    def image(self, path: str, data: bool = False, uv: UvPlacement = UvPlacement()) -> Tuple[MaNode, MaNode]:
        """``(a file node of the image at *path*, its placement)``, as Maya wires them.

        Parameters:
            data: Its numbers are taken as they are, not as a color.
            uv: How it lies on the surface's UVs.
        """
        ma = self.scene
        image, placed = ma.make("file", "file1"), self._utility("place2dTexture")
        ma.put(image, "fileTextureName", path.replace("\\", "/"), kind="string")
        linear = os.path.splitext(path)[1].lower() in (".exr", ".hdr")
        if data or linear:
            ma.put(image, "colorSpace", "Raw" if data else "scene-linear Rec.709-sRGB", kind="string")
            ma.put(image, "ignoreColorSpaceFileRules", data)
        tiling = self._tiling(path)
        if tiling:
            ma.put(image, "uvTilingMode", tiling)
        if uv != UvPlacement():
            repeat, offset, rotate = uv.centered()
            ma.put(placed, "repeatUV", *repeat, kind="float2")
            ma.put(placed, "offset", *offset, kind="float2")
            ma.put(placed, "rotateUV", rotate)
        managed = self._default("defaultColorMgtGlobals")
        for into, out in self.MANAGED.items():
            ma.wire(managed, out, image, into)
        ma.wire(placed, "outUV", image, "uvCoord")
        ma.wire(placed, "outUvFilterSize", image, "uvFilterSize")
        for plug in self.PLACED:
            ma.wire(placed, plug, image, plug)
        ma.wire(image, "msg", self._default("defaultTextureList1"), "tx", "-na")
        return image, placed

    @staticmethod
    def _tiling(path: str) -> int:
        """Maya's tiling mode for the set the image at *path* is one tile of; 0 where it
        is one image."""
        from pythontk.core_utils.engines.textures.map_factory._map_factory import MapFactory
        from pythontk.file_utils.tiled_path import TiledPath

        tile = MapFactory.get_tile_token(path).lstrip("._").lower()
        if not tile or len(MapFactory.get_tile_paths(path)) < 2:
            return 0
        if TiledPath.scheme(tile) != "uvtile":
            return 3
        return 1 if tile[0] == "u" and "0" in tile[1:].split("_v", 1) else 2  # numbered from 0, or from 1

    # ------------------------------------------------------------------ the nodes
    def _default(self, name: str) -> MaNode:
        return self.scene.find(name)[0]

    def _utility(self, node_type: str) -> MaNode:
        node = self.scene.make(node_type, f"{node_type}1")
        self.scene.wire(node, "msg", self._default("defaultRenderUtilityList1"), "u", "-na")
        return node

    def _kids(self, node: MaNode, attr: str) -> List[str]:
        return self.scene.children_of(node, self.scene.long(node, attr) or attr)

    def _drive(self, source: _Plug, node: MaNode, attr: str) -> None:
        """Wire *source* into *attr*: one number into each part of a color."""
        parts = [] if source.whole else self._kids(node, attr)
        for part in parts or [attr]:
            self.scene.wire(source.node, source.name, node, part)

    def _values(self, shader: MaNode, into: Mapping[str, Tuple[MaNode, str]], props: Mapping[str, Any]) -> None:
        """Set what the shader holds beside its maps."""
        from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk

        for attr, number in MaterialWalk.inputs({"values": self.VALUES}, props).items():
            node = shader
            if attr == "baseColor":  # on the multiply, where an occlusion goes over it
                node, attr = into["baseColor"]
            kids = self._kids(node, attr)
            if any(plug in node.sources for plug in (attr, *kids)):
                continue
            numbers: Sequence[float] = number if isinstance(number, (list, tuple)) else [number]
            if kids:
                numbers = numbers if len(numbers) == 3 else [sum(numbers) / len(numbers)] * 3
                self.scene.put(node, attr, *map(float, numbers), kind="float3")
            else:
                self.scene.put(node, attr, float(sum(numbers) / len(numbers)))

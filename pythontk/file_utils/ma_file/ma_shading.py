# !/usr/bin/python
# coding=utf-8
"""A material of a ``.ma``: the shader, what feeds it and the group that wears it."""

import math
import os
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from pythontk.core_utils.engines.rig_graph.rig_model import RigNode
from pythontk.core_utils.engines.scene_export.material_reading import MaterialReading
from pythontk.core_utils.engines.scene_export.material_record import MaterialFamilies
from pythontk.core_utils.engines.textures.image_sequence import ImageSequence
from pythontk.core_utils.engines.textures.uv_placement import UvPlacement
from pythontk.file_utils.ma_file.ma_expression import MaExpression
from pythontk.file_utils.ma_file.ma_sequences import MaSequences
from pythontk.file_utils.ma_file.ma_shaders import MaShaders
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.workspace import Workspace
from pythontk.file_utils.remote_paths import RemotePaths


class _Plug(NamedTuple):
    """An output, and whether it is a color (or one number)."""

    node: MaNode
    name: str
    whole: bool


class _Kind(NamedTuple):
    """A shader type as a material is written in it."""

    type: str
    slots: Dict[str, Tuple[str, str]]  #: ``{channel: (its input, the output of an image it takes)}``.
    row: Mapping[str, Any]  #: Its row of ``MaMaterials.NODE_TABLE``: which value each input holds.


class MaShading:
    """The materials of one ``.ma``, each built from what was read of it
    (``MaterialReading.entry``) as the shader it names (:meth:`kind_of`), its images named
    where they live.

    Example:
        >>> MaShading(scene).material("brass", {"props": {"metallic": 1.0}})
        <MaNode brassSG>
    """

    SHADER = "standardSurface"  #: What a material is written as, by default.
    #: What it is written as where its entry names it (``shader_type``): the surfaces every
    #: Maya makes with no plug-in, each fed through nodes.
    SHADERS = (SHADER, "openPBRSurface", "lambert", "blinn", "phong", "phongE", MaShaders.UNLIT)
    #: ``{shader: the switch that has its opacity cut it out}``.
    THIN = {"standardSurface": "thinWalled", "openPBRSurface": "geometryThinWalled"}
    #: The default shaders Maya's scenes have had, this file's first: what a material named as
    #: one of them is.
    DEFAULT_SHADERS = ("standardSurface1", "lambert1")
    #: An image's own ways out, what Maya wires from its placement (equal names left out).
    PLACED = ("coverage", "translateFrame", "rotateFrame", "mirrorU", "mirrorV", "stagger", "wrapU", "wrapV", "repeatUV",
              "vertexUvOne", "vertexUvTwo", "vertexUvThree", "vertexCameraOne", "noiseUV", "offset", "rotateUV")  # fmt: skip
    #: ``{what a chooser of UV sets gives: the placement's input}``.
    CHOSEN = {"outUv": "uvCoord", "outVertexUvOne": "vertexUvOne", "outVertexUvTwo": "vertexUvTwo",
              "outVertexUvThree": "vertexUvThree", "outVertexCameraOne": "vertexCameraOne"}  # fmt: skip
    #: What lays an image, of a placement: what one that lays as another does takes of it (:meth:`_around`).
    LAID = ("repeatUV", "offset", "rotateUV")
    #: ``{the image node's input: the color manager's output}``.
    MANAGED = {"cme": "cme", "cmcf": "cfe", "cmcp": "cfp", "ws": "wsn"}
    NORMALS = ("normal", "coatNormal")
    #: Two values of a material within this are one: what a scene's single precision leaves.
    ALIKE = MaterialFamilies.ALIKE

    def __init__(self, scene: MaText, project: Optional[Workspace] = None):
        self.scene = scene
        #: The project the file is written in: an image inside it is named by its path in it,
        #: as Maya names a file of its project, so the file still finds it when the project moves.
        self.project = project
        self.notices: List[str] = []  #: What of a material was not built, each a sentence.
        #: Each shading group :meth:`material` returned -> the shader it wears (:meth:`shader_of`).
        self._shaders: Dict[int, MaNode] = {}
        self._kinds: Dict[int, _Kind] = {}  # each shader made -> what it is written as
        self._into: Dict[int, Mapping[str, Tuple[MaNode, str]]] = {}  # each shader made -> where each channel of it goes
        self._laid: Dict[int, Dict[str, MaNode]] = {}  # and what lays each of its maps
        #: Each placement made -> how it lays its images, and which of its words the scene moves.
        self._lies: Dict[int, Tuple[UvPlacement, Set[str]]] = {}
        #: Each placement made, by the one that lays as it does and the word its images are shown by past their edges.
        self._edges: Dict[Tuple[int, Optional[str]], MaNode] = {}
        self._framed: Set[int] = set()  # each placement made whose frame places its images (:meth:`_frames`)
        #: And the expression that works its offset out, with the input each word is (:meth:`_swing`).
        self._swung: Dict[int, Tuple[MaNode, Dict[str, str]]] = {}
        #: Each shader made -> the image of each map, and which of its tints the map reads through.
        self._images: Dict[int, Dict[str, Tuple[MaNode, str]]] = {}
        self._numbers: Dict[int, Tuple[str, float]] = {}  # what holds a file node's image of a sequence (:meth:`_number_of`)
        #: The placements of each shading group's images that read a UV set by name, and the
        #: node that gives a placement another set than a mesh's first, with the meshes it has.
        self._by_set: Dict[int, List[Tuple[str, MaNode]]] = {}
        self._choosers: Dict[int, Tuple[MaNode, List[int]]] = {}
        #: Each shading group -> the nodes made under a name its entry stated (:meth:`named_of`);
        #: under None, those of the material being built.
        self._named: Dict[Optional[int], Dict[str, MaNode]] = {}

    # ------------------------------------------------------------------ the whole
    def material(
        self,
        name: str,
        entry: Optional[Mapping[str, Any]] = None,
        plays: Sequence[Mapping[str, Any]] = (),
        seen: Mapping[str, Mapping[str, Any]] = MappingProxyType({}),
    ) -> MaNode:
        """Build the material *name* from its *entry*, and return its shading group. *plays* is
        its reading at each frame the scene plays (``MaterialReading.playing``), where it plays
        any: a map that moves is laid by a node that can move it so (:meth:`_swing`). *seen* is
        how each map is seen (``MaMaterials.seen``).

        A material named as a shader every scene has (Maya's default, ``standardSurface1``)
        is that shader, in the shading group every scene has, while *entry* states it as
        Maya makes it (:meth:`_as_made`); one named as another Maya's default (``lambert1``,
        before Maya 2024) is a name Maya made, so it is this one's default too. Nothing is
        said on that shader: Maya's import leaves the nodes every scene has as they are. So
        one a person changed is a material of its own, made as any other name is: numbered
        where the file has it."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        own = self._own(self.DEFAULT_SHADERS[0]) if name in self.DEFAULT_SHADERS else None
        if own is not None and self._as_made(own, entry):
            group = self._own("initialShadingGroup", "shadingEngine") or self.group(own)
            self._by_set[group.id], self._shaders[group.id] = [], own
            return group
        self._named[None] = {}
        kind = self.kind_of(entry or {})
        shader = self.scene.make(kind.type, name)
        self._kinds[shader.id] = kind
        source = (entry or {}).get("shader_type")
        if source and source not in self.SHADERS and not entry.get("unlit") and MaterialReading.family_of(source) is None:
            self.scene.give(shader, MaShaders.SOURCE, source)
        if "base_weight" not in kind.row["values"].values():  # it goes into the color it scales
            entry = MaterialReading.without_base_weight(entry or {})
        maps = self.maps(entry, kind.type) if entry else []
        stated = {str(m["channel"]): m for m in maps}
        into = {channel: (shader, attr) for channel, (attr, _out) in kind.slots.items()}
        named = {channel: m.get("names") or {} for channel, m in stated.items()}
        if "ambientOcclusion" in stated:  # no input of its own: multiplied into the color
            # The multiply is the occlusion's node: it takes the name that map states.
            over = self._utility("multiplyDivide", named["ambientOcclusion"].get("multiply"))
            self.scene.put(over, "input1", 1.0, 1.0, 1.0, kind="float3")
            self._drive(_Plug(over, "output", True), *into["baseColor"])
            into["baseColor"], into["ambientOcclusion"] = (over, "input1"), (over, "input2")
        if "bump" in stated:  # over the normal map, where there is one
            over = self._utility("bump2d", named["bump"].get("bump"))
            self._drive(_Plug(over, "outNormal", True), *into["normal"])
            into["normal"], into["bump"] = (over, "normalCamera"), (over, "bumpValue")
            if "depth" in (seen.get("bump") or {}):
                self.scene.put(over, "bumpDepth", seen["bump"]["depth"])
        files: Dict[Any, Tuple[MaNode, MaNode, Dict[str, Any], MaNode]] = {}
        laid: Dict[str, MaNode] = {}
        images = self._images[shader.id] = {}
        moved = MaterialReading.moved(plays)
        tints, shown = (MaterialReading.moved(plays, what) for what in ("tint", "sequence"))
        frames = self._frames(maps, seen, plays, moved)
        # An alpha last: its image is read as the color it is of is, which that map says.
        for stated_map in sorted(maps, key=lambda told: MaterialFamilies.read_of(told).get("output") == "a"):
            look = seen.get(stated_map["channel"]) or {}
            why = self.refuses(stated_map, kind.type) or self._map(stated_map, kind, into, files, laid, images, moved, tints, shown, look, frames)
            if not why and look.get("beyond") == "clip" and self._root(stated_map) not in frames:
                why = MaMaterials.CUT
            if why:
                self.notices.append(f"{name}: {stated_map['channel']}: {why}")
        if "opacity" in stated and kind.type in self.THIN:  # a cutout leaf, not a solid
            self.scene.put(shader, self.THIN[kind.type], True)
        self._values(shader, into, (entry or {}).get("props") or {})
        self._into[shader.id] = into
        self._laid[shader.id] = laid
        for placed in {node.id: node for node in laid.values()}.values():
            self._swing(placed, *self._lies[placed.id])
        group = self.group(shader, (entry or {}).get("group"))
        by_set = {node.id: (uv.uv_set, node) for (_path, _data, uv, *_how), (_image, placed, _ways, lays) in files.items() for node in (placed, lays)}
        self._by_set[group.id] = list(by_set.values())
        self._shaders[group.id] = shader
        self._named[group.id] = self._named.pop(None)
        return group

    @classmethod
    def kind_of(cls, entry: Mapping[str, Any]) -> _Kind:
        """What the material of *entry* is written as: Maya's unlit model where it draws
        unlit, the shader it names (``shader_type``) where that is one of :attr:`SHADERS`,
        else :attr:`SHADER`. One that can no longer say all the entry states, a map or a lobe
        a person gave it in another app, is :attr:`SHADER` too.

        Example:
            >>> MaShading.kind_of({"shader_type": "lambert", "props": {"base_color": [1, 0, 0]}}).type
            'lambert'
            >>> MaShading.kind_of({"shader_type": "lambert", "props": {"metallic": 1.0}}).type
            'standardSurface'
        """
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        named = MaShaders.UNLIT if entry.get("unlit") else entry.get("shader_type")
        for kind in (named, cls.SHADER) if named in cls.SHADERS else (cls.SHADER,):
            row = MaMaterials.NODE_TABLE[kind]
            held = {answer["name"] if isinstance(answer, Mapping) else answer for answer in row["values"].values()}
            if kind == cls.SHADER or not (
                MaterialFamilies.beyond(entry.get("props") or {}, held, MaMaterials.UNSAID.get(kind))
                or any(cls.refuses(stated, kind) for stated in cls.maps(entry, kind))
            ):
                break
        slots = {channel: slot for channel, slot in MaShaders.SHADER_ATTRS[kind]._asdict().items() if slot}
        for (of, channel), others in MaShaders.SLOT_ALTERNATES.items():
            if of == kind and MaText.new().long(MaText.new().make(kind, kind), slots[channel][0]) is None:
                slots[channel] = others[0]
        return _Kind(kind, slots, row)

    @classmethod
    def as_maya_makes(cls, scene: MaText, shader: MaNode) -> bool:
        """Whether *shader* of *scene* is Maya's default shader as Maya makes it: a node
        every scene has (:attr:`DEFAULT_SHADERS`), nothing wired into it, and read as a new
        scene's reads (a file Maya saved states its values all the same). What a reader
        lands as its own app's default, no material: the default a write states of none.

        Example:
            >>> MaShading.as_maya_makes(scene, scene.find("standardSurface1")[0])
            True
        """
        if not (shader.default and shader.name in cls.DEFAULT_SHADERS) or shader.sources:
            return False
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        new = MaText.new()
        return cls(new)._as_made(new.find(shader.name)[0], MaMaterials(MaTextScene(scene)).entry(shader))

    def _as_made(self, shader: MaNode, entry: Optional[Mapping[str, Any]]) -> bool:
        """Whether *entry* states the default *shader* as Maya makes it: no map, and each
        value it gives the one the shader reads as (``MaMaterials.entry``, the reading every
        material of a file is given)."""
        if not entry:
            return True
        if self.maps(entry):
            return False
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        made = (MaMaterials(MaTextScene(self.scene)).entry(shader) or {}).get("props") or {}

        def alike(one: Any, two: Any) -> bool:
            a, b = ([*v] if isinstance(v, (list, tuple)) else [v] for v in (one, two))
            a, b = a * (len(b) if len(a) == 1 else 1), b * (len(a) if len(b) == 1 else 1)
            return len(a) == len(b) and all(math.isclose(x, y, abs_tol=self.ALIKE) for x, y in zip(a, b))

        return all(alike(value, made[key]) for key, value in (entry.get("props") or {}).items() if key in made)

    def shader_of(self, group: MaNode) -> MaNode:
        """The shader *group*, a shading group :meth:`material` returned, wears: the one
        place to ask, since the default group's wire to the default shader is one no file
        states."""
        return self._shaders[group.id]

    def say(self, group: MaNode, playing: Mapping[str, Any]) -> None:
        """Set what the material :meth:`material` made as *group* holds, where its maps lie,
        what tints them and which image of a sequence they show, to *playing* (``MaterialReading.playing``; ``MaParts.replay`` hears it say what
        plays)."""
        shader = self.shader_of(group)
        if shader.id in self._into:
            self._values(shader, self._into[shader.id], playing.get("props") or {})
        for channel, placed in self._laid.get(shader.id, {}).items():
            if channel in (playing.get("uv") or {}):
                self.lay(placed, UvPlacement.of(playing["uv"][channel]))
        for channel, tint in (playing.get("tint") or {}).items():
            if channel in self._images.get(shader.id, {}):
                self.tint(*self._images[shader.id][channel], tint)
        for channel, held in (playing.get("sequence") or {}).items():
            if channel in self._images.get(shader.id, {}):
                image, (attr, offset) = self._images[shader.id][channel][0], self._number_of(shader, channel)
                self.scene.put(image, attr, held["image"] + offset)

    def named_of(self, group: MaNode) -> Dict[str, MaNode]:
        """``{a name the entry stated of one of its maps' nodes: the node made under it}``
        for the material of *group*, a shading group :meth:`material` returned. Asked by
        material: two may each name a node alike, and the file numbers the second."""
        return dict(self._named.get(group.id) or {})

    def _name(self, name: Optional[str], node: MaNode) -> MaNode:
        """Hold *node* as the one made under *name*, where the entry stated one (:meth:`named_of`)."""
        if name:
            self._named.setdefault(None, {})[name] = node
        return node

    def read_sets(self, group: MaNode, shape: MaNode, shown: str = "") -> None:
        """Have the images of *group*'s material that read a UV set by name
        (``UvPlacement.uv_set``) read it of the mesh *shape*, which wears it and names its
        sets (``MaParts.sets``), and those that name none read *shown*, the set the app that
        stated it draws that mesh by. A mesh's first is read with nothing said."""
        for name, placed in self._by_set.get(group.id, ()):
            plug = next((p for p, said in shape.values.items() if said == (name or shown) and p.endswith(".uvSetName")), "uvSet[0]")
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
    def maps(cls, entry: Mapping[str, Any], kind: str = SHADER) -> List[Mapping[str, Any]]:
        """The maps of *entry* to build: those it states, and what the names of its other
        files tell (``MaterialReading.placement``)."""
        placed = MaterialReading.placement(entry, built=lambda stated: not cls.refuses(stated, kind))
        maps = list(placed["stated"])
        driven = {stated["channel"] for stated in maps}
        return maps + [told for told in MaterialReading.named_maps(placed["named"]) if told["channel"] not in driven]

    @classmethod
    def refuses(cls, stated: Mapping[str, Any], kind: str = SHADER) -> Optional[str]:
        """Why a shader of type *kind* does not take the map *stated* from its image as it is;
        ``None`` where it does."""
        from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        read, channel = MaterialFamilies.read_of(stated), str(stated.get("channel"))
        slot = MaShaders.get_attr(kind, {"ambientOcclusion": "baseColor", "bump": "normal"}.get(channel, channel))
        if slot is None:
            return f"a {kind} has no input for it"
        values = MaMaterials.NODE_TABLE[kind]["values"]
        if slot[0] in values and slot[0] not in MaterialWalk.units({"values": values}):
            return f"a {kind} holds it in a form no image gives"
        if channel in cls.NORMALS and (read.get("output") or MaterialFamilies.turn_of(stated) != MaterialFamilies.AS_IT_IS):
            return "a normal map is read whole, as it is"
        return None

    def group(self, shader: MaNode, name: Optional[str] = None) -> MaNode:
        """The shading group that wears *shader*, made as Maya makes one: in its render
        partition, its shader in the list of materials. Under *name* where a material
        states one, else Maya's own for it (the shader's name and ``SG``)."""
        ma = self.scene
        named = MaText.spelled(name) if name else MaShaders.group_name(shader.name)
        group = ma.make("shadingEngine", named, None, 'setAttr ".ihi" 0', 'setAttr ".ro" yes')
        info = ma.make("materialInfo", "materialInfo1")
        ma.wire(shader, "oc", group, "ss")
        ma.wire(group, "msg", info, "sg")
        ma.wire(shader, "msg", info, "m")
        ma.wire(group, "pa", self._default("renderPartition"), "st", "-na")
        ma.wire(shader, "msg", self._default("defaultShaderList1"), "s", "-na")
        return group

    # ------------------------------------------------------------------ the maps
    @staticmethod
    def _root(stated: Mapping[str, Any]) -> str:
        """The channel of the map whose placement lays the map *stated*: its own, or the one it shares."""
        return str((stated.get("uv") or {}).get("shares") or stated["channel"])

    @classmethod
    def _frames(
        cls, maps: Sequence[Mapping[str, Any]], seen: Mapping[str, Mapping[str, Any]], plays: Sequence[Mapping[str, Any]], moved: Mapping[str, Set[str]]
    ) -> Dict[str, Tuple[bool, Optional[str]]]:
        """``{the root of maps that are clipped (:meth:`_root`): (whether their frame is worked out
        of a placement beside it, how the images of that one are shown past their edges)}``.

        A clipped image is one picture placed on the UVs: here the placement's frame, which *Wrap*
        cuts, where *Repeat UV* tiles inside it (``UvPlacement.framed``). It is the placement's own
        numbers, each part of a move one of them; one that turns or grows as it plays, or lies with
        an image that goes on past its edges, is worked out live (:meth:`_framing`). One that is no
        frame, at rest or as it plays, is left out."""
        words: Dict[str, List[Optional[str]]] = {}
        for stated in maps:
            words.setdefault(cls._root(stated), []).append((seen.get(stated["channel"]) or {}).get("beyond"))
        found: Dict[str, Tuple[bool, Optional[str]]] = {}
        for root, ways in words.items():
            stated = next((held for held in maps if held["channel"] == root), None)
            if "clip" not in ways or stated is None:
                continue
            uv = UvPlacement.of(stated.get("uv"))
            poses = [uv.framed(), *(UvPlacement.of(held["uv"][root]).framed() for held in plays if root in (held.get("uv") or {}))]
            if None in poses:
                continue
            even = all(math.isclose(*coverage, rel_tol=1e-5) for coverage, *_rest in poses)
            if any(pose[3] != poses[0][3] or not even and pose[2] != poses[0][2] for pose in poses):
                continue  # it passes a scale of 0, or a sheared picture, between two frames
            others = [way for way in ways if way != "clip"]
            slides = all(word.startswith("offset") for word in moved.get(root) or ()) and (uv.about is None or root not in moved)
            found[root] = bool(others) or not slides, (others or [None])[0]
        return found

    def _map(
        self,
        stated: Mapping[str, Any],
        kind: _Kind,
        into: Mapping[str, Tuple[MaNode, str]],
        files: Dict[Any, Tuple[MaNode, MaNode, Dict[str, Any], MaNode]],
        laid: Dict[str, MaNode],
        images: Dict[str, Tuple[MaNode, str]],
        moved: Mapping[str, Set[str]] = MappingProxyType({}),
        tints: Mapping[str, Set[str]] = MappingProxyType({}),
        shown: Mapping[str, Set[str]] = MappingProxyType({}),
        look: Mapping[str, Any] = MappingProxyType({}),
        frames: Mapping[str, Tuple[bool, Optional[str]]] = MappingProxyType({}),
    ) -> Optional[str]:
        """Wire one map into its place, its image shared with the material's others that are
        seen alike (*look*, ``MaMaterials.seen``), and note its image (*images*) and what lays
        it (*laid*): the node that lays another, where the two share one, by the frame of a
        clipped one (*frames*, :meth:`_frames`). What the scene moves of how each map lies
        (*moved*), of its tint (*tints*), and of which image of a sequence it shows (*shown*), keeps two that are alike
        now apart."""
        from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        channel, path = str(stated["channel"]), str(stated["file"])
        names = stated.get("names") or {}  # what a person named of its nodes (``MaterialReading.MAP_NODES``)
        read = MaterialFamilies.read_of(stated)
        held = MapRegistry().get(MapRegistry.resolve_type_from_channel(channel))
        data = held is None or held.color_space != "sRGB"
        output = read.get("output")
        if output == "a":  # the same however the node reads the color
            data = next((key[1] for key in files if key[0] == os.path.normcase(path)), data)
        uv = UvPlacement.of(stated.get("uv"))
        shares = (stated.get("uv") or {}).get("shares")
        root = self._root(stated)
        plain = "outAlpha" if channel == "bump" else kind.slots.get(channel, ("", "outColor"))[1]
        clear = plain == "outTransparency"  # it takes what the image lets through, not what it covers
        plain = "outAlpha" if clear else plain
        out = f"outColor{output.upper()}" if output and output != "a" else "outAlpha" if output else plain
        side, tint = "a" if out == "outAlpha" else "rgb", MaterialReading.tint_of(stated)
        tinter = (stated.get("tint") or {}).get("shares")
        # One node an image, as it lies, as it is seen and as it is named: two named apart stay
        # two. And as it is tinted: its color and its alpha one way each.
        beyond = look.get("beyond")
        sequence, one = ImageSequence.of(stated.get("sequence")), (stated.get("sequence") or {}).get("shares")
        key = os.path.normcase(path), data, uv, names.get("image"), root if moved.get(root) or shares == channel else ""
        key = (*key, sequence, str(one or channel) if shown.get(one or channel) or one == channel else "", look.get("filter"), beyond)
        way = str(tint), str(tinter or channel) if tints.get(tinter or channel) or tinter == channel else ""
        while key in files and files[key][2].setdefault(side, way) != way:
            key = (*key, "")
        if key not in files:
            beside, other = frames.get(root, (False, None))
            if root in frames and root not in laid:  # what lays it is made first: it is no image's own, or its frame is
                laid[root] = first = self._utility("place2dTexture", names.get("placement"))
                self._edges[first.id, other if beside else beyond] = first
                self._framed.update(() if beside else (first.id,))
                if uv != UvPlacement():
                    self.lay(first, uv)
            around = self._around(laid[root], beyond, uv if beside else None) if root in laid else None
            image, around = self.image(path, data, uv, names.get("image"), names.get("placement"), around, sequence)
            lays = laid.get(root, around)
            self._edges[lays.id, beyond] = around
            for node, values in ((around, MaMaterials.BEYOND.get(beyond) or {}), (image, MaMaterials.FILTERS.get(look.get("filter")) or {})):
                for attr, value in values.items():
                    self.scene.put(node, attr, value)
            if beyond == "clip":
                self.scene.put(image, MaMaterials.PAST, 0.0, 0.0, 0.0, kind="float3")
            files[key] = image, around, {side: way}, lays
        image, _around, _ways, laid[channel] = files[key]
        images[channel] = image, side
        if tint and channel not in self.NORMALS:
            self.tint(image, side, tint)
        self._lies[laid.setdefault(root, laid[channel]).id] = uv, set(moved.get(root) or ())
        if channel in self.NORMALS:
            bump = self._utility("bump2d", names.get("normal_map"))
            self.scene.put(bump, "bumpInterp", 1)  # a tangent-space normal, read through this link
            self.scene.wire(image, "outAlpha", bump, "bumpValue")
            self._drive(_Plug(bump, "outNormal", True), *into[channel])
            return None
        if out == "outAlpha" and not output:
            self.scene.put(image, "alphaIsLuminance", True)
        source = _Plug(image, out, out == "outColor")
        before, inverted, after = turn = MaterialFamilies.turn_of(stated)
        if clear and out == "outAlpha" and turn == MaterialFamilies.AS_IT_IS:
            source, clear = _Plug(image, "outTransparency", True), False
        elif clear and after == 1.0:
            inverted, clear = not inverted, False
        # The one name a map states of a multiply is its first's: the one that puts an
        # occlusion in (``material``), else its gain's.
        gain = None if channel in MaterialWalk.MULTIPLIED.values() else names.get("multiply")
        if before != 1.0:
            source = self._gained(source, before, gain)
        if inverted:
            turned = self._utility("reverse", names.get("invert"))
            self.scene.wire(source.node, source.name, turned, "input" if source.whole else "inputX")
            source = _Plug(turned, "output" if source.whole else "outputX", source.whole)
        if after != 1.0:
            source = self._gained(source, after, gain if before == 1.0 else None)
        if clear:
            turned = self._utility("reverse")
            self._drive(source, turned, "input" if source.whole else "inputX")
            source = _Plug(turned, "output" if source.whole else "outputX", source.whole)
        if channel == "specularWeight" and MaShaders.is_level(path):
            self.scene.put(image, "colorGain", 2.0, 2.0, 2.0, kind="float3")
            self.scene.put(image, "alphaGain", 2.0)
        self._drive(source, *into[channel])
        return None

    def _gained(self, source: _Plug, gain: float, name: Optional[str] = None) -> _Plug:
        """*source* times *gain*: a multiply after it, the number on its second input."""
        over = self._utility("multiplyDivide", name)
        self._drive(source, over, "input1")
        self.scene.put(over, "input2", gain, gain, gain, kind="float3")
        return _Plug(over, "output" if source.whole else "outputX", source.whole)

    def gain(self, shader: MaNode, channel: str) -> Optional[Tuple[MaNode, Tuple[str, ...]]]:
        """Where the gain of *shader*'s *channel* map is held: ``(a node, its plugs that
        hold the one number)``, what a scene drives to fade the map. A map with no gain
        is given one of 1, a multiply before the shader. ``None`` where no one map
        drives the channel through an input of the shader's own."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        ma = self.scene
        reader = MaMaterials(MaTextScene(ma))
        held = reader.gains(shader).get(channel)
        if held is not None:
            over = next(node for node in reader.network(shader) if reader.scene.name(node) == held[0])
            return over, tuple(self._kids(over, held[1]) or [held[1]])
        attr = self._kind(shader).slots.get(channel, ("", ""))[0]
        attr = attr and (ma.long(shader, attr) or attr)
        fed = [(shader, plug) for plug in (attr, *self._kids(shader, attr)) if plug in shader.sources] if attr else []
        feeds = {shader.sources[plug] for _node, plug in fed}
        if len(feeds) != 1 or channel not in {stated["channel"] for stated in reader.reading(shader)["maps"]}:
            return None
        uid, out = feeds.pop()
        ma.unwire(fed)
        made = self._gained(_Plug(ma.nodes[uid], out, bool(self._kids(ma.nodes[uid], out))), 1.0)
        self._drive(made, shader, attr)
        return made.node, tuple(self._kids(made.node, "input2"))

    def held(self, shader: MaNode, channel: str) -> Optional[Tuple[MaNode, Sequence[Any]]]:
        """Where *shader*'s material holds *channel*, a plug a rig graph names of it
        (``RigNode.MATERIAL``): ``(a node, its plugs)``, each by its name, or with the scale
        and the offset that make the graph's number the plug's. ``None`` where it holds no
        such thing, or one no rig can set alone."""
        of, word, part = (*channel.split(".", 2), "", "")[:3]
        if word == RigNode.GAIN:
            return self.gain(shader, of)
        if word == RigNode.PLACED:
            return self.placed(shader, of, part)
        if word == RigNode.TINT:
            return self.tinted(shader, of, *(*part.split("."), "")[:2])
        if word == RigNode.IMAGE:
            attr, offset = self._number_of(shader, of)
            return (self._images[shader.id][of][0], [(attr, 1.0, offset)]) if attr else None
        return self.value(shader, of, part) if word == RigNode.VALUE else None

    def placed(self, shader: MaNode, channel: str, word: str) -> Optional[Tuple[MaNode, List[Tuple[str, float, float]]]]:
        """Where *word* (``scale.x``, ``offset.y``, ``rotation``) of how *shader*'s *channel*
        map lies is held: ``(a node, [(its plug, a scale, an offset)])``, the plug's number of
        the word's: its placement, or the expression that works its offset out
        (:meth:`_swing`). ``None`` where none holds the word alone (the point it turns about
        moves too)."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        node = self._laid.get(shader.id, {}).get(channel)
        if node is None:
            return None
        if not word.startswith("offset"):
            if node.id in self._framed:  # its frame's place is of its turn and its scale too
                return None
            return node, [(attr, 1.0, 0.0) for attr, held in MaMaterials.PLACES.items() if held == word]
        made, inputs = self._swung.get(node.id, (node, {}))
        if word in inputs:
            return made, [(inputs[word], 1.0, 0.0)]
        uv, axis = self._lies[node.id][0], "xy".index(word[-1])
        attr = "translateFrame" if node.id in self._framed else "offset"
        here, there = (self._numbers_of(node, uv._replace(offset=tuple(v + by * (i == axis) for i, v in enumerate(uv.offset))))[attr] for by in (0.0, 1.0))
        ends = [(f"{attr}{way}", round(b - a, 9), a) for way, a, b in zip("UV", here, there) if abs(b - a) > 1e-9]
        return (node, [(attr, by, round(at - by * uv.offset[axis], 9)) for attr, by, at in ends]) if len(ends) == 1 and made is node else None

    def _number_of(self, shader: MaNode, channel: str) -> Tuple[str, float]:
        """``(the attribute that holds which image of its sequence *shader*'s *channel* map
        shows, what it is over that number)``: its file node's Image Number, or its Frame Offset
        where it plays by itself; ``("", 0)`` where it shows none."""
        image, _side = self._images.get(shader.id, {}).get(channel) or (None, "")
        return ("", 0.0) if image is None else self._numbers.get(image.id, ("", 0.0))

    def tint(self, image: MaNode, side: str, tint: Mapping[str, Sequence[float]]) -> None:
        """Have the file node *image* scale and offset its color, or its alpha (*side*,
        ``MaMaterials.TINTS``), by *tint* (``MaterialReading.tint_of``): one number for all
        three of a color, a color's mean for an alpha."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        for word, attr in MaMaterials.TINTS[side].items():
            parts = [float(v) for v in tint[word]]
            if side == "a":
                self.scene.put(image, attr, sum(parts) / len(parts))
            else:
                self.scene.put(image, attr, *(parts if len(parts) == 3 else parts * 3), kind="float3")

    def tinted(self, shader: MaNode, channel: str, word: str, part: str = "") -> Optional[Tuple[MaNode, List[str]]]:
        """Where *word* (``scale`` or ``bias``, a color's *part*) of the tint of *shader*'s
        *channel* map is held: ``(its file node, its plugs)``. ``None`` where it has no such
        map, or the map reads its image as one number and *part* is one of three."""
        from pythontk.file_utils.ma_file.ma_materials import MaMaterials

        image, side = self._images.get(shader.id, {}).get(channel) or (None, "")
        attr = MaMaterials.TINTS.get(side, {}).get(word)
        if attr is None or (part and side == "a"):
            return None
        plugs = self._kids(image, attr) or [attr]
        return image, [plugs["xyz".index(part)]] if part else plugs

    def value(self, shader: MaNode, value: str, part: str = "") -> Optional[Tuple[MaNode, List[Tuple[str, float, float]]]]:
        """Where *shader* holds its own *value*, by the name a reading gives it (a color's
        *part*, ``x``, ``y`` or ``z``; each of them, by one number, with none): ``(the shader,
        [(its plug, a scale, an offset)])``, what a scene drives, the plug's number of the
        value's. ``None`` where a map drives it."""
        from pythontk.core_utils.engines.scene_export.material_walk import MaterialWalk

        kind = self._kind(shader)
        units = MaterialWalk.units(kind.row).items()
        attr, *unit = next(((attr, 1.0 / scale, -offset / scale) for attr, (held, scale, offset) in units if held == value), (None,))
        node = shader
        if attr == kind.slots["baseColor"][0]:  # on the multiply, where an occlusion goes over it
            node, attr = self._into[shader.id]["baseColor"]
        kids = self._kids(node, attr) if attr else []
        if attr is None or part and not kids:
            return None
        plugs = [kids["xyz".index(part)]] if part else kids or [attr]
        fed = [node.sources[held][0] for held in {attr, *plugs} if held in node.sources]
        if any(not self.scene.nodes[uid].is_time_curve for uid in fed):  # its own keys are the driver's to replace
            return None
        return node, [(plug, *unit) for plug in plugs]

    def image(
        self,
        path: str,
        data: bool = False,
        uv: UvPlacement = UvPlacement(),
        name: Optional[str] = None,
        placement: Optional[str] = None,
        placed: Optional[MaNode] = None,
        sequence: Optional[ImageSequence] = None,
    ) -> Tuple[MaNode, MaNode]:
        """``(a file node of the image at *path*, its placement)``, as Maya wires them.

        Parameters:
            data: Its numbers are taken as they are, not as a color.
            uv: How it lies on the surface's UVs (:meth:`lay`).
            name: What the file node is named; Maya's own for one (``file1``) by default.
            placement: What its placement is named; Maya's own by default.
            placed: The placement that lays it with another image, laid already; one of its
                own by default.
            sequence: Which image it shows of the sequence the one at *path* is of; that one
                by default.
        """
        ma = self.scene
        image, laid = self._name(name, ma.make("file", MaText.spelled(name) if name else "file1")), placed is not None
        placed = placed or self._utility("place2dTexture", placement)
        own = RemotePaths.of_run().here(path)  # where it is for the person who asked for this file
        named = self.project.relative(own) if self.project else own.replace("\\", "/")
        ma.put(image, "fileTextureName", named, kind="string")
        linear = os.path.splitext(path)[1].lower() in (".exr", ".hdr")
        ma.put(image, "colorSpace", "Raw" if data else "scene-linear Rec.709-sRGB" if linear else "sRGB", kind="string")
        if data or linear:
            ma.put(image, "ignoreColorSpaceFileRules", data)
        if sequence is not None:
            ma.put(image, MaSequences.ON, True)
            self._numbers[image.id] = (MaSequences.NUMBER, 0.0) if sequence.start is None else (MaSequences.OFFSET, -1.0)
            if sequence.start is None:
                ma.put(image, MaSequences.NUMBER, sequence.image)
            else:
                ma.put(image, MaSequences.OFFSET, sequence.image - 1)
                plays = ma.make("expression", f"{image.name}_frame_EXP", None, 'setAttr -k on ".nds"')
                ma.put(plays, "ixp", MaSequences.said(sequence), kind="string")
                ma.wire(self._default("time1"), "o", plays, "tim")
                ma.wire(plays, "out[0]", image, MaSequences.NUMBER)
        tiling = 0 if sequence is not None else self._tiling(path)
        if tiling:
            ma.put(image, "uvTilingMode", tiling)
        if uv != UvPlacement() and not laid:
            self.lay(placed, uv)
        managed = self._default("defaultColorMgtGlobals")
        for into, out in self.MANAGED.items():
            ma.wire(managed, out, image, into)
        ma.wire(placed, "outUV", image, "uvCoord")
        ma.wire(placed, "outUvFilterSize", image, "uvFilterSize")
        for plug in self.PLACED:
            ma.wire(placed, plug, image, plug)
        ma.wire(image, "msg", self._default("defaultTextureList1"), "tx", "-na")
        return image, placed

    def _around(self, lays: MaNode, beyond: Optional[str], framed: Optional[UvPlacement] = None) -> MaNode:
        """The placement of an image that lies as *lays* lays its own, and is shown past its
        edges as *beyond* says (``MaMaterials.BEYOND``): *lays*, where its images are. Maya
        holds both on the placement, so another word is another node; it takes each number it
        lays by from *lays*, whatever sets or moves that, and is read back as it
        (``MaMaterials``). One that is *framed*, as it lies now, takes them as its frame
        (:meth:`_framing`)."""
        if (lays.id, beyond) not in self._edges:
            around = self._edges[lays.id, beyond] = self._utility("place2dTexture")
            if framed is not None:
                self._framing(lays, around, framed)
            else:
                for plug in self.LAID:
                    self.scene.wire(lays, plug, around, plug)
        return self._edges[lays.id, beyond]

    def _framing(self, lays: MaNode, around: MaNode, uv: UvPlacement) -> None:
        """Have the frame of *around* be the one picture *lays* lays its image as, *uv* now
        (``UvPlacement.framed``), whatever sets or moves its numbers: the turn is its own, the
        coverage and the place are worked out by one expression."""
        coverage, _translate, _turn, inside = uv.framed()
        flips = [int(flip) for flip in inside.scale]
        across = not all(math.isclose(size * abs(scale), 1.0, rel_tol=1e-5) for size, scale in zip(coverage, uv.scale))
        a, b = (1, 0) if across else (0, 1)  # the axis of the image along each of the frame's
        turns = flips[0] * flips[1]
        body = (
            "t: float = radians(I[0])\n"
            f"x: float = cos(t) * (I[3] - 0.5) - sin(t) * (I[4] - 0.5) + {0.5 - inside.offset[0]!r}\n"
            f"y: float = sin(t) * (I[3] - 0.5) + cos(t) * (I[4] - 0.5) + {0.5 - inside.offset[1]!r}\n"
            f"w: float = {float(flips[a])!r} / I[{a + 1}]\n"
            f"h: float = {float(flips[b])!r} / I[{b + 1}]\n"
            "O[0] = w\nO[1] = h\n"
            f"O[2] = 0.5 - 0.5 * (cos(t) - {float(turns)!r} * sin(t)) - {float(flips[0])!r} * w * x\n"
            f"O[3] = 0.5 - 0.5 * (cos(t) + {float(turns)!r} * sin(t)) - {float(flips[1])!r} * h * y"
        )
        scene = self.scene
        made = scene.make("expression", f"{around.name}_frame_EXP", None, 'setAttr -k on ".nds"', 'setAttr -s 5 ".in"')
        scene.put(made, "ixp", MaExpression.mel(body, told=scene.number).rstrip("\n"), kind="string")
        self._converted(lays, "rotateUV", math.degrees(1.0), made, "in[0]")
        for k, attr in enumerate(("repeatU", "repeatV", "offsetU", "offsetV"), 1):
            scene.wire(lays, attr, made, f"in[{k}]")
        for k, attr in enumerate(("coverageU", "coverageV", "translateFrameU", "translateFrameV")):
            scene.wire(made, f"out[{k}]", around, attr)
        if turns > 0:
            scene.wire(lays, "rotateUV", around, "rotateFrame")
        else:
            self._converted(lays, "rotateUV", -1.0, around, "rotateFrame")
        if inside != UvPlacement():
            scene.put(around, "repeatUV", *inside.scale, kind="float2")
            scene.put(around, "offset", *inside.offset, kind="float2")

    def _converted(self, source: MaNode, out: str, factor: float, node: MaNode, attr: str) -> None:
        """Wire *source*'s *out*, times *factor*, into *attr* of *node*."""
        between = self.scene.make("unitConversion", "unitConversion1")
        self.scene.put(between, "cf", factor)
        self.scene.wire(source, out, between, "i")
        self.scene.wire(between, "o", node, attr)

    def _numbers_of(self, placed: MaNode, uv: UvPlacement) -> Dict[str, Tuple[float, ...]]:
        """``{attribute: its numbers}`` of *placed*, a ``place2dTexture`` that lays its images as
        *uv* says: by its frame, where that places them (:meth:`_frames`)."""
        if placed.id not in self._framed:
            repeat, offset, rotate = uv.centered()
            return {"repeatUV": repeat, "offset": offset, "rotateUV": (rotate,)}
        coverage, translate, rotate, inside = uv.framed()
        return {"coverage": coverage, "translateFrame": translate, "rotateFrame": (rotate,), "repeatUV": inside.scale, "offset": inside.offset}

    def lay(self, placed: MaNode, uv: UvPlacement) -> None:
        """Have *placed*, a ``place2dTexture``, lay its images as *uv* says."""
        for attr, numbers in self._numbers_of(placed, uv).items():
            self.scene.put(placed, attr, *numbers, **({"kind": "float2"} if len(numbers) > 1 else {}))
        made, inputs = self._swung.get(placed.id, (placed, {}))
        for word, plug in inputs.items():
            self.scene.put(made, plug, float(uv.offset["xy".index(word[-1])]))

    def _swing(self, placed: MaNode, uv: UvPlacement, moved: Set[str]) -> None:
        """Have the offset of *placed* worked out, where the scene moves it (*moved*, the words
        of *uv*) as none of its own numbers does: this app moves an image, then turns it about
        its middle, and *uv* turns it about another point, or moves it once it is turned. The
        turn stays the placement's own number, and each part of the offset that moves is an
        input of the one expression, so each holds its keys or what drives it
        (``MaMaterials`` reads both back)."""
        words = [word for word in ("offset.x", "offset.y") if word in moved]
        turns = "rotation" in moved or bool(words) and uv.about is None and uv.slants
        if not turns or placed.id in self._framed or uv.about == uv.MIDDLE or any(word.startswith("about") for word in moved):
            return
        inputs = {word: f"I[{k}]" for k, word in enumerate(words, 1)}
        offset = [inputs.get(f"offset.{axis}", f"({float(value)!r})") for axis, value in zip("xy", uv.offset)]
        x, y = (f"({at} - {middle!r})" for at, middle in zip([f"({float(v)!r})" for v in uv.about] if uv.about else offset, uv.MIDDLE))
        held = [f"{at} - {by}" for at, by in zip(offset, (x, y))] if uv.about else map(repr, uv.MIDDLE)
        body = "O[0] = {} + cos({t}) * {x} + sin({t}) * {y}\nO[1] = {} + cos({t}) * {y} - sin({t}) * {x}".format(*held, t="radians(I[0])", x=x, y=y)
        scene = self.scene
        made = scene.make("expression", f"{placed.name}_offset_EXP", None, 'setAttr -k on ".nds"', f'setAttr -s {1 + len(words)} ".in"')
        self._swung[placed.id] = made, {word: f"in[{k}]" for k, word in enumerate(words, 1)}
        self.lay(placed, uv)
        scene.put(made, "ixp", MaExpression.mel(body, told=scene.number).rstrip("\n"), kind="string")
        self._converted(placed, "rotateUV", math.degrees(1.0), made, "in[0]")
        for k, attr in enumerate(("offsetU", "offsetV")):
            scene.wire(made, f"out[{k}]", placed, attr)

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

    def _own(self, name: str, node_type: str = "") -> Optional[MaNode]:
        """The node *name* every scene has, of *node_type* (by default the shader made here);
        None where the file has none."""
        node_type = node_type or self.SHADER
        return next((node for node in self.scene.find(name) if node.default and node.type == node_type), None)

    def _utility(self, node_type: str, name: Optional[str] = None) -> MaNode:
        """A utility node of *node_type*, under *name* where a material states one, else
        Maya's own for it (the type and a number)."""
        node = self._name(name, self.scene.make(node_type, MaText.spelled(name) if name else f"{node_type}1"))
        self.scene.wire(node, "msg", self._default("defaultRenderUtilityList1"), "u", "-na")
        return node

    def _kind(self, shader: MaNode) -> _Kind:
        """What *shader* is written as; one this did not make, :attr:`SHADER`."""
        return self._kinds.get(shader.id) or self.kind_of({})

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

        kind = self._kind(shader)
        if kind.type != self.SHADER and "base_color" in props:  # another's color has no weight beside it
            props = {"base_weight": 1.0, **props}
        for attr, number in MaterialWalk.inputs(kind.row, props).items():
            node = shader
            if attr == kind.slots["baseColor"][0]:  # on the multiply, where an occlusion goes over it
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

# !/usr/bin/python
# coding=utf-8
"""The text of a ``.ma``, as nodes: what each ``createNode``, ``setAttr``,
``addAttr`` and ``connectAttr`` of the file says, read and written with no Maya.

The file names an attribute by its short name and leaves out each one at its
default; :class:`MaNodeTypes` holds what Maya declares of every node type, so a plug
is read by one name (:meth:`MaText.canon`) and a default is known.
"""

import codecs
import gzip
import io
import itertools
import json
import math
import os
import re
import shutil
from functools import lru_cache
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Set, Tuple

from pythontk.file_utils.ma_file.ma_edits import MaEdits
from pythontk.file_utils.usd.layers import UsdLayers


class MaNodeTypes:
    """Maya's node types: what each is a kind of, its classification and its
    attributes, from ``node_types.json.gz`` (written in Maya, by its toolkit's ``_node_type_table.py``)."""

    PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "node_types.json.gz")
    _held: Optional["MaNodeTypes"] = None

    def __init__(self, path: Optional[str] = None):
        with gzip.open(path or self.PATH, "rt", encoding="utf-8") as fh:
            self._types: Dict[str, Any] = json.load(fh)
        self._rows: Dict[str, Dict[str, list]] = {}
        self._long: Dict[str, Dict[str, str]] = {}
        self._kids: Dict[str, Dict[str, List[str]]] = {}
        self._kinds: Dict[str, FrozenSet[str]] = {}

    @classmethod
    def get(cls) -> "MaNodeTypes":
        """The one table of this session."""
        if MaNodeTypes._held is None:
            MaNodeTypes._held = cls()
        return MaNodeTypes._held

    def __contains__(self, node_type: str) -> bool:
        return node_type in self._types

    def chain(self, node_type: str) -> List[str]:
        """What *node_type* is, the broadest kind first and itself last."""
        out: List[str] = []
        at: Optional[str] = node_type
        while at and at not in out:
            out.append(at)
            at = (self._types.get(at) or [None])[0]
        return out[::-1]

    def kinds(self, node_type: str) -> FrozenSet[str]:
        """Everything *node_type* is, itself included."""
        kinds = self._kinds.get(node_type)
        if kinds is None:
            kinds = self._kinds[node_type] = frozenset(self.chain(node_type))
        return kinds

    def classification(self, node_type: str) -> str:
        return (self._types.get(node_type) or [None, ""])[1]

    def rows(self, node_type: str) -> Dict[str, list]:
        """``{long name: [short, type, flags, parent, default, enum fields?]}``."""
        rows = self._rows.get(node_type)
        if rows is None:
            rows = {}
            for kind in self.chain(node_type):
                rows.update((self._types.get(kind) or [None, "", {}])[2])
            self._rows[node_type] = rows
        return rows

    def long(self, node_type: str) -> Dict[str, str]:
        """``{short or long name: long name}``."""
        names = self._long.get(node_type)
        if names is None:
            rows = self.rows(node_type)
            names = {row[0]: name for name, row in rows.items()}
            names.update({name: name for name in rows})
            self._long[node_type] = names
        return names

    def children(self, node_type: str) -> Dict[str, List[str]]:
        """``{compound: its children, in order}``."""
        kids = self._kids.get(node_type)
        if kids is None:
            kids = {}
            for name, row in self.rows(node_type).items():
                if row[3]:
                    kids.setdefault(row[3], []).append(name)
            self._kids[node_type] = kids
        return kids


class MaNode:
    """One node of the file."""

    __slots__ = ("id", "name", "type", "uuid", "parents", "children", "added", "values", "bulk", "flags", "sources", "outs", "locked", "default", "shared", "sizes", "text", "units")

    def __init__(self, uid: int, name: str, node_type: str):
        self.id, self.name, self.type = uid, name, node_type
        self.uuid = ""
        self.parents: List[int] = []  # more than one: an instance
        self.children: List[int] = []
        #: What ``addAttr`` added, as :meth:`MaNodeTypes.rows` states an attribute.
        self.added: Dict[str, list] = {}
        #: ``{plug: value}``, plugs as :meth:`MaText.canon` spells them.
        self.values: Dict[str, Any] = {}
        #: ``{plug with its last index off: [(first, last, its words)]}``: long runs, unread
        #: (take a list of the words: :class:`MaWords` splits them each time it is asked).
        self.bulk: Dict[str, List[Tuple[int, int, Sequence[str]]]] = {}
        #: ``{plug: {"lock": bool, "keyable": bool, "channelBox": bool}}`` where stated.
        self.flags: Dict[str, Dict[str, bool]] = {}
        self.sources: Dict[str, Tuple[int, str]] = {}
        self.outs: Dict[str, List[Tuple[int, str]]] = {}
        self.locked = False
        self.default = False  # one every scene has (``time1``)
        self.shared = False  # one the scene may have already (a camera of Maya's own)
        self.sizes: Dict[str, int] = {}
        self.text: List[str] = []  # what is stated of it, as the file has it
        self.units: Dict[str, str] = {}  # what its numbers are in


class MaWords(Sequence[str]):
    """The plain words that end a statement, split each time they are read: the numbers of a
    scene are most of it, and as many strings held would be several times the file."""

    __slots__ = ("statement", "at")

    def __init__(self, statement: str, at: int):
        self.statement, self.at = statement, at

    def _split(self) -> List[str]:
        return self.statement[self.at :].replace(";", " ").split()

    def __iter__(self) -> Iterator[str]:
        return iter(self._split())

    def __len__(self) -> int:
        return len(self._split())

    def __getitem__(self, at: Any) -> Any:
        return self._split()[at]


class MaWire(NamedTuple):
    """One ``connectAttr``. An end is the way down to its node (an instance's shape has
    several), each step by its id, and the plug as the file names it."""

    source: Tuple[int, ...]
    out: str
    target: Tuple[int, ...]
    into: str
    words: str = ""  # its flags


class MaText:
    """The nodes a ``.ma`` holds, and how they are wired and hung."""

    TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([^\s;]+)')
    ESCAPED = re.compile(r"\\.")
    STEP = re.compile(r"([A-Za-z_]\w*)(?:\[(-?\d+)(?::(\d+))?\])?")
    ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}
    TRUE, FALSE = frozenset({"yes", "on", "true"}), frozenset({"no", "off", "false"})
    LONG = 200  # letters of numbers at a ``setAttr``'s end that are left as they are
    #: How many numbers one element of a run takes, by attribute type.
    WIDTH = {"3Double": 3, "3Float": 3, "3Short": 3, "3Int": 3, "2Double": 2, "2Float": 2, "2Short": 2, "2Int": 2, "4Double": 4, "matrix": 16}
    #: What the nodes of every scene are, where the file only selects them.
    DEFAULTS = {
        "time1": "time", "hardwareRenderingGlobals": "hardwareRenderingGlobals", "renderPartition": "partition",
        "renderGlobalsList1": "renderGlobalsList", "defaultShaderList1": "defaultShaderList",
        "postProcessList1": "postProcessList", "defaultRenderUtilityList1": "defaultRenderUtilityList",
        "defaultRenderingList1": "defaultRenderingList", "defaultTextureList1": "defaultTextureList",
        "lambert1": "lambert", "standardSurface1": "standardSurface", "particleCloud1": "particleCloud",
        "initialShadingGroup": "shadingEngine", "initialParticleSE": "shadingEngine",
        "initialMaterialInfo": "materialInfo", "defaultRenderGlobals": "renderGlobals",
        "defaultResolution": "resolution", "defaultLightSet": "objectSet", "defaultObjectSet": "objectSet",
        "defaultColorMgtGlobals": "colorManagementGlobals", "defaultRenderQuality": "renderQuality",
        "ikSystem": "ikSystem", "hikSolver1": "hikSolver", "sequenceManager1": "sequenceManager",
        "characterPartition": "partition", "defaultHardwareRenderGlobals": "hwRenderGlobals",
        "defaultViewColorManager": "viewColorManager", "dof1": "dof", "hyperGraphInfo": "hyperGraphInfo",
        "hyperGraphLayout": "hyperLayout", "globalCacheControl": "globalCacheControl", "strokeGlobals": "strokeGlobals",
        "dynController1": "dynController", "lightList1": "lightList", "openPBRSurface1": "openPBRSurface",
    }  # fmt: skip
    #: What a new scene's file says it was made by: without it Maya reads an old one's, its colors too.
    MADE_BY = {"application": "maya", "product": "Maya 2025", "version": "2025"}
    #: The color management of a new scene, as Maya sets it.
    COLORS = {
        "cfp": "<MAYA_RESOURCES>/OCIO-configs/Maya2022-default/config.ocio", "vtn": "ACES 1.0 SDR-video (sRGB)",
        "vn": "ACES 1.0 SDR-video", "dn": "sRGB", "wsn": "ACEScg", "otn": "ACES 1.0 SDR-video (sRGB)",
        "potn": "ACES 1.0 SDR-video (sRGB)",
    }  # fmt: skip

    def __init__(self, types: Optional[MaNodeTypes] = None):
        self.types = types or MaNodeTypes.get()
        self.nodes: Dict[int, MaNode] = {}
        self._last = 0  # the id last given
        self._ways: Dict[int, List[List[int]]] = {}  # what `chains` worked out
        self._whole: Dict[int, Tuple[List[List[int]], Set[Tuple[int, ...]]]] = {}  # the same, to ask for one (`path_to`)
        self._numbered: Dict[Tuple[str, bool, Optional[int]], int] = {}  # the last number `free_name` gave
        self.roots: List[int] = []
        self._named: Dict[str, List[int]] = {}
        self.units = {"linear": "cm", "angle": "deg", "time": "film"}
        self.file_info: Dict[str, str] = {}
        self.unread: Dict[str, int] = {}  # statements this reader has no use for
        self.missing: List[str] = []  # files named and not there, not a ``.ma``, or being read
        #: ``{a reference's node: whether it is unloaded}``, as the first file to name it says.
        self.unloaded: Dict[str, bool] = {}
        self._reading: List[str] = []  # each file being read, and the one it is read for
        self.path = ""
        self.head: List[str] = []  # each ``requires``
        #: Each ``connectAttr`` by its place in the file, and the places of those each node is on the way of.
        self._wires: Dict[int, MaWire] = {}
        self._ends: Dict[int, Tuple[Tuple[int, str], Tuple[int, str]]] = {}  # the plugs it joined
        self._met: Dict[int, Set[int]] = {}
        self._wired = 0  # the place last given
        self._free: Dict[Tuple[int, str], int] = {}  # each array's next place, above all it was given

    # ---------------------------------------------------------------- the text
    @classmethod
    def statements(cls, lines: Iterable[str]) -> Iterator[str]:
        """Each statement whole: one ends at a ``;`` that ends a line and stands in
        no string."""
        held: List[str] = []
        quotes = 0
        for line in lines:
            if not held and (line.startswith("//") or not line.strip()):
                continue
            held.append(line)
            quotes += line.count('"') - (cls.ESCAPED.findall(line).count('\\"') if "\\" in line else 0)
            if quotes % 2 == 0 and line.rstrip().endswith(";"):
                yield "".join(held)
                held, quotes = [], 0
        if held:
            yield "".join(held)

    @classmethod
    def tokens(cls, statement: str) -> List[Tuple[str, bool]]:
        """``[(text, whether it was quoted)]``."""
        out = []
        for match in cls.TOKEN.finditer(statement):
            if match.group(2) is None:
                out.append((cls.unquoted(match.group(1)), True))
            else:
                out.append((match.group(2), False))
        return out

    @classmethod
    def load(cls, path: str) -> "MaText":
        """The file at *path* and every file it references."""
        scene = cls()
        scene._add_defaults()
        scene.path = os.path.abspath(path)
        scene.read(scene.path)
        scene._wire_defaults()
        return scene

    @classmethod
    def new(cls, **units: str) -> "MaText":
        """A scene with nothing in it but the nodes every one has.

        Parameters:
            units: What its numbers are in: ``linear``, ``angle`` and ``time``, as
                ``currentUnit`` names them.
        """
        scene = cls()
        scene.units.update(units)
        scene.file_info.update(cls.MADE_BY)
        scene._add_defaults()
        managed = scene.find("defaultColorMgtGlobals")[0]
        scene.put(managed, "cfe", True)
        for plug, value in cls.COLORS.items():
            scene.put(managed, plug, value, kind="string")
        return scene

    def view(self) -> MaNode:
        """Maya's own perspective camera, which every scene opens with and no file added to
        one brings."""
        found = self.find("perspShape")
        if not found:
            found = [self._add("perspShape", "camera", None)]
            found[0].default = True
        return found[0]

    def _add_defaults(self) -> None:
        for name, node_type in self.DEFAULTS.items():
            if node_type in self.types:
                self._add(name, node_type, None).default = True

    def _wire_defaults(self) -> None:
        """What every scene wires and no file says: the first shading group's shader."""
        group = next((n for n in self.nodes.values() if n.default and n.name == "initialShadingGroup"), None)
        if group is None or "surfaceShader" in group.sources:
            return
        named = next((n.values["defaultSurfaceShader"] for n in self.nodes.values() if "defaultSurfaceShader" in n.values), "lambert1")
        shader = next(iter(self.find(str(named)) or self.find("lambert1")), None)
        if shader is not None:
            self.connect((shader.id, "outColor"), (group.id, "surfaceShader"))

    @classmethod
    def parse(cls, data: bytes) -> "MaText":
        """The file whose bytes are *data*."""
        scene = cls()
        scene._add_defaults()
        scene._read(io.TextIOWrapper(io.BytesIO(data), encoding=cls._codec(data[:2048]), errors="surrogateescape"), "", "")
        scene._wire_defaults()
        return scene

    def read(self, path: str, prefix: str = "") -> None:
        """Add what the file at *path* holds, *prefix* before each of its names; a file that
        names itself, or one it is read for, is :attr:`missing` there."""
        key = os.path.normcase(os.path.abspath(path))
        if key in self._reading:
            self.missing.append(path)
            return
        self._reading.append(key)
        try:
            with open(path, encoding=self.codec(path), errors="surrogateescape") as fh:
                self._read(fh, prefix, path)
        finally:
            self._reading.pop()

    def _read(self, lines: Iterable[str], prefix: str, path: str) -> None:
        reader = _Reader(self, prefix, path)
        for statement in self.statements(lines):
            verb = statement.split(None, 1)[0]
            act = getattr(reader, f"do_{verb}", None)
            if act is None:
                self.unread[verb] = self.unread.get(verb, 0) + 1
            else:
                cut = statement.rfind('"') + 1 if verb == "setAttr" and len(statement) > 2 * self.LONG else 0
                if len(statement) - cut > self.LONG and cut:
                    reader.do_setAttr(self.tokens(statement[:cut])[1:], MaWords(statement, cut))
                else:
                    act(self.tokens(statement)[1:])
                reader.keep(verb, statement)
        reader.edits.make()

    @classmethod
    def codec(cls, path: str) -> str:
        """The codec the ``.ma`` at *path* is written in (its ``//Codeset:`` line)."""
        with open(path, "rb") as fh:
            return cls._codec(fh.read(2048))

    @staticmethod
    def _codec(head: bytes) -> str:
        found = re.search(rb"^//Codeset:\s*(\S+)", head, re.M)
        name = found.group(1).decode("ascii", "replace") if found else "utf-8"
        try:
            return codecs.lookup(f"cp{name}" if name.isdigit() else name).name
        except LookupError:
            return "utf-8"

    @staticmethod
    def codeset() -> str:
        """What this computer's Maya reads every ``.ma`` in, whatever the file says: the
        system's own code page on Windows (the process that asks may have another)."""
        if os.name != "nt":
            return "UTF-8"
        from pythontk.core_utils.app_launcher._app_launcher import AppLauncher

        codec = AppLauncher.ansi_codec()
        return codec[2:] if codec.startswith("cp") else "65001"

    # --------------------------------------------------------------- the nodes
    def _add(self, name: str, node_type: str, parent: Optional[int]) -> MaNode:
        self._last += 1
        node = MaNode(self._last, name, node_type)
        node.units = self.units
        self.nodes[node.id] = node
        self._named.setdefault(name, []).append(node.id)
        if parent is not None:
            node.parents.append(parent)
            self.nodes[parent].children.append(node.id)
        elif self.is_a(node, "dagNode"):
            self.roots.append(node.id)
        return node

    def is_a(self, node: MaNode, kind: str) -> bool:
        return kind in self.types.kinds(node.type)

    def rename(self, node: MaNode, name: str) -> None:
        """Give *node* another *name*."""
        self._named[node.name].remove(node.id)
        self._numbered.clear()
        node.name = name
        self._named.setdefault(name, []).append(node.id)

    def find(self, path: str) -> List[MaNode]:
        """Every node *path* names: a name, or the end of a path (``a|b``; one that
        starts with ``|`` is the whole of it)."""
        return [self.nodes[uid] for uid in dict.fromkeys(way[-1] for way in self.ways(path))]

    def ways(self, path: str) -> List[List[int]]:
        """Each way down to a node that *path* names (:meth:`find`)."""
        whole = path.startswith("|")
        parts = [p.lstrip(":") for p in path.split("|") if p]
        if not parts:
            return []
        return self._ways_to(parts, whole)

    def _ways_to(self, parts: List[str], whole: bool) -> List[List[int]]:
        named = self._named.get(parts[-1], ())
        many = len(named) > 16 or any(len(self.nodes[uid].parents) > 16 for uid in named)
        if len(parts) > 1 and many:  # a name many have, or one with many instances: from above there are fewer to ask
            above = self._ways_to(parts[:-1], whole)
            return [[*way, kid] for way in above for kid in self.nodes[way[-1]].children if self.nodes[kid].name == parts[-1]]
        out = []
        for uid in named:
            for way in self.chains(uid):
                names = [self.nodes[i].name for i in way]
                if names[-len(parts) :] == parts and (not whole or len(names) == len(parts)):
                    out.append(way)
        return out

    def chains(self, uid: int) -> List[List[int]]:
        """Each way down to the node *uid*: one per instance."""
        ways = self._ways.get(uid)
        if ways is None:
            node = self.nodes[uid]
            ways = [up + [uid] for parent in node.parents for up in self.chains(parent)] if node.parents else [[uid]]
            self._ways[uid] = ways
        return ways

    # --------------------------------------------------------------- the plugs
    def row(self, node: MaNode, attr: str) -> Optional[list]:
        """What is declared of *node*'s *attr* (its long name)."""
        return node.added.get(attr) or self.types.rows(node.type).get(attr)

    def long(self, node: MaNode, name: str) -> Optional[str]:
        """The long name of *node*'s attribute *name* (either name), or ``None``."""
        if name in node.added:
            return name
        for attr, row in node.added.items():
            if row[0] == name:
                return attr
        return self.types.long(node.type).get(name)

    def children_of(self, node: MaNode, attr: str) -> List[str]:
        kids = [a for a, row in node.added.items() if row[3] == attr] if node.added else None
        return kids or self.types.children(node.type).get(attr, [])

    def canon(self, node: MaNode, plug: str) -> Optional[str]:
        """*plug* (no node) in this reader's one spelling: long names, a compound
        named only where it is an element of an array (``translateX``,
        ``target[0].targetOffsetTranslate``); ``None`` where *node* has none such. An
        array named with no index on the way to a child means its first element."""
        steps = self.STEP.findall(plug)
        out = []
        for at, (name, index, _last) in enumerate(steps):
            attr = self.long(node, name)
            if attr is None:
                return None
            last = at == len(steps) - 1
            if not index and not last and "a" in (self.row(node, attr) or ("", "", ""))[2]:
                index = "0"
            if index or last:
                out.append(f"{attr}[{index}]" if index else attr)
        return ".".join(out)

    @staticmethod
    @lru_cache(maxsize=None)
    def leaf(plug: str) -> str:
        """The attribute a canonical *plug* ends in, its index off."""
        return plug.rsplit(".", 1)[-1].split("[", 1)[0]

    @staticmethod
    def stem(plug: str) -> str:
        """What stands before a canonical *plug*'s last attribute, with its dot."""
        head, dot, _tail = plug.rpartition(".")
        return head + dot

    def connect(self, source: Tuple[int, str], target: Tuple[int, str]) -> None:
        self.disconnect(target)
        self.nodes[target[0]].sources[target[1]] = source
        self.nodes[source[0]].outs.setdefault(source[1], []).append(target)

    def held(self, uids: Iterable[int]) -> Set[int]:
        """The nodes *uids*, what they hang under and hold, and what feeds them."""
        held, going = set(), list(uids)
        while going:
            node = self.nodes[going.pop()]
            if node.id in held:
                continue
            held.add(node.id)
            going += node.parents + node.children + [uid for uid, _plug in node.sources.values()]
            if self.is_a(node, "shape"):
                going += self._read_by(node, "shadingEngine")
            elif node.type == "shadingEngine":
                going += self._read_by(node, "materialInfo")
        return held

    def _read_by(self, node: MaNode, node_type: str) -> List[int]:
        """The nodes of *node_type* that *node* feeds."""
        return [uid for ends in node.outs.values() for uid, _plug in ends if self.nodes[uid].type == node_type]

    def disconnect(self, target: Tuple[int, str]) -> None:
        was = self.nodes[target[0]].sources.pop(target[1], None)
        if was is not None:
            self.nodes[was[0]].outs[was[1]].remove(target)

    def unwire(self, ends: Iterable[Tuple[MaNode, str]]) -> List[MaWire]:
        """Take out the wires into *ends*, each a node and its plug (canonical), and return
        them: :meth:`join` makes one again."""
        ends = {(node.id, plug) for node, plug in ends if plug in node.sources}
        held = [place for place in self._meeting({uid for uid, _plug in ends}) if self._ends[place][1] in ends]
        for end in ends:
            self.disconnect(end)
        return [self._cut(place) for place in held]

    def part(self, source: Tuple[MaNode, str], target: Tuple[MaNode, str]) -> bool:
        """Take out the wire from one plug to another, each named as a file names it; one into
        an array's next free place is found whatever place it got. Whether there was one."""
        start, into = (source[0].id, self.canon(*source)), self.canon(*target)
        for place in self._meeting((target[0].id,)):
            was, end = self._ends[place]
            if was == start and end[0] == target[0].id and into in (end[1], end[1].rpartition("[")[0]):
                self._sever(place)
                return True
        return False

    def rewire(self, at: Tuple[Sequence[int], str], end: Tuple[Sequence[int], str]) -> None:
        """Have each wire that starts, or ends, at the plug *at* do so at *end* instead, both
        the way down to a node and the plug as a file names it."""
        node, plug = self.nodes[at[0][-1]], self.nodes[end[0][-1]]
        held, attr = (node.id, self.canon(node, at[1])), self.canon(plug, end[1]) or ""
        for place in self._meeting((node.id,)):
            source, target = self._ends[place]
            if held == source:
                self.join(self._sever(place)._replace(source=tuple(end[0]), out=end[1]))
            elif held == target:
                wire = self._sever(place)
                into_next = not attr.endswith("]") and "a" in (self.row(plug, self.leaf(attr)) or ("", "", ""))[2]
                words = f"{wire.words} -na" if into_next and " -na" not in wire.words else wire.words
                self.join(wire._replace(target=tuple(end[0]), into=end[1], words=words))

    def _sever(self, place: int) -> MaWire:
        """Take a wire out, and what it joined apart."""
        source, target = self._ends[place]
        if self.nodes[target[0]].sources.get(target[1]) == source:
            self.disconnect(target)
        return self._cut(place)

    @property
    def wires(self) -> List[MaWire]:
        """Every wire, in the file's order."""
        return list(self._wires.values())

    def wires_of(self, node: MaNode) -> List[MaWire]:
        """The wires that start at *node*, end at it or pass by it, in the file's order."""
        return [self._wires[place] for place in self._meeting((node.id,))]

    def _meeting(self, uids: Iterable[int]) -> List[int]:
        """The places of the wires that start, end or pass at one of *uids*."""
        return sorted(set().union(*(self._met.get(uid, ()) for uid in uids)))

    def _cut(self, place: int) -> MaWire:
        wire = self._wires.pop(place)
        del self._ends[place]
        for uid in {*wire.source, *wire.target}:
            self._met[uid].discard(place)
        return wire

    def drop(self, *uids: int) -> None:
        """Take nodes, and what hangs under them alone, out of the scene; of what hangs under
        another too, the sets this instance of it was in."""
        gone: List[int] = []
        for uid in uids:
            self._drop(uid, gone)
        for place in self._meeting(gone):
            source, target = self._ends[place]
            if source[0] not in self.nodes or target[0] not in self.nodes:
                self._cut(place)
            elif source[1].startswith("instObjGroups") and not all(uid in self.nodes for uid in self._wires[place].source):
                self._sever(place)  # it passed by one that went

    def _drop(self, uid: int, gone: List[int]) -> None:
        node = self.nodes.get(uid)
        if node is None:
            return
        gone.append(uid)
        for kid in list(node.children):
            if self.nodes[kid].parents == [uid]:
                self._drop(kid, gone)
            else:
                self.nodes[kid].parents.remove(uid)
                self._ways.clear()
        for plug in list(node.sources):
            self.disconnect((uid, plug))
        for target in [t for ends in node.outs.values() for t in ends]:
            self.disconnect(target)
        for above in node.parents:
            self.nodes[above].children.remove(uid)
        if uid in self.roots:
            self.roots.remove(uid)
        self._named[node.name].remove(uid)
        self._numbered.clear()
        del self.nodes[uid]

    # ------------------------------------------------------------- the writing
    def stated(self) -> Iterator[str]:
        """The text of the nodes and of the wires between them, a statement at a time:
        each node after what it hangs under."""
        yield from self.head or ['requires maya "2025";\n']
        spoken = None
        done: Set[int] = set()

        def down(node: MaNode) -> Iterator[MaNode]:
            if node.id in done:
                return
            done.add(node.id)
            for above in node.parents:
                yield from down(self.nodes[above])
            yield node

        own = [node for start in self.nodes.values() if not start.default for node in down(start)]
        for node in own + [node for node in self.nodes.values() if node.default and node.text]:
            if node.units != spoken:
                spoken = node.units
                yield self._unit_line(spoken)
            if node.default:
                yield f"select -ne :{node.name};\n"
            else:
                under = f' -p "{self.path_to(self.chains(node.parents[0])[0])}"' if node.parents else ""
                yield f'createNode {node.type}{" -s" * node.shared} -n "{node.name}"{under};\n'
                if node.uuid:
                    yield f'\trename -uid "{node.uuid}";\n'
            yield from node.text
        if spoken != self.units:
            yield self._unit_line(self.units)
        for node in own:
            for above in node.parents[1:]:
                yield f'parent -s -nc -r -add "{self.path_to(self.chains(node.id)[0])}" "{self.path_to(self.chains(above)[0])}" ;\n'
        for wire in self._wires.values():
            source, target = self.path_to(wire.source), self.path_to(wire.target)
            yield f'connectAttr "{source}.{wire.out}" "{target}.{wire.into}"{wire.words};\n'
        yield "// End\n"

    @staticmethod
    def _unit_line(units: Dict[str, str]) -> str:
        return f"currentUnit -l {units['linear']} -a {units['angle']} -t {units['time']};\n"

    def path_to(self, way: Sequence[int]) -> str:
        """The shortest of a node's name and its whole path that names it alone, down
        *way* where it has several."""
        node = self.nodes[way[-1]]
        if node.default:
            return f":{node.name}"
        ways = self.chains(node.id)
        if len(ways) == 1 and len(self._named[node.name]) == 1:
            return node.name
        if self._whole.get(node.id, (None,))[0] is not ways:
            self._whole[node.id] = ways, {tuple(held) for held in ways}
        if tuple(way) not in self._whole[node.id][1]:  # not the whole of one: the nearest
            way = max(ways, key=lambda held: len(set(held) & set(way)))
        if len(way) == 1 and not self.is_a(node, "dagNode"):
            return node.name
        return "".join(f"|{self.nodes[uid].name}" for uid in way)

    def write(self, path: str) -> str:
        """Write the whole scene to *path*, and return it. A character Maya's
        :meth:`codeset` has no place for is written ``?``, as Maya writes it."""
        with open(path, "wb") as fh:
            fh.write(f"//Maya ASCII 2025 scene\n//Codeset: {self.codeset()}\n".encode("ascii"))
        codec = self.codec(path)
        made_by = (f"fileInfo {self.quoted(key)} {self.quoted(value)};\n" for key, value in self.file_info.items())
        with open(path, "ab") as fh:
            for text in itertools.chain(made_by, self.stated()):
                try:
                    fh.write(text.encode(codec, "surrogateescape"))
                except UnicodeEncodeError:
                    fh.write(text.encode(codec, "replace"))
        return path

    # ------------------------------------------------------------ a tool's own data
    #: A line of a tool's document: a comment, which Maya reads past and never saves.
    NOTE = "//@{} "

    @classmethod
    def document(cls, path: str, key: str) -> Optional[Any]:
        """The JSON document the ``.ma`` at *path* carries under *key*
        (:meth:`set_document`), parsed; ``None`` where it carries none."""
        mark, held = cls.NOTE.format(key).encode("ascii"), []
        with open(path, "rb") as fh:
            for line in cls._head(fh, path):
                if line.startswith(mark):
                    held.append(line[len(mark) :].rstrip(b"\r\n"))
        try:
            return json.loads(b"".join(held)) if held else None
        except ValueError:
            return None

    @staticmethod
    def _unescaped_lines(text: str, width: int = 4000) -> List[str]:
        """*text* in lines of about *width*, whole, none ending in a backslash: Maya
        reads a line that does as going on into the next. A run of backslashes
        longer than a line ends the line past it."""
        lines, start = [], 0
        while start < len(text):
            cut = min(start + width, len(text))
            back = cut
            while start < back < len(text) and text[back - 1] == "\\":
                back -= 1
            if back > start:
                cut = back
            else:
                while cut < len(text) and text[cut - 1] == "\\":
                    cut += 1
            lines.append(text[start:cut])
            start = cut
        return lines

    @classmethod
    def set_document(cls, path: str, key: str, data: Any) -> None:
        """Put *data* as JSON text under *key* at the head of the ``.ma`` at *path*, in
        place of what it carried there. It lasts until Maya saves the file again.

        Raises:
            TypeError: *data* is no JSON value; nothing was written.
            ValueError: *path* is no ``.ma``.
        """
        mark = cls.NOTE.format(key).encode("ascii")
        lines = [mark + part.encode("ascii") + b"\n" for part in cls._unescaped_lines(json.dumps(data))]
        part = f"{path}.part"
        try:
            with open(path, "rb") as old, open(part, "wb") as new:
                head = cls._head(old, path)
                new.writelines([line for line in head if not line.startswith(mark)] + lines)
                old.seek(sum(map(len, head)))
                shutil.copyfileobj(old, new, 1 << 20)
            os.replace(part, path)
        finally:
            if os.path.exists(part):
                os.remove(part)

    @staticmethod
    def _head(fh: Any, path: str) -> List[bytes]:
        """The comment lines *fh* starts with."""
        lines = list(itertools.takewhile(lambda line: line.startswith(b"//"), iter(fh.readline, b"")))
        if not lines or not lines[0].startswith(b"//Maya ASCII"):
            raise ValueError(f"{path} is no Maya ASCII file.")
        return lines

    # ----------------------------------------------------------- the authoring
    @staticmethod
    def spelled(name: str) -> str:
        """*name* as Maya can hold it: each part a ``:`` sets apart (its namespaces, which
        stay) of ASCII letters, digits and ``_``, no digit first, as a rig's id spells that
        step (``UsdLayers.spelled``)."""
        return ":".join(UsdLayers.spelled(part) for part in name.split(":") if part) or "_"

    def free_name(self, name: str, node_type: str, parent: Optional[MaNode] = None) -> str:
        """*name*, numbered where a node of *node_type* under *parent* cannot have it:
        Maya keeps one name for two objects only under two parents."""
        placed = "dagNode" in self.types.kinds(node_type)
        above = [parent.id] if parent else []

        def taken(name: str) -> bool:
            others = (self.nodes[uid] for uid in self._named.get(name, ()))
            return any(not placed or not self.is_a(other, "dagNode") or other.parents == above for other in others)

        if not taken(name):
            return name
        stem = name.rstrip("0123456789")
        asked = name, placed, parent.id if parent and placed else None
        count = self._numbered.get(asked, int(name[len(stem) :] or 0))  # each number before it is taken still
        while taken(name):
            count += 1
            name = f"{stem}{count}"
        self._numbered[asked] = count
        return name

    def make(self, node_type: str, name: str, parent: Optional[MaNode] = None, *said: str) -> MaNode:
        """A new node, under *parent* or at the root, and what is *said* of it
        (:meth:`say`). A taken name is numbered, as Maya does."""
        node = self._add(self.free_name(name, node_type, parent), node_type, parent.id if parent else None)
        self.say(node, *said)
        return node

    def say(self, node: MaNode, *statements: str) -> None:
        """State *node* further, each statement as a file does (``setAttr ".tx" 5``).

        Raises:
            ValueError: It names an attribute the node has not.
        """
        reader = _Reader(self, "", self.path)
        reader.at = node
        for statement in statements:
            verb, _space, rest = statement.partition(" ")
            tokens = self.tokens(rest)
            if verb == "setAttr":
                plug = next(text for text, quoted in tokens if quoted and text.startswith("."))
                if self.canon(node, plug[1:]) is None:
                    raise ValueError(f"a {node.type} has no {plug[1:]}")
            getattr(reader, f"do_{verb}")(tokens)
            node.text.append(f"\t{statement};\n")

    def put(self, node: MaNode, plug: str, *numbers: Any, kind: str = "", flags: str = "") -> None:
        """Set *node*'s *plug*, named as a file names it, to *numbers*, or to a string."""
        if kind == "string":
            said = self.quoted(numbers[0])
        else:
            said = " ".join(map(self.word, numbers))
        self.say(node, f'setAttr{flags and f" {flags}"} ".{plug}"{kind and f" -type {self.quoted(kind)}"} {said}')

    def give(self, node: MaNode, name: str, value: Any) -> None:
        """Set the attribute *name* a person, or a tool, gave *node* to a number, a string or
        three numbers; one it has not is added.

        Raises:
            ValueError: It has one, of another kind, or a number is none a file can state.
        """
        text, three = isinstance(value, str), isinstance(value, (list, tuple))
        if not text and not all(map(math.isfinite, value if three else (value,))):
            raise ValueError(f"{value} is no number a file can state")
        row, flags = self.row(node, name), ""
        if row is None:
            said, flags = f'addAttr -ci true -k true -sn "{name}" -ln "{name}"', "-k on"
            if text:
                self.say(node, f'{said} -dt "string"')
            elif three:
                self.say(node, f'{said} -at "double3" -nc 3')
                self.say(node, *(f'addAttr -ci true -k true -sn "{name}{x}" -ln "{name}{x}" -at "double" -p "{name}"' for x in "XYZ"))
            else:
                kind = "bool" if isinstance(value, bool) else "double" if isinstance(value, float) else "long"
                self.say(node, f'{said} -at "{kind}"')
        elif text != (row[1] == "t:String") or three != (len(self.children_of(node, name)) == 3):
            raise ValueError(f"it is a {str(row[1]).split(':')[-1]} here")
        if text:
            self.put(node, name, value, kind="string", flags=flags)
        elif three:
            self.put(node, name, *map(float, value), kind="double3", flags=flags)
        else:
            self.put(node, name, value if isinstance(value, float) else int(value), flags=flags)

    @staticmethod
    def word(value: Any) -> str:
        """*value* as a file writes it."""
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return "yes" if value else "no"
        return repr(int(value)) if abs(value) < 1e15 and value == int(value) else repr(float(value))

    @classmethod
    def unquoted(cls, body: str) -> str:
        """What a string of the file spells, from what stands between its quotes."""
        return re.sub(r"\\(.)", lambda m: cls.ESCAPES.get(m.group(1), m.group(1)), body, flags=re.S) if "\\" in body else body

    @staticmethod
    def quoted(text: str) -> str:
        """*text* as a string of the file."""
        for plain, written in (("\\", "\\\\"), ('"', '\\"'), ("\n", "\\n"), ("\t", "\\t"), ("\r", "\\r")):
            text = text.replace(plain, written)
        return f'"{text}"'

    #: How many numbers of a long run one statement, and one line of it, holds.
    RUN, LINE = 4096, 32

    def run(self, node: MaNode, plug: str, words: Sequence[str], width: int = 1, kind: str = "", sized: bool = True) -> None:
        """State a whole array of *node*: *words* are its elements in order, *width* each.
        *plug* names it as a file does, with ``[]`` where the elements go (``vt[]``,
        ``wl[].w``). Nothing of it is read back but as a run (:attr:`MaNode.bulk`)."""
        head, _bracket, tail = plug.partition("[]")
        count, step = len(words) // width, max(self.RUN // width, 1)
        name = self.canon(node, f"{head}[0]{tail}")
        if name is None:
            raise ValueError(f"a {node.type} has no {plug}")
        held = node.bulk.setdefault("[*]".join(name.rsplit("[0]", 1)), [])
        for first in range(0, count, step):
            last = min(first + step, count) - 1
            part = words[first * width : (last + 1) * width]
            held.append((first, last, part))
            where = f"[{first}:{last}]" if last > first else f"[{first}]"
            size = f" -s {count}" if sized and not first else ""
            node.text.append(f'\tsetAttr{size} ".{head}{where}{tail}"{kind and f" -type {self.quoted(kind)}"}')
            node.text += ["\n\t\t" + " ".join(part[i : i + self.LINE]) for i in range(0, len(part), self.LINE)]
            node.text.append(";\n")

    def wire(self, source: MaNode, out: str, target: MaNode, into: str, words: str = "", way: Sequence[int] = (), to: Sequence[int] = ()) -> None:
        """Connect two plugs, each named as a file names it.

        Parameters:
            words: The flags of the ``connectAttr`` (``-na``: the array's next free place).
            way: The way down to *source*, which of its instances it is.
            to: The way down to *target*.

        Raises:
            ValueError: A node has no such plug.
        """
        wire = MaWire(tuple(way) or (source.id,), out, tuple(to) or (target.id,), into, f" {words}" if words else "")
        if not self.join(wire):
            raise ValueError(f"{source.type}.{out} to {target.type}.{into}: no such plug")

    def join(self, wire: MaWire) -> bool:
        """Make *wire*; whether both its ends are there."""
        ends = []
        for way, attr in ((wire.source, wire.out), (wire.target, wire.into)):
            node = self.nodes[way[-1]]
            plug = self.canon(node, attr)
            if plug is None and node.type not in self.types:
                plug = attr  # a plug-in's node this table has not: wired under the name the file gives
            if not plug:
                return False
            ends.append((node.id, plug))
        source, target = ends
        if wire.words and re.search(r"-(na|nextAvailable)\b", wire.words):
            target = (target[0], f"{target[1]}[{self._free.get(target, 0)}]")
        array, _bracket, index = target[1].rstrip("]").rpartition("[")
        if array and index.isdigit():
            self._free[target[0], array] = max(self._free.get((target[0], array), 0), int(index) + 1)
        self.connect(source, target)
        self._wired += 1
        self._wires[self._wired], self._ends[self._wired] = wire, (source, target)
        for uid in {*wire.source, *wire.target}:
            self._met.setdefault(uid, set()).add(self._wired)
        return True

    def hang(self, node: MaNode, above: Optional[MaNode], way: Optional[Sequence[int]] = None) -> None:
        """Hang *node* under *above* (``None``: at the root) too, an instance; given the *way*
        down to it, in place of where that has it. It stays as it is stated."""
        if way is not None:
            if len(way) > 1:
                node.parents.remove(way[-2])
                self.nodes[way[-2]].children.remove(node.id)
            else:
                self.roots.remove(node.id)
        if above is not None:
            node.parents.append(above.id)
            above.children.append(node.id)
        else:
            self.roots.append(node.id)
        known = self._ways.get(node.id)
        self._moved(node.id)
        if known is not None and way is None and above is not None:  # one more way down than it had
            self._ways[node.id] = known + [up + [node.id] for up in self.chains(above.id)]

    def _moved(self, uid: int) -> None:
        """Forget the ways down to the node *uid* and to what hangs under it."""
        under = [uid]
        while under:
            uid = under.pop()
            self._ways.pop(uid, None)
            under += self.nodes[uid].children

    def forget(self, node: MaNode, name: str) -> None:
        """Take the attribute *name* something gave *node* off it."""
        attr = self.long(node, name)
        if attr not in node.added:
            return
        short = node.added[attr][0]

        def of(plug: str) -> bool:
            return plug.split(".", 1)[0].split("[", 1)[0] == attr

        for place in self._meeting((node.id,)):
            if any(uid == node.id and of(plug) for uid, plug in self._ends[place]):
                self._sever(place)
        for held in (node.values, node.flags, node.sizes, node.bulk):
            for plug in [plug for plug in held if of(plug)]:
                del held[plug]
        del node.added[attr]
        says = re.compile(rf'-ln "{attr}"|"\.({attr}|{re.escape(short)})["\[.]')
        node.text = [statement for statement in node.text if not says.search(statement)]


class _Reader:
    """One file's statements, put into a :class:`MaText`."""

    #: The flags of each statement that take a value, and how many.
    SET = {"-type": 1, "-typ": 1, "-l": 1, "-lock": 1, "-k": 1, "-keyable": 1, "-cb": 1, "-channelBox": 1, "-s": 1, "-size": 1, "-ca": 1, "-caching": 1, "-ch": 1, "-capacityHint": 1}
    ADD = {
        "-ci": 1, "-cachedInternally": 1, "-sn": 1, "-shortName": 1, "-ln": 1, "-longName": 1, "-at": 1, "-attributeType": 1,
        "-dt": 1, "-dataType": 1, "-dv": 1, "-defaultValue": 1, "-min": 1, "-minValue": 1, "-max": 1, "-maxValue": 1,
        "-smn": 1, "-softMinValue": 1, "-smx": 1, "-softMaxValue": 1, "-en": 1, "-enumName": 1, "-p": 1, "-parent": 1,
        "-nc": 1, "-numberOfChildren": 1, "-k": 1, "-keyable": 1, "-h": 1, "-hidden": 1, "-dcb": 1, "-r": 1, "-readable": 1,
        "-w": 1, "-writable": 1, "-s": 1, "-storable": 1, "-im": 1, "-indexMatters": 1, "-nn": 1, "-niceName": 1, "-ct": 1, "-category": 1, "-bt": 1,
        "-dcn": 1, "-pxy": 1, "-proxy": 1,
    }  # fmt: skip
    KIND = {
        "double": "Double", "float": "Float", "long": "Int", "short": "Short", "byte": "Byte", "bool": "Boolean", "char": "Char",
        "doubleAngle": "angle", "doubleLinear": "distance", "double3": "3Double", "float3": "3Float", "long3": "3Int", "short3": "3Short",
        "double2": "2Double", "float2": "2Float", "long2": "2Int", "short2": "2Short", "reflectance": "3Float", "spectrum": "3Float",
        "enum": "enum", "message": "message", "compound": "compound", "matrix": "matrix", "fltMatrix": "matrix", "time": "time",
    }  # fmt: skip

    def __init__(self, scene: MaText, prefix: str, path: str):
        self.scene, self.path, self.prefix = scene, path, prefix
        self.at: Optional[MaNode] = None
        self.edits = MaEdits(self)

    def keep(self, verb: str, statement: str) -> None:
        """Hold *statement* with what it is of, so it can be written again as it stands."""
        if verb in ("setAttr", "addAttr", "lockNode") and self.at is not None:
            self.at.text.append(statement)
        elif verb == "requires" and statement not in self.scene.head:
            self.scene.head.append(statement)

    def named(self, name: str) -> str:
        """*name* (or a path) as this file's names stand in the scene."""
        if not self.prefix:
            return name
        return "|".join(
            part.lstrip(":") if not part or part[0] == ":" or part in self.scene.DEFAULTS else self.prefix + part
            for part in name.split("|")
        )

    def ways(self, path: str) -> List[List[int]]:
        """Each way down to what *path* names here; a node every scene may have
        (``createNode -s``) has no prefix."""
        found = self.scene.ways(self.named(path))
        if found or not self.prefix:
            return found
        return [way for way in self.scene.ways(path) if self.scene.nodes[way[0]].shared]

    def one(self, path: str) -> Optional[MaNode]:
        ways = self.ways(path)
        return self.scene.nodes[ways[0][-1]] if ways else None

    def end(self, text: str) -> Optional[Tuple[Tuple[int, ...], str]]:
        """A wire's end: the way down to the node *text* names, and the plug."""
        path, _dot, attr = text.partition(".")
        ways = self.ways(path) if path else [[self.at.id]] if self.at else ()
        return (tuple(ways[0]), attr) if ways else None

    @staticmethod
    def flags(tokens: Sequence[Tuple[str, bool]], takes: Dict[str, int]) -> Tuple[Dict[str, Any], List[Tuple[str, bool]]]:
        """``({flag: its value, or True}, the rest)``, flags before the first plain word
        and after it alike."""
        held: Dict[str, Any] = {}
        rest: List[Tuple[str, bool]] = []
        at = 0
        while at < len(tokens):
            text, quoted = tokens[at]
            if not quoted and text[0] == "-" and text[1:2].isalpha() and text[1:4] not in ("inf", "nan"):
                if takes.get(text):
                    held[text] = tokens[at + 1][0]
                    at += 1
                else:
                    held[text] = True
            else:
                rest.append(tokens[at])
            at += 1
        return held, rest

    # ---------------------------------------------------------- the statements
    def do_createNode(self, tokens) -> None:
        held, rest = self.flags(tokens, {"-n": 1, "-name": 1, "-p": 1, "-parent": 1})
        above = held.get("-p") or held.get("-parent")
        parent = self.one(above) if above else None
        name = held.get("-n") or held.get("-name") or rest[0][0]
        shared = "-s" in held or "-shared" in held
        under = [parent.id] if parent else []
        held = next((node for node in self.scene.find(name) if node.parents == under), None) if shared else None
        self.at = held or self.scene._add(name if shared else self.named(name), rest[0][0], parent.id if parent else None)
        if held is None:
            self.at.shared = shared
            if rest[0][0] in MaEdits.NODES:
                self.edits.nodes.append(self.at.id)

    def do_rename(self, tokens) -> None:
        if tokens and tokens[0][0] == "-uid" and self.at is not None:
            self.at.uuid = tokens[1][0]

    def do_select(self, tokens) -> None:
        words = [t for t, quoted in tokens if quoted or t[0] != "-"]
        if words:
            hits = self.scene.find(words[-1].lstrip(":"))
            self.at = hits[0] if hits else self.one(words[-1])
            if self.at is not None:
                self.at.units = self.scene.units

    def do_lockNode(self, tokens) -> None:
        held, rest = self.flags(tokens, {"-l": 1, "-lock": 1, "-lu": 1, "-lockUnpublished": 1})
        node = self.one(rest[0][0]) if rest else self.at
        if node is not None:
            node.locked = held.get("-l", held.get("-lock", "on")) in MaText.TRUE

    def do_currentUnit(self, tokens) -> None:
        held, _rest = self.flags(tokens, {"-l": 1, "-linear": 1, "-a": 1, "-angle": 1, "-t": 1, "-time": 1})
        said = {"linear": ("-l", "-linear"), "angle": ("-a", "-angle"), "time": ("-t", "-time")}
        stated = {unit: held[flag] for unit, flags in said.items() for flag in flags if flag in held}
        self.scene.units = {**self.scene.units, **stated}

    def do_fileInfo(self, tokens) -> None:
        if len(tokens) > 1 and not self.prefix:
            self.scene.file_info[tokens[0][0]] = tokens[1][0]

    def do_requires(self, tokens) -> None:
        """What plug-ins the file names: each type is read by what the table holds."""

    def do_addAttr(self, tokens) -> None:
        if self.at is None:
            return
        held, _rest = self.flags(tokens, self.ADD)

        def of(short: str, long: str) -> Any:
            return held.get(short, held.get(long))

        name = of("-ln", "-longName") or of("-sn", "-shortName")
        kind = of("-at", "-attributeType")
        data = of("-dt", "-dataType")
        kind = self.KIND.get(kind, kind) if kind else {"string": "t:String", "matrix": "matrix"}.get(data) or self.KIND.get(data) or f"t:{data}"
        default = of("-dv", "-defaultValue")
        fields = None
        if kind == "enum":
            fields, value = {}, -1
            for field in (of("-en", "-enumName") or "").split(":"):
                label, _eq, at = field.partition("=")
                value = int(at) if at else value + 1
                if label:
                    fields[str(value)] = label
        flags = ("k" if of("-k", "-keyable") in MaText.TRUE else "") + ("a" if "-m" in held or "-multi" in held else "") + "rw"
        flags += "h" if of("-h", "-hidden") in MaText.TRUE else ""
        flags += "n" if of("-s", "-storable") in MaText.FALSE else ""  # its value is in no file: a plug-in's own note
        row = [of("-sn", "-shortName") or name, kind, flags, of("-p", "-parent"), float(default) if default is not None else (0.0 if kind not in ("compound",) and not str(kind).startswith("t:") else None)]
        if row[3]:
            row[3] = self.scene.long(self.at, row[3]) or row[3]
        limits = {k: float(v) for k, v in (("min", of("-min", "-minValue")), ("max", of("-max", "-maxValue"))) if v is not None}
        if fields is not None or limits:
            row.append(fields)
        if limits:
            row.append(limits)
        self.at.added[name] = row

    def do_setAttr(self, tokens, more: Sequence[str] = ()) -> None:
        """*more*: the plain words it ends in, where they are many."""
        held, rest = self.flags(tokens, self.SET)
        if not rest:
            return
        text = rest[0][0]
        node = self.at if text.startswith(".") else self.one(text.partition(".")[0])
        if node is None:
            return
        steps = MaText.STEP.findall(text.partition(".")[2])
        plug = self.scene.canon(node, text.partition(".")[2])
        if plug is None:
            return
        states = {
            word: held[flag] in MaText.TRUE
            for word, flags in (("lock", ("-l", "-lock")), ("keyable", ("-k", "-keyable")), ("channelBox", ("-cb", "-channelBox")))
            for flag in flags
            if flag in held
        }
        if states:
            node.flags.setdefault(plug, {}).update(states)
        size = held.get("-s") or held.get("-size")
        if size:
            node.sizes[plug] = int(size)
        values = rest[1:]
        if not values and not more:
            return
        kind = held.get("-type") or held.get("-typ")
        if kind == "dataReferenceEdits":
            self.edits.read(values)
            return
        ranged = next((i for i, s in enumerate(steps) if s[2]), None)
        if ranged is not None:
            self._run(node, plug, steps, ranged, [text for text, _quoted in values] + list(more) if values else more)
            return
        values += [(word, False) for word in more]
        row = self.scene.row(node, MaText.leaf(plug)) or ["", "", "", None, None]
        value = self._value(values, kind, row[1])
        kids = self.scene.children_of(node, MaText.leaf(plug)) if isinstance(value, tuple) else ()
        if kids and len(kids) == len(value) and not plug.endswith("]"):
            for kid, part in zip(kids, value):
                node.values[MaText.stem(plug) + kid] = part
        elif kids and len(kids) == len(value):
            for kid, part in zip(kids, value):
                node.values[f"{plug}.{kid}"] = part
        else:
            node.values[plug] = value

    def _run(self, node: MaNode, plug: str, steps, ranged: int, words: Sequence[str]) -> None:
        """A run of elements (``.vt[0:7]``, ``.wl[0:3].w``): kept as it is written."""
        first, last = int(steps[ranged][1]), int(steps[ranged][2])
        head = f"{self.scene.long(node, steps[ranged][0])}[{first}]"
        base = plug.replace(head, head.split("[", 1)[0] + "[*]", 1)
        node.bulk.setdefault(base, []).append((first, last, words))

    @classmethod
    def _number(cls, text: str) -> Any:
        if text in MaText.TRUE:
            return True
        if text in MaText.FALSE:
            return False
        try:
            return float(text)
        except ValueError:
            return text

    def _value(self, values: Sequence[Tuple[str, bool]], kind: Optional[str], declared: str) -> Any:
        """What a ``setAttr`` gives: a number, a flag, a string, a tuple, or the words
        themselves for data this reader reads where it is used."""
        if kind == "string" or (kind is None and values[0][1]):
            if len(values) > 1 and not values[0][1]:  # ``("a long" + " string")``
                return "".join(text for text, quoted in values if quoted)
            return values[0][0]
        if kind == "matrix":
            words = [v for v, _q in values]
            if words and words[0] == "xform":
                return ("xform", tuple(words[1:]))
            return [float(v) for v in words[:16]]
        if kind in (None, "double2", "float2", "long2", "short2", "double3", "float3", "long3", "short3", "double4"):
            read = tuple(self._number(v) for v, _q in values)
            return read[0] if len(read) == 1 else read
        return (kind, [v for v, _q in values])

    def do_connectAttr(self, tokens) -> None:
        held, rest = self.flags(tokens, {"-l": 1, "-lock": 1, "-rd": 1, "-referenceDest": 1})
        if len(rest) < 2:
            return
        source, target = self.end(rest[0][0]), self.end(rest[1][0])
        if source and target:
            words = "".join(f" {flag}" if value is True else f' {flag} "{value}"' for flag, value in held.items())
            self.scene.join(MaWire(*source, *target, words))

    def do_disconnectAttr(self, tokens) -> None:
        _held, rest = self.flags(tokens, {})
        if len(rest) > 1:
            self.part(rest[0][0], rest[1][0])

    def part(self, source: str, target: str) -> bool:
        """Cut the wire between two plugs; whether there was one."""
        ends = [self.end(source), self.end(target)]
        return all(ends) and self.scene.part(*((self.scene.nodes[way[-1]], attr) for way, attr in ends))

    def do_parent(self, tokens) -> None:
        """An instance: ``parent -s -nc -r -add "|a|shape" "b"``."""
        held, rest = self.flags(tokens, {})
        if not ({"-add", "-addObject"} & held.keys()) or len(rest) < 2:
            return
        node, above = self.one(rest[0][0]), self.one(rest[-1][0])
        if node is None or above is None or above.id in node.parents:
            return
        self.scene.hang(node, above)

    def do_relationship(self, tokens) -> None:
        self.linked(*(text for text, _quoted in tokens))

    def linked(self, kind: str, _linker: str = "", _lit: str = "", light: str = "") -> None:
        """Light links. Every scene links what is in it to the set of all lights; one that
        takes a light off something, or gives it one of its own, is not read."""
        if kind.lower().endswith("ignore") or light.lstrip(":") != "defaultLightSet.message":
            self.scene.unread["relationship"] = self.scene.unread.get("relationship", 0) + 1

    def do_file(self, tokens) -> None:
        held, rest = self.flags(
            tokens, {"-rdi": 1, "-ns": 1, "-namespace": 1, "-rfn": 1, "-referenceNode": 1, "-op": 1, "-typ": 1, "-type": 1, "-dr": 1, "-rpr": 1}
        )
        if not rest:
            return
        node = self.named(held.get("-rfn") or held.get("-referenceNode") or "")
        if "-rdi" in held:  # each is stated so first, and there whether it is loaded
            self.scene.unloaded.setdefault(node, held.get("-dr") in ("1", "on", "yes", "true"))
        if not ({"-r", "-reference"} & held.keys()) or self.scene.unloaded.get(node):
            return
        path = self.file(rest[0][0])
        if path is None:
            self.scene.missing.append(rest[0][0])
            return
        space, before = (held.get("-ns") or held.get("-namespace") or "").strip(":"), held.get("-rpr")
        units = self.scene.units
        try:
            self.scene.read(path, self.prefix + (f"{space}:" if space else f"{before}_" if before and before != ":" else ""))
        finally:
            self.scene.units = units  # the other file's numbers are in its own

    def file(self, stated: str) -> Optional[str]:
        """The ``.ma`` a file names, where it is: there, under this one's project, or beside
        this one; ``None`` where it is nowhere, or only Maya reads it."""
        stated = re.sub(r"\{\d+\}$", "", stated.replace("\\", "/"))  # which copy of one it is
        if not stated.lower().endswith(".ma"):
            return None
        folder = os.path.dirname(self.path)
        tries = [stated, os.path.join(folder, os.path.basename(stated))]
        if "//" in stated[1:]:  # ``<the project>//scenes/rig.ma``
            above = folder
            while above != os.path.dirname(above) and not os.path.isfile(os.path.join(above, "workspace.mel")):
                above = os.path.dirname(above)
            tries.insert(1, os.path.join(above, stated[1:].split("//", 1)[1]))
        return next((path for path in tries if os.path.isfile(path)), None)

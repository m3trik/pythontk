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
from contextlib import contextmanager
from functools import lru_cache
from typing import Any, Dict, FrozenSet, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple

from pythontk.file_utils.ma_file.ma_edits import MaEdits
from pythontk.file_utils.ma_file.ma_history import MaHistory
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

    def own(self, node_type: str) -> Dict[str, list]:
        """The attributes *node_type* holds beyond the transform or joint it is a kind of
        (HumanIK's effector: its reach, pinning and look), as :meth:`rows` gives them; none
        for a transform, a joint, and a type of neither."""
        kinds = self.kinds(node_type) if node_type in self else frozenset()
        base = "joint" if "joint" in kinds else "transform" if "transform" in kinds else None
        if base is None or node_type == base:
            return {}
        plain = self.rows(base)
        return {name: row for name, row in self.rows(node_type).items() if name not in plain}

    def oriented(self, node_type: str) -> bool:
        """Whether a node of *node_type*, no joint, holds a joint orient (HumanIK's
        effector): Maya composes it after the node's turn, as a joint's (``MaEval.local``)."""
        return node_type in self and "joint" not in self.kinds(node_type) and "jointOrient" in self.rows(node_type)

    def classification(self, node_type: str) -> str:
        return (self._types.get(node_type) or [None, ""])[1]

    def plugin(self, node_type: str) -> Optional[Tuple[str, str]]:
        """``(name, version)`` of the plug-in that gives *node_type*; ``None`` for Maya's own."""
        held = (self._types.get(node_type) or [])[3:]
        return tuple(held[0]) if held else None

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

    __slots__ = ("id", "name", "type", "uuid", "parents", "children", "added", "values", "bulk", "flags", "sources", "outs", "locked", "default", "shared", "sizes", "text", "units", "way")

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
        self.way: Sequence[int] = ()  # down to it, of one read at another than the first of its places (``MaTextScene``)

    @property
    def is_time_curve(self) -> bool:
        """Whether it is a key curve over time, where a driven key's is over any number."""
        return self.type.startswith("animCurveT")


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

    #: What a string holds, its escapes as they stand: a step for each of those, none for each letter.
    WITHIN = r'[^"\\]*(?:\\.[^"\\]*)*'
    TOKEN = re.compile(rf'"({WITHIN})"|([^\s;]+)')
    _STRING = re.compile(WITHIN)
    #: What starts a string, ends a statement, or is a comment, where no string is.
    _MARK = re.compile(r'"|;|//[^\n]*')
    #: A number that is none, as C++ on Windows spells it.
    _NO_NUMBER = re.compile(r"([+-]?)(?:(1\.#INF)|1\.#(?:IND|QNAN|SNAN)|nan\((?:ind|snan)\))0*")
    ESCAPED = re.compile(r"\\.")
    STEP = re.compile(r"([A-Za-z_]\w*)(?:\[(-?\d+)(?::(\d+))?\])?")
    ESCAPES = {"n": "\n", "t": "\t", "r": "\r"}
    TRUE, FALSE = frozenset({"yes", "on", "true"}), frozenset({"no", "off", "false"})
    LONG = 200  # letters of numbers at a ``setAttr``'s end that are left as they are
    #: A row of numbers something moves a part of, or of switches, as Maya has one: a
    #: ``compound`` whose parts are its own name and their places (:meth:`give_row`); it keys
    #: no part of an array, and has none of switches.
    ROW = "row"
    #: The vectors an attribute is kept whole as (a position, a color): its children are
    #: its slots, never numbers of their own.
    VECTORS = ("3Double", "3Float", ROW)
    #: The rows of numbers an attribute holds, one of them each (:meth:`give_array`).
    ARRAYS = ("t:doubleArray", "t:Int32Array")
    #: What a vector given to a node (:meth:`give`) names its slots by, after its own name.
    SLOTS = "XYZ"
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
        "hardwareRenderGlobals": "hardwareRenderGlobals", "defaultLightList1": "defaultLightList", "shaderGlow1": "shaderGlow",
    }  # fmt: skip
    #: What a new scene's file says it was made by: without it Maya reads an old one's, its colors too.
    MADE_BY = {"application": "maya", "product": "Maya 2025", "version": "2025"}
    #: What a new scene's own nodes hold and their types do not, by the names Maya writes them by in
    #: each file it saves: it opens one that leaves them out with the types' own (measured in Maya
    #: 2025: pixels of no width, a viewport that rounds its light).
    NEW = {
        "defaultColorMgtGlobals": {
            "cfe": True, "cfp": "<MAYA_RESOURCES>/OCIO-configs/Maya2022-default/config.ocio", "vtn": "ACES 1.0 SDR-video (sRGB)",
            "vn": "ACES 1.0 SDR-video", "dn": "sRGB", "wsn": "ACEScg", "otn": "ACES 1.0 SDR-video (sRGB)",
            "potn": "ACES 1.0 SDR-video (sRGB)",
        },
        "defaultResolution": {"pa": 1}, "hardwareRenderingGlobals": {"fprt": True},
        "initialShadingGroup": {"ro": True}, "initialParticleSE": {"ro": True},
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
        self._tails: Dict[str, Dict[int, Dict[str, Set[int]]]] = {}  # what `ends_at` worked out, by name
        self.units = {"linear": "cm", "angle": "deg", "time": "film"}
        #: Whether what it is told comes of an app that holds a number in single precision. A limit typed 0.24 is
        #: 0.23999999463558197 there, which leaves a switch that reads the slider at its end all but off.
        self.single = False
        self.shown: Dict[str, str] = {}  # the units it opens in, where its numbers are in others (:attr:`worked`)
        self.file_info: Dict[str, str] = {}
        self.unread: Dict[str, int] = {}  # statements this reader has no use for
        #: ``{a plug a statement names, which no node read has: the statement's verb}``; the statement is left out.
        self.astray: Dict[str, str] = {}
        self.missing: List[str] = []  # files named and not there, not a ``.ma``, or being read
        #: ``{a reference's node: whether it is unloaded}``, as the first file to name it says.
        self.unloaded: Dict[str, bool] = {}
        self._reading: List[str] = []  # each file being read, and the one it is read for
        self._only: Optional[FrozenSet[str]] = None  # the node types a part of a file is read of (:meth:`load`)
        self.valued = True  # whether what a node's attributes hold is read (:meth:`load`)
        self.closing: List[str] = []  # each light link and each word of metadata, as it is stated, where they are not
        self._trial: Optional[Dict[Tuple[MaNode, str], Tuple[Any, ...]]] = None  # what :meth:`trial` hears
        self.path = ""
        self.head: List[str] = []  # each ``requires``
        #: Each ``connectAttr`` by its place in the file, and the places of those each node is on the way of.
        self._wires: Dict[int, MaWire] = {}
        self._ends: Dict[int, Tuple[Tuple[int, str], Tuple[int, str]]] = {}  # the plugs it joined
        self._met: Dict[int, Set[int]] = {}
        self._wired = 0  # the place last given
        self._free: Dict[Tuple[int, str], int] = {}  # each array's next place, above all it was given
        self.history = MaHistory(self)  # what a builder's records change, to be taken back
        #: Whether :meth:`write` had letters to say that the file's code page has not.
        self.numbered = False

    def touch(self, node: MaNode) -> None:
        """Say that *node* is about to change (:attr:`history`). Each method here that changes
        one does; what changes a node by hand calls it first."""
        if self.history.who is not None:
            self.history.touch(node)

    # ---------------------------------------------------------------- the text
    @classmethod
    def statements(cls, lines: Iterable[str]) -> Iterator[str]:
        """Each statement whole, without its comments: one ends at a ``;`` that stands in no string."""
        held: List[str] = []
        inside = False  # a string
        for line in lines:
            if '"' not in line and ";" not in line and (inside or "/" not in line):  # as millions of a mesh's
                if held or line.strip():
                    held.append(line)
                continue
            quotes = line.count('"')
            if inside and not quotes:
                held.append(line)
                continue
            ends = line.find(";")
            whole = ends < 0 or not line[ends + 1 :].strip()
            if not inside and whole and quotes % 2 == 0 and "//" not in line and not (quotes and "\\" in line):  # as all but a few are
                if held or line.strip(" \t\n;"):
                    held.append(line)
                if ends >= 0 and held:
                    yield "".join(held)
                    held = []
                continue
            start = at = 0
            while True:
                if inside:
                    at = cls._STRING.match(line, at).end()
                    if at >= len(line):
                        break
                    inside = line[at] != '"'  # else a backslash that ends the line
                    at += 1
                    continue
                mark = cls._MARK.search(line, at)
                if mark is None:
                    break
                at = mark.end()
                if mark.group() == '"':
                    inside = True
                    continue
                part = line[start : at if mark.group() == ";" else mark.start()]
                if held or part.strip(" \t\n;"):
                    held.append(part if held or not start else part.lstrip())
                start = at
                if mark.group() == ";" and held:
                    rest = line[at:]
                    yield "".join(held) + ("\n" if rest.strip() else rest)
                    held = []
            if held or line[start:].strip():
                held.append(line[start:] if held or not start else line[start:].lstrip())
        if held:
            yield "".join(held)

    @classmethod
    def real(cls, text: Any) -> float:
        """The number *text* is, one that is none (``-nan(ind)``, ``1.#INF``) too.

        Raises:
            ValueError: It is no word for a number.
        """
        try:
            return float(text)
        except ValueError:
            said = cls._NO_NUMBER.fullmatch(text)
            if said is None:
                raise
            return float(f"{said[1]}inf") if said[2] else math.nan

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

    #: What a part of a file (:meth:`load`'s *only*) reads whatever it leaves out: what the
    #: whole of it is in, and each node named, which says whether what follows is read.
    OF_THE_FILE = frozenset({"requires", "currentUnit", "fileInfo", "createNode", "select"})
    #: The statements that are of the node last named, read where that node is.
    OF_A_NODE = frozenset({"setAttr", "addAttr", "rename", "lockNode"})

    @classmethod
    def load(cls, path: str, only: Optional[Iterable[str]] = None, values: bool = True) -> "MaText":
        """The file at *path* and every file it references.

        Parameters:
            path: The file.
            only: Read no node but those of these types and those every scene has (its
                ``script`` nodes, for what a file says of its time slider): a part of a
                large file at the cost of its lines. Nothing else of it is read, its
                wires and what it references included, so a node whose parent is left
                out stands under none.
            values: Read what each attribute holds. Without, a node has its statements as
                they stand (``MaNode.text``) and nothing in ``values``: how the file is
                hung and wired, at a tenth of the time. A wire keeps its plug where
                nothing declares it (a plug-in's own on one of Maya's nodes).
        """
        scene = cls()
        scene._only = None if only is None else frozenset(only)
        scene.valued = values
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
        for name, held in cls.NEW.items():
            for plug, value in held.items():
                scene.put(scene.find(name)[0], plug, value, kind="string" if isinstance(value, str) else "")
        asked = scene.find("defaultRenderGlobals")[0]  # as Maya says what a bare face wears: it opens a file that does not with lambert1
        scene.say(asked, 'addAttr -ci true -h true -sn "dss" -ln "defaultSurfaceShader" -dt "string"')
        scene.put(asked, "dss", next(iter(cls.DEFAULT_VALUES)), kind="string")
        return scene

    def view(self) -> MaNode:
        """Maya's own perspective camera, which every scene opens with and no file added to
        one brings."""
        found = self.find("perspShape")
        if not found:
            found = [self._add("perspShape", "camera", None)]
            found[0].default = True
        return found[0]

    #: What a node every scene has holds that its type does not, as Maya makes it (measured in
    #: a new scene of Maya 2025): a file that says nothing of one is read so.
    DEFAULT_VALUES = {"standardSurface1": {"baseColorR": 0.4, "baseColorG": 0.4, "baseColorB": 0.4, "specularRoughness": 0.5}}

    @classmethod
    def as_new(cls, name: str, types: Optional[MaNodeTypes] = None) -> Dict[str, Any]:
        """What the node *name* of every scene holds in a new one (:attr:`NEW`), a setting its type
        declares under its long name."""
        held = cls.NEW.get(name, {})
        rows = (types or MaNodeTypes.get()).rows(cls.DEFAULTS[name])
        return {long: held.get(row[0], row[4]) for long, row in rows.items()}

    #: An expression's words for the clock.
    CLOCK = re.compile(r"(?<![\w.$])(?:frame|time)(?!\w)")

    def _add_defaults(self) -> None:
        for name, node_type in self.DEFAULTS.items():
            if node_type in self.types:
                node = self._add(name, node_type, None)
                node.default = True
                node.values.update(self.DEFAULT_VALUES.get(name, {}))

    def _wire_defaults(self) -> None:
        """What every scene wires and no file says: the clock into each expression that reads it
        (Maya does as it opens one a file leaves unwired); and the first shading group's
        shader, the one the file names (``defaultRenderGlobals``), else its Maya's own (a
        selection Maya exports names none): ``standardSurface1`` from Maya 2024 on,
        ``lambert1`` before."""
        clock = next((n for n in self.nodes.values() if n.default and n.type == "time"), None)
        for node in self.nodes.values() if clock is not None else ():
            if node.type == "expression" and "time" not in node.sources and self.CLOCK.search(str(node.values.get("internalExpression") or "")):
                self.connect((clock.id, "outTime"), (node.id, "time"))
        group = next((n for n in self.nodes.values() if n.default and n.name == "initialShadingGroup"), None)
        if group is None or "surfaceShader" in group.sources:
            return
        year = next((int(hit.group(1)) for line in self.head for hit in [re.match(r'requires maya "(\d{4})', line)] if hit), 0)
        own = "standardSurface1" if year >= 2024 else "lambert1"
        named = next((n.values["defaultSurfaceShader"] for n in self.nodes.values() if "defaultSurfaceShader" in n.values), own)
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
        reader, codec = _Reader(self, prefix, path), getattr(lines, "encoding", None) or "utf-8"
        for statement in self.statements(lines):
            if "&#" in statement:
                statement = self.lettered(statement, codec)
            verb = statement.split(None, 1)[0]
            if self._only is not None and verb not in self.OF_THE_FILE and not (reader.kept and verb in self.OF_A_NODE):
                continue
            act = getattr(reader, f"do_{verb}", None)
            if act is None:
                self.unread[verb] = self.unread.get(verb, 0) + 1
                reader.keep(verb, statement)
            elif verb == "setAttr" and not self.valued:
                reader.keep(verb, statement)
            else:
                cut = statement.rfind('"') + 1 if verb == "setAttr" and len(statement) > 2 * self.LONG else 0
                if len(statement) - cut > self.LONG and cut:
                    reader.do_setAttr(self.tokens(statement[:cut])[1:], MaWords(statement, cut))
                else:
                    act(self.tokens(statement)[1:])
                reader.keep(verb, statement)
        reader.edits.make()
        for node in self.nodes.values():
            for name in [name for name, row in node.added.items() if row[1] == "compound"]:
                kids = self.children_of(node, name)
                if kids == self.parts_of(name, len(kids)):
                    kinds = {node.added[kid][1] for kid in kids}
                    if kinds == {"Boolean"} or kinds <= {"Double", "Float", "Int", "Short"} and any(kid in node.sources for kid in kids):
                        node.added[name][1] = self.ROW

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
        self.touch(node)
        self.nodes[node.id] = node
        self._named.setdefault(name, []).append(node.id)
        self._tails.pop(name, None)
        if parent is not None:
            node.parents.append(parent)
            self.nodes[parent].children.append(node.id)
        elif self.is_a(node, "dagNode"):
            self.roots.append(node.id)
        return node

    def is_a(self, node: MaNode, kind: str) -> bool:
        return kind in self.types.kinds(node.type)

    def retype(self, node: MaNode, node_type: str) -> None:
        """Make *node* one of *node_type*. An attribute something gave it that the type
        holds (by its long name) is the type's own from then on: its value and wires stay,
        its declaration goes (Maya refuses one declared again), and it is keyable as the
        type has it. A choice given by its word is that choice, and left where the type has
        no such word."""
        self.touch(node)
        node.type = node_type
        rows = self.types.rows(node_type)
        own = {attr: row for attr, row in node.added.items() if attr in rows}
        if not own:
            return
        for attr in own:
            del node.added[attr]
        words = {attr: node.values.pop(attr, None) for attr, row in own.items() if row[1] == "t:String" and rows[attr][1] != row[1]}
        says = re.compile(r'^\s*(?:addAttr\b.*-ln|setAttr\b[^"]*)\s"\.?(%s)"' % "|".join(map(re.escape, own)))
        kept = []
        for statement in node.text:
            said = says.search(statement)
            if said is not None:
                if said[1] in words or statement.split(None, 1)[0] == "addAttr":
                    continue
                if "k" not in rows[said[1]][2]:
                    statement = statement.replace(" -k on ", " ", 1)
            kept.append(statement)
        node.text = kept
        for attr, word in words.items():
            fields = (rows[attr] + [None] * 6)[5] or {}
            if word in fields.values():
                self.give(node, attr, word)

    def rename(self, node: MaNode, name: str) -> None:
        """Give *node* another *name*."""
        self.touch(node)
        self._named[node.name].remove(node.id)
        self._numbered.clear()
        self._tails.clear()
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

    def ends_at(self, name: str, many: int) -> Dict[str, Set[int]]:
        """``{the end of a path, *many* names long: the ids of the nodes it names}`` of each path down to a node called
        *name*: :meth:`find`, for all of that name at once."""
        held = self._tails.setdefault(name, {})
        if many not in held:
            held[many] = {}
            for uid in self._named.get(name, ()):
                for way in self.chains(uid):
                    if len(way) >= many:
                        held[many].setdefault("|".join(self.nodes[at].name for at in way[-many:]), set()).add(uid)
        return held[many]

    def chains(self, uid: int) -> List[List[int]]:
        """Each way down to the node *uid*: one per instance."""
        held = [] if uid in self._ways else [uid]
        while held:  # its parents' first, without recursion: a chain may be a thousand deep
            at = held[-1]
            parents = self.nodes[at].parents
            unknown = [parent for parent in parents if parent not in self._ways]
            if unknown:
                held += unknown
                continue
            self._ways[held.pop()] = [up + [at] for parent in parents for up in self._ways[parent]] if parents else [[at]]
        return self._ways[uid]

    # --------------------------------------------------------------- the plugs
    def row(self, node: MaNode, attr: str) -> Optional[list]:
        """What is declared of *node*'s *attr* (its long name)."""
        return node.added.get(attr) or self.types.rows(node.type).get(attr)

    def lacks(self, node: MaNode, attr: str) -> bool:
        """Whether *node* has no *attr* (its long name) until it is added: one nothing
        declares, or one Arnold gives Maya's own nodes while it is loaded (``aiRadius``),
        which a scene states by adding it: it opens alike with Arnold and without, and
        Arnold reads it either way (measured in Maya 2025)."""
        arnolds = attr[:2] == "ai" and attr[2:3].isupper() and node.type[:2] != "ai"
        return attr not in node.added and (arnolds or self.row(node, attr) is None)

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
        self.touch(self.nodes[target[0]])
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
        node = self.nodes[target[0]]
        if target[1] in node.sources:
            self.touch(node)
            was = node.sources.pop(target[1])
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
        self.touch(self.nodes[target[0]])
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

    def wires_into(self, node: MaNode) -> Dict[int, Tuple[MaWire, Tuple[int, str], Tuple[int, str]]]:
        """``{its place in the file: (a wire that ends at *node*, the two plugs it joins)}``."""
        return {place: (self._wires[place], *self._ends[place]) for place in self._meeting((node.id,)) if self._ends[place][1][0] == node.id}

    def cut(self, places: Iterable[int]) -> None:
        """Take out the wires at *places* (:meth:`wires_into`)."""
        for place in places:
            self._sever(place)

    def rejoin(self, wires: Mapping[int, Tuple[MaWire, Tuple[int, str], Tuple[int, str]]]) -> List[MaWire]:
        """Have each of *wires* (:meth:`wires_into`) at its place in the file, joined as it was.
        Those an end of which is gone are returned."""
        gone = []
        for place, (wire, source, target) in sorted(wires.items()):
            if any(uid not in self.nodes for uid in (*wire.source, *wire.target)):
                gone.append(wire)
                continue
            if self.nodes[target[0]].sources.get(target[1]) != source:
                self.connect(source, target)
            self._stand(place, wire, source, target)
        self._wires = dict(sorted(self._wires.items()))
        return gone

    def _stand(self, place: int, wire: MaWire, source: Tuple[int, str], target: Tuple[int, str]) -> None:
        self._wires[place], self._ends[place] = wire, (source, target)
        for uid in {*wire.source, *wire.target}:
            self._met.setdefault(uid, set()).add(place)

    def _meeting(self, uids: Iterable[int]) -> List[int]:
        """The places of the wires that start, end or pass at one of *uids*."""
        return sorted(set().union(*(self._met.get(uid, ()) for uid in uids)))

    def _cut(self, place: int) -> MaWire:
        wire = self._wires.pop(place)
        del self._ends[place]
        for uid in {*wire.source, *wire.target}:
            self._met[uid].discard(place)
        return wire

    def last(self, uids: Iterable[int]) -> None:
        """State the nodes *uids* after all others, in the order given."""
        for uid in uids:
            self.nodes[uid] = self.nodes.pop(uid)

    def drop(self, *uids: int) -> None:
        """Take nodes, and what hangs under them alone, out of the scene; of what hangs under
        another too, the sets this instance of it was in."""
        gone: List[int] = []
        for uid in uids:
            self._drop(uid, gone)
        for place in self._meeting(gone):
            source, target = self._ends[place]
            if source[0] not in self.nodes or target[0] not in self.nodes:
                if target[0] in self.nodes:
                    self.touch(self.nodes[target[0]])
                self._cut(place)
            elif source[1].startswith("instObjGroups") and not all(uid in self.nodes for uid in self._wires[place].source):
                self._sever(place)  # it passed by one that went

    def _drop(self, uid: int, gone: List[int]) -> None:
        node = self.nodes.get(uid)
        if node is None:
            return
        self.touch(node)
        gone.append(uid)
        for kid in list(node.children):
            if self.nodes[kid].parents == [uid]:
                self._drop(kid, gone)
            else:
                self.touch(self.nodes[kid])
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
        self._tails.clear()
        del self.nodes[uid]

    @property
    def worked(self) -> Dict[str, str]:
        """The units a person works the scene in: those its file ends in."""
        return {**self.units, **self.shown}

    def restore(self, node: MaNode, parents: Sequence[int]) -> None:
        """Have *node*, a dropped one too, stand in the scene under *parents*, among what
        hangs there in the order the file made them."""
        there = node.id in self.nodes
        if there and list(parents) == node.parents:
            return
        if there:
            for above in node.parents:
                self.nodes[above].children.remove(node.id)
            self.roots = [uid for uid in self.roots if uid != node.id]
        else:
            self.nodes[node.id] = node
            self.nodes = dict(sorted(self.nodes.items()))
            self._named.setdefault(node.name, []).append(node.id)
        node.parents = list(parents)
        for beside in [self.nodes[above].children for above in parents] or ([self.roots] if self.is_a(node, "dagNode") else []):
            beside.insert(sum(uid < node.id for uid in beside), node.id)
        self._numbered.clear()
        self._tails.clear()
        self._ways.clear()

    # ------------------------------------------------------------- the writing
    def stated(self) -> Iterator[str]:
        """The text of the nodes and of the wires between them, a statement at a time:
        each node after what it hangs under."""
        if not any(line.startswith("requires maya ") for line in self.head):
            # The year's first, which each update of it opens (one after it warns of an older
            # file); an update's own (``2025ff03``) is an error to every one before it.
            yield 'requires maya "2025";\n'
        yield from self.head
        yield from self._required()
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
            # a node the scene may have already is at the root, whatever namespace this is imported in
            source, target = (f":{path}" if self.nodes[way[-1]].shared and path[0] != "|" else path for way, path in ((way, self.path_to(way)) for way in (wire.source, wire.target)))
            yield f'connectAttr "{source}.{wire.out}" "{target}.{wire.into}"{wire.words};\n'
        yield from self.closing
        if self.shown:  # last: a wire made after it would have a conversion of the new unit put on it
            yield self._unit_line(self.worked)
        yield "// End\n"

    def _required(self) -> Iterator[str]:
        """A ``requires`` for each plug-in the head does not name that gives a node of the file,
        as Maya writes one: where it is not loaded, Maya loads it before it reads the node,
        which would be of no type it knows without it."""
        given: Dict[Tuple[str, str], List[str]] = {}
        for node_type in sorted({node.type for node in self.nodes.values() if not node.default}):
            by = self.types.plugin(node_type)
            if by is not None and not any(f'"{by[0]}"' in line for line in self.head):
                given.setdefault(by, []).append(node_type)
        for (name, version), node_types in given.items():
            yield f"requires{''.join(f' -nodeType {json.dumps(each)}' for each in node_types)} {json.dumps(name)} {json.dumps(version)};\n"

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
        """Write the whole scene to *path*, and return it, each letter Maya's :meth:`codeset`
        has no place for by its number (:meth:`encoded`; :attr:`numbered` says there was one)."""
        with open(path, "wb") as fh:
            fh.write(f"//Maya ASCII 2025 scene\n//Codeset: {self.codeset()}\n".encode("ascii"))
        codec = self.codec(path)
        made_by = (f"fileInfo {self.quoted(key)} {self.quoted(value)};\n" for key, value in self.file_info.items())
        with open(path, "ab") as fh:
            for text in itertools.chain(made_by, self.stated()):
                try:
                    fh.write(text.encode(codec, "surrogateescape"))
                except UnicodeEncodeError:
                    fh.write(self.encoded(text, codec))
                    self.numbered = True
        return path

    #: A letter written by its number (:meth:`encoded`).
    NUMBERED = re.compile(r"&#(\d{3,7});")

    @staticmethod
    def encoded(text: str, codec: str) -> bytes:
        """*text* in *codec*, a letter that has no place for as XML writes one, ``&#21517;``: Maya,
        which writes ``?`` for the letter itself, holds, shows and saves that as it is (measured
        in 2025)."""
        return b"".join(one.encode(codec, "surrogateescape" if "\udc80" <= one <= "\udcff" else "xmlcharrefreplace") for one in text)

    @classmethod
    def lettered(cls, text: str, codec: str) -> str:
        """*text* of a file in *codec* with each letter :meth:`encoded` numbered as itself; a number
        that is of a letter *codec* has is a person's own words."""

        def letter(found: Any) -> str:
            try:
                one = chr(int(found.group(1)))
                one.encode(codec, "surrogatepass")
            except UnicodeEncodeError:
                return one
            except (OverflowError, ValueError):
                pass
            return found.group(0)

        return cls.NUMBERED.sub(letter, text)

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
    def _unescaped_lines(text: str) -> List[str]:
        """*text* in lines of about 4000 letters, whole, none ending in a backslash: Maya
        reads a line that does as going on into the next. A run of backslashes
        longer than a line ends the line past it."""
        lines, start = [], 0
        while start < len(text):
            cut = min(start + 4000, len(text))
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
        from pythontk.file_utils._file_utils import FileUtils

        mark = cls.NOTE.format(key).encode("ascii")
        lines = [mark + part.encode("ascii") + b"\n" for part in cls._unescaped_lines(json.dumps(data))]
        part = f"{path}.part"
        try:
            with open(path, "rb") as old, open(part, "wb") as new:
                head = cls._head(old, path)
                new.writelines([line for line in head if not line.startswith(mark)] + lines)
                old.seek(sum(map(len, head)))
                shutil.copyfileobj(old, new, 1 << 20)
            FileUtils.replace_file(part, path)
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
    #: The words Maya keeps for itself, which no node is named (it numbers one: ``off1``),
    #: measured in Maya 2025: its script's words, and the values it reads as true or false.
    MAYA_WORDS = frozenset(
        "on off yes no true false int float string vector matrix if else for while proc global return break continue do in switch case default".split()
    )

    #: The namespaces each of its scenes holds: no node outside one has their names either.
    MAYA_SPACES = frozenset(("UI", "shared"))

    @classmethod
    def spelled(cls, name: str) -> str:
        """*name* as Maya can hold it: each part a ``:`` sets apart (its namespaces, which
        stay) of ASCII letters, digits and ``_``, no digit first, as a rig's id spells that
        step (``UsdLayers.spelled``); a node's own name that is a word Maya keeps for itself numbered as
        Maya numbers it (:attr:`MAYA_WORDS`: ``off1``), and so one of its own namespaces' (:attr:`MAYA_SPACES`):
        a namespace may be such a word (``in:arm``)."""
        *spaces, own = [UsdLayers.spelled(part) for part in name.split(":") if part] or ["_"]
        kept = cls.MAYA_WORDS if spaces else cls.MAYA_WORDS | cls.MAYA_SPACES
        return ":".join((*spaces, f"{own}1" if own in kept else own))

    @staticmethod
    def own_name(name: str) -> str:
        """*name*, or the last of a path, with no namespace before it: what Maya calls an attribute after
        its node by (a constraint's ``leadW0``), and tells a name it made up by (``one:multMatrix3``)."""
        return name[max(name.rfind("|"), name.rfind(":")) + 1 :]

    @classmethod
    def named_after(cls, said: str, *names: str) -> str:
        """What is called *said* after the nodes called *names*: in the namespace of the first, by the own name of
        each (:meth:`own_name`).

        Example:
            >>> MaText.named_after("mute_{}_{}", "one:hand", "two:lift")
            'one:mute_hand_lift'
        """
        return names[0][: len(names[0]) - len(cls.own_name(names[0]))] + said.format(*map(cls.own_name, names))

    @staticmethod
    def shape_of(name: str) -> str:
        """What Maya itself calls the shape of a node called *name*, whose number goes last.

        Example:
            >>> MaText.shape_of("key"), MaText.shape_of("locator12")
            ('keyShape', 'locatorShape12')
        """
        stem = name.rstrip("0123456789")
        return f"{stem}Shape{name[len(stem):]}"

    @classmethod
    def folds_to(cls, given: str, name: str) -> bool:
        """Whether *name* is what Maya makes of *given*: its spelling (:meth:`spelled`),
        the number and ``_`` it may end in aside (a taken name numbered, by Maya or by the
        app that gave it). ``a b`` folds to ``a_b`` and ``a_b_1``; to ``door``, it does not."""
        def fold(text: str) -> str:
            return cls.spelled(text).rstrip("0123456789_")

        return fold(given) == fold(name)

    #: The name a node's author gave it, where Maya had to fold it (``1st cube`` written
    #: ``_1st_cube``): an attribute a writer gives only there (:meth:`given`).
    GIVEN_NAME = "givenName"

    @classmethod
    def given(cls, node: MaNode) -> str:
        """*node*'s name as its author gave it (:attr:`GIVEN_NAME`), while its own is still
        what Maya makes of that (:meth:`folds_to`): a rename made in Maya since wins."""
        given = node.values.get(cls.GIVEN_NAME) if cls.GIVEN_NAME in node.added else None
        return given if isinstance(given, str) and given and cls.folds_to(given, node.name) else node.name

    def free_name(self, name: str, node_type: str, parent: Optional[MaNode] = None) -> str:
        """*name*, numbered where a node of *node_type* under *parent* cannot have it:
        Maya keeps one name for two objects only under two parents. A name that ends in
        ``#`` takes there the first number no node of the scene has, as Maya's own tools
        name what they make (``effector#``). One Maya cannot hold is spelled as it can
        (:meth:`spelled`): a file that names a node so does not open."""
        if not re.fullmatch(r"[A-Za-z_:][\w:]*#?", name, re.ASCII):
            name = self.spelled(name)
        if name.endswith("#"):
            count = next(n for n in itertools.count(1) if not self._named.get(f"{name[:-1]}{n}"))
            return f"{name[:-1]}{count}"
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
        self.touch(node)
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

    #: A statement of what a transform's channel is held within.
    _LIMIT_END = re.compile(r'\tsetAttr .*"\.(?:min|max)\w+Limit"')

    def put(self, node: MaNode, plug: str, *numbers: Any, kind: str = "", flags: str = "") -> None:
        """Set *node*'s *plug*, named as a file names it, to *numbers*, or to a string. What an
        earlier call set it to by the same words is taken back: a file states it once."""
        if self._trial is not None:
            self._trial[node, self.canon(node, plug) or plug] = numbers
            return
        if kind == "string":
            said = self.quoted(numbers[0])
        else:
            said = " ".join(map(self.word, numbers if kind == "matrix" else self._numbers(node, plug, numbers)))
        states = f'setAttr{flags and f" {flags}"} ".{plug}"{kind and f" -type {self.quoted(kind)}"} '
        known = len(node.values)
        self.say(node, states + said)
        if numbers and len(node.values) == known:  # it held a value already
            *text, last = node.text
            node.text = [statement for statement in text if not statement.startswith(f"\t{states}")] + [last]
        if plug.endswith("LimitEnable"):  # Maya turns down one whose ends cross as it is told, but keeps one they cross after
            first = next((at for at, statement in enumerate(node.text) if self._LIMIT_END.match(statement)), len(node.text) - 1)
            node.text.insert(first, node.text.pop())

    @property
    def trying(self) -> bool:
        """Whether what is said now is heard alone (:meth:`trial`)."""
        return self._trial is not None

    @contextmanager
    def trial(self) -> Iterator[Dict[Tuple[MaNode, str], Tuple[Any, ...]]]:
        """Hear what :meth:`put` and :meth:`give` are told meanwhile, ``{(node, plug): what it
        would hold}``, and set none of it."""
        held, self._trial = self._trial, {}
        try:
            yield self._trial
        finally:
            self._trial = held

    def about(self, node: MaNode, name: str) -> Dict[str, Any]:
        """What is said of the attribute *name* a person gave *node*, beside its value, as
        :meth:`give` takes it: its ``label``, ``default``, limits (``min``, ``max``,
        ``soft_min``, ``soft_max``), its choices (``items``: ``[(number, word), ...]``),
        whether three numbers are a ``color``, what is written of it (``description``, ``choices``:
        :attr:`BESIDE`), for one no key goes on, whether the channel box shows it
        (``keying``: :attr:`KEYING`), and ``locked`` for one no one may set; of one of the node's own
        type that alone. Only what is said."""
        row = node.added.get(name)
        if row is None:
            return {"locked": True} if node.flags.get(name, {}).get("lock") else {}
        said = dict(row[6]) if len(row) > 6 and row[6] else {}
        kids = [node.added[kid] for kid in self.children_of(node, name) if kid in node.added]
        if kids:
            said.update(kids[0][6] if len(kids[0]) > 6 and kids[0][6] else {}, **({"label": said["label"]} if "label" in said else {}))
            if any(kid[4] for kid in kids):
                said["default"] = [float(kid[4] or 0.0) for kid in kids]
        elif row[4]:
            said["default"] = row[4]
        if row[1] == "enum":
            said = {word: said[word] for word in ("label", "default") if word in said}
            said["items"] = sorted((int(number), word) for number, word in (row[5] or {}).items())
        elif row[1] == "Boolean":
            said = {word: said[word] for word in ("label", "default") if word in said}
        said.update(self.beside(node, name))
        if not str(row[1]).startswith("t:"):
            plug = next(iter(self.children_of(node, name)), name)
            flags = {**node.flags.get(name, {}), **node.flags.get(plug, {})}
            if not flags.get("keyable", "k" in node.added.get(plug, row)[2]):
                said["keying"] = self.KEYING[0 if flags.get("channelBox") else 1]
        if node.flags.get(name, {}).get("lock"):
            said["locked"] = True
        return said

    def beside(self, node: MaNode, name: str) -> Dict[str, str]:
        """What the texts beside the attribute *name* of *node* say of it, by the words of
        :attr:`BESIDE`: of its choices only where it has some, a row of five each. Whatever else
        is so called is an attribute of its own."""
        out = {word: str(node.values.get(f"{name}{end}") or "") for word, end in self.BESIDE.items() if (node.added.get(f"{name}{end}") or ("", ""))[1] == "t:String"}
        if "choices" in out:
            try:
                rows = json.loads(out["choices"])
            except ValueError:
                rows = None
            if (node.added.get(name) or ("", ""))[1] != "enum" or not isinstance(rows, list) or not all(isinstance(row, list) and len(row) == 5 for row in rows):
                del out["choices"]
        return out

    #: What ends the name of a text about another attribute of its node, as Maya keeps none of
    #: its own: what a person wrote of it, and what another app says of its choices beyond
    #: their words, in that app's own form.
    BESIDE = {"description": "_description", "choices": "_choices"}
    #: How Maya lists an attribute it keeps no keys on: shown in the channel box, or not.
    KEYING = ("shown", "hidden")

    @staticmethod
    def choice(word: Any) -> str:
        """*word* as a choice of Maya's may be called: ``:`` and ``=`` set its choices apart."""
        return re.sub("[:=]", " ", str(word))

    @classmethod
    def _about(cls, about: Mapping[str, Any]) -> Tuple[str, str]:
        """``(the flags that name an attribute, those that bound it)`` as ``addAttr`` says
        *about* (:meth:`about`)."""
        bounds = "".join(
            f" {flag} {cls.word(float(about[word]))}"
            for word, flag in (("default", "-dv"), ("min", "-min"), ("max", "-max"), ("soft_min", "-smn"), ("soft_max", "-smx"))
            if isinstance(about.get(word), (int, float))
        )
        label = str(about.get("label") or "")
        return f" -nn {cls.quoted(label)}" if label else "", bounds

    def give(self, node: MaNode, name: str, value: Any, about: Optional[Mapping[str, Any]] = None) -> None:
        """Set the attribute *name* a person, or a tool, gave *node* to a number, a string,
        three numbers, or a row of any other count (:meth:`give_array`); one it has not is
        added, as what is said *about* it has it (:meth:`about`).

        Raises:
            ValueError: It has one, of another kind, or a number is none a file can state.
        """
        text, three = isinstance(value, str), isinstance(value, (list, tuple))
        if not text and not all(map(math.isfinite, value if three else (value,))):
            raise ValueError(f"{value} is no number a file can state")
        switched = three and not (about or {}).get("color") and all(isinstance(v, int) for v in value)  # or whole
        if three and (len(value) != 3 or switched and self.lacks(node, name)):
            self.give_array(node, name, value)
            return
        row, flags = None if self.lacks(node, name) else self.row(node, name), ""
        if row is None and self._trial is not None:
            self._trial[node, name] = value if three else (value,)  # heard, and not added
            return
        declared = row or self.types.rows(node.type).get(name)
        if declared is not None and declared[1] == "enum" and text:  # a choice by its word, as a reader gives one
            fields = declared[5] if len(declared) > 5 and declared[5] else {}
            index = next((int(key) for key, word in fields.items() if word == value), None)
            if index is None:
                raise ValueError(f"{value!r} is none of its choices ({', '.join(fields.values())})")
            if row is None:  # Arnold's
                choices = ":".join(f"{word}={key}" for key, word in sorted(fields.items(), key=lambda field: int(field[0])))
                self.say(node, f'addAttr -ci true -k true -sn "{declared[0]}" -ln "{name}" -at "enum" -en "{choices}"')
            self.put(node, name, index)
            return
        if row is None:
            short = (self.types.rows(node.type).get(name) or (name,))[0]
            about = about or {}
            label, bounds = self._about(about)
            keying = "" if text else about.get("keying")
            added = "addAttr -ci true" if keying else "addAttr -ci true -k true"
            said, flags = f'{added} -sn "{short}" -ln "{name}"{label}', "" if keying else "-k on"
            if keying == self.KEYING[0] and not three:
                flags = "-cb on"
            if text:
                self.say(node, f'{said} -dt "string"')
            elif three:
                color = bool(about.get("color"))
                slots, whole, one = ("RGB", ' -uac -at "float3"', "float") if color else (self.SLOTS, ' -at "double3"', "double")
                rests = about.get("default") or (0.0, 0.0, 0.0)
                self.say(node, f"{said}{whole} -nc 3")
                for x, rest in zip(slots, rests):
                    begins = f" -dv {self.word(float(rest))}" if rest else ""
                    self.say(node, f'{added} -sn "{name}{x}" -ln "{name}{x}"{begins}{bounds} -at "{one}" -p "{name}"')
                if keying == self.KEYING[0]:  # each is shown by itself
                    self.say(node, *(f'setAttr -cb on ".{name}{x}"' for x in slots))
            elif about.get("items") and not isinstance(value, float):
                choices = ":".join(f"{self.choice(word)}={int(number)}" for number, word in about["items"])
                rest = f" -dv {int(about['default'])}" if about.get("default") else ""
                self.say(node, f'{said}{rest} -en {self.quoted(choices)} -at "enum"')
            else:
                kind = "bool" if isinstance(value, bool) else "double" if isinstance(value, float) else "long"
                self.say(node, f'{said}{bounds} -at "{kind}"')
        elif text != (row[1] == "t:String") or three != (len(self.children_of(node, name)) == 3):
            raise ValueError(f"it is a {str(row[1]).split(':')[-1]} here")
        if text:
            self.put(node, name, value, kind="string", flags=flags)
        elif three:
            self.put(node, name, *map(float, value), kind="double3", flags=flags)
        else:
            self.put(node, name, value if isinstance(value, float) else int(value), flags=flags)
        for word, end in self.BESIDE.items():
            if (about or {}).get(word):
                self.give(node, f"{name}{end}", str(about[word]))

    def give_color(self, node: MaNode, name: str) -> None:
        """Add the color *name* to *node* where it has none: one a shader is wired into."""
        if self.lacks(node, name):
            said = f'addAttr -ci true -sn "{name}" -ln "{name}"'
            self.say(node, f'{said} -uac -at "float3" -nc 3', *(f'addAttr -ci true -sn "{name}{x}" -ln "{name}{x}" -at "float" -p "{name}"' for x in "RGB"))

    def give_array(self, node: MaNode, name: str, values: Sequence[float]) -> None:
        """Set the attribute *name* a person, or a tool, gave *node* to a row of numbers, one
        of its points each; one it has not is added (:meth:`array_of` reads it). Whole
        numbers alone are kept so, and so are switches: of those Maya has no array, so
        each is a part from the start (:meth:`give_row`)."""
        whole = bool(values) and all(isinstance(value, int) for value in values)
        kind = "Int32Array" if whole else "doubleArray"
        if (self.row(node, name) or ("", ""))[1] == self.ROW:
            for part, value in zip(self.children_of(node, name), values):
                self.put(node, part, value)
            return
        if self.lacks(node, name):
            if whole and all(isinstance(value, bool) for value in values) and self.give_row(node, name, values):
                return
            self.say(node, f'addAttr -ci true -sn "{name}" -ln "{name}" -dt "{kind}"')
        self.put(node, name, len(values), *map(int if whole else float, values), kind=kind)

    @classmethod
    def parts_of(cls, name: str, count: int, color: bool = False) -> List[str]:
        """What the parts of the attribute *name*, one property of *count* numbers, are called."""
        return [f"{name}{part}" for part in (("RGB" if color else cls.SLOTS) if count == 3 else range(count))]

    def part_of(self, node: MaNode, channel: str) -> str:
        """The plug of *node* that *channel* names: an attribute, or a part of a vector or a
        row by its place in it (``tint[1]``), which can be keyed from here on (:meth:`give_row`);
        ``""`` where the node has none such."""
        attr, _, at = channel.partition("[")
        if not at:
            return attr if self.row(node, attr) is not None else ""
        self.give_row(node, attr)
        return dict(enumerate(self.children_of(node, attr))).get(int(at[:-1]), "")

    def give_row(self, node: MaNode, name: str, values: Sequence[float] = ()) -> bool:
        """Restate the row of numbers *name* of *node* (:meth:`give_array`) as one whose parts
        can be keyed and driven (:attr:`ROW`), each at what it holds; or add it so, holding
        *values*. ``False``, and nothing is changed, where it is no such row or the node has
        another attribute by a part's name."""
        held = values or (self.array_of(node, name) if name in node.added else None)
        parts = self.parts_of(name, len(held or ()))
        if not held or any(self.long(node, part) for part in parts):
            return False
        kind = next((said for said, one in (("bool", bool), ("long", int)) if all(isinstance(value, one) for value in held)), "double")
        if not values:
            self.forget(node, name)
        added = "addAttr -ci true -k true"
        self.say(
            node, f'{added} -sn "{name}" -ln "{name}" -at "compound" -nc {len(held)}',
            *(f'{added} -sn "{part}" -ln "{part}" -at "{kind}" -p "{name}"' for part in parts),
        )  # fmt: skip
        for part, value in zip(parts, held):
            self.put(node, part, value, flags="-k on")
        node.added[name][1] = self.ROW
        return True

    @staticmethod
    def array_of(node: MaNode, name: str) -> Optional[List[float]]:
        """The row of numbers the file states for *node*'s attribute *name*, or ``None``."""
        held = node.values.get(name)
        kinds = {"doubleArray": float, "Int32Array": int}
        if not (isinstance(held, tuple) and len(held) == 2 and held[0] in kinds):
            return None
        return [kinds[held[0]](word) for word in held[1][1:]]

    def link(self, node: MaNode, name: str, to: Mapping[int, MaNode], many: bool = False) -> None:
        """Link *node* to the nodes *to* by the attribute *name* of the kind ``message``,
        which each one's ``message`` is wired into: ``{0: the node}``, or ``{place: a node}``
        of a link that takes *many*. One it has not is added; what it linked before, it no
        longer does.

        Raises:
            ValueError: It has the attribute, of another kind or for another count; or more
                than one node is given to a link that takes one.
        """
        row = self.row(node, name)
        if row is None:
            self.say(node, f'addAttr -s false -ci true{" -m" if many else ""} -sn "{name}" -ln "{name}" -at "message"')
        elif row[1] != "message":
            raise ValueError(f"it is a {str(row[1]).split(':')[-1]} here")
        elif many != ("a" in row[2]):
            raise ValueError(f"it takes {'one' if many else 'many'} here")
        if not many and set(to) - {0}:
            raise ValueError("a link that takes one is given one")
        self.unwire([(node, plug) for plug in node.sources if plug.partition("[")[0] == name])
        for place in sorted(to):
            self.wire(to[place], "msg", node, f"{name}[{place}]" if many else name)

    #: How far, a share of it, what single precision holds of a number may be from it, in whatever unit it
    #: was held: half a step. Wider, one number in eight that nobody typed was taken for one that was.
    SINGLE = 2.0**-24

    @classmethod
    def typed(cls, value: float) -> float:
        """*value* as a person types it, where an app of single precision held it: the number of
        six digits, all such an app is sure of, that it is (:attr:`SINGLE`; 2.9 for 2.9000000283),
        else *value*."""
        plain = float(f"{value:.6g}")
        return plain if abs(plain - value) <= cls.SINGLE * abs(value) else float(value)

    def number(self, value: Any) -> Any:
        """*value* as this file is told it: as it was typed (:meth:`typed`) where what tells it is an app
        of single precision (:attr:`single`)."""
        return self.typed(value) if self.single and isinstance(value, float) and value % 1.0 else value

    def _numbers(self, node: MaNode, plug: str, numbers: Sequence[Any]) -> List[Any]:
        """*numbers* as this file is told them of *node*'s *plug* (:meth:`number`), those Maya itself starts it
        at to their last digit: at 1.41732, and not at its 1.4173200000000001, a camera is at no default."""
        said = [self.number(value) for value in numbers]
        if said != list(numbers):
            own = (self.row(node, self.long(node, plug) or plug) or (None,) * 5)[4]
            own = own if isinstance(own, (list, tuple)) else [own] * len(said)
            said = [value if value == made else told for value, made, told in zip(numbers, own, said)] if len(own) == len(said) else said
        return said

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
    #: The start of a statement of a run, its plug before and after the elements it is of.
    RUN_OF = re.compile(r'\s*setAttr[^"]*"\.([^"]+?)\[\d+(?::\d+)?\]([^"\[\]]*)"')

    def run(self, node: MaNode, plug: str, words: Sequence[str], width: int = 1, kind: str = "", sized: bool = True) -> None:
        """State a whole array of *node*: *words* are its elements in order, *width* each.
        *plug* names it as a file does, with ``[]`` where the elements go (``vt[]``,
        ``wl[].w``). Nothing of it is read back but as a run (:attr:`MaNode.bulk`). One
        stated already is stated anew in its place: Maya takes no point of a mesh past its
        faces."""
        head, _bracket, tail = plug.partition("[]")
        count, step = len(words) // width, max(self.RUN // width, 1)
        name = self.canon(node, f"{head}[0]{tail}")
        if name is None:
            raise ValueError(f"a {node.type} has no {plug}")
        self.touch(node)
        held = node.bulk.setdefault("[*]".join(name.rsplit("[0]", 1)), [])
        past = self._unrun(node, name) if held else []
        held.clear()
        for first in range(0, count, step):
            last = min(first + step, count) - 1
            part = words[first * width : (last + 1) * width]
            held.append((first, last, part))
            where = f"[{first}:{last}]" if last > first else f"[{first}]"
            size = f" -s {count}" if sized and not first else ""
            node.text.append(f'\tsetAttr{size} ".{head}{where}{tail}"{kind and f" -type {self.quoted(kind)}"}')
            node.text += ["\n\t\t" + " ".join(part[i : i + self.LINE]) for i in range(0, len(part), self.LINE)]
            node.text.append(";\n")
        node.text += past

    def _unrun(self, node: MaNode, name: str) -> List[str]:
        """Take back what is stated of the runs of *node* whose first element is *name*, and
        what is stated past the first of them, which is returned."""
        text, node.text, kept, within = node.text, [], None, False
        for part in text:
            if not within:
                said = self.RUN_OF.match(part)
                within = said is not None and self.canon(node, f"{said[1]}[0]{said[2]}") == name
                kept = [] if within and kept is None else kept
                if not within:
                    (node.text if kept is None else kept).append(part)
            within = within and not part.endswith(";\n")
        return kept or []

    def wire(self, source: MaNode, out: str, target: MaNode, into: str, words: str = "", way: Sequence[int] = (), to: Sequence[int] = ()) -> None:
        """Connect two plugs, each named as a file names it. A list's next free place is
        *into* it with ``-na`` where its places do not count (a set's members), and is
        ``name[#]`` where they do: Maya refuses the flag there, so the wire names its number.

        Parameters:
            words: The flags of the ``connectAttr`` (``-na``: the array's next free place).
            way: The way down to *source*, which of its instances it is.
            to: The way down to *target*.

        Raises:
            ValueError: A node has no such plug.
        """
        if into.endswith("[#]"):
            into = f"{into[:-3]}[{self._free.get((target.id, self.canon(target, into[:-3])), 0)}]"
        wire = MaWire(tuple(way) or (source.id,), out, tuple(to) or (target.id,), into, f" {words}" if words else "")
        if not self.join(wire):
            raise ValueError(f"{source.type}.{out} to {target.type}.{into}: no such plug")

    #: The plugs a node has one of for each way down to it, named without a number for the way.
    OF_ITS_WAY = frozenset(("worldMatrix", "worldInverseMatrix", "parentMatrix", "parentInverseMatrix"))

    def join(self, wire: MaWire) -> bool:
        """Make *wire*; whether both its ends are there."""
        ends = []
        for way, attr in ((wire.source, wire.out), (wire.target, wire.into)):
            node = self.nodes[way[-1]]
            plug = self.canon(node, attr)
            if plug is None and (node.type not in self.types or not self.valued):
                plug = attr  # a plug-in's node this table has not: wired under the name the file gives
            if not plug:
                return False
            if way is wire.source and attr is wire.out and plug in self.OF_ITS_WAY:  # an instance's: of the way it is named by
                ways = self.chains(node.id)
                if len(ways) > 1 and list(way) in ways:
                    plug = f"{plug}[{ways.index(list(way))}]"
            ends.append((node.id, plug))
        source, target = ends
        if wire.words and re.search(r"-(na|nextAvailable)\b", wire.words):
            target = (target[0], f"{target[1]}[{self._free.get(target, 0)}]")
        array, _bracket, index = target[1].rstrip("]").rpartition("[")
        if array and index.isdigit():
            self._free[target[0], array] = max(self._free.get((target[0], array), 0), int(index) + 1)
        self.connect(source, target)
        self._wired += 1
        self._stand(self._wired, wire, source, target)
        return True

    def hang(self, node: MaNode, above: Optional[MaNode], way: Optional[Sequence[int]] = None) -> None:
        """Hang *node* under *above* (``None``: at the root) too, an instance; given the *way*
        down to it, in place of where that has it. It stays as it is stated."""
        self.touch(node)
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

    def slip(self, node: MaNode, was: MaNode, made: MaNode) -> None:
        """Have *node*, which hangs under *was*, hang under *made* instead, one of the two right under
        the other: at the place *was* has among its parents, by which its plugs that are one for each
        way down are numbered, and with each wire that names a way down to it named by the new one."""
        self.touch(node)
        node.parents[node.parents.index(was.id)] = made.id
        self.nodes[was.id].children.remove(node.id)
        made.children.append(node.id)
        self._moved(node.id)

        def way(old: Tuple[int, ...]) -> Tuple[int, ...]:
            if len(old) < 2 or old[-2:] != (was.id, node.id):
                return old
            return (*old[:-1], made.id, node.id) if made.parents == [was.id] else (*old[:-2], node.id)

        for place in self._meeting((node.id,)):
            wire, (source, target) = self._wires[place], self._ends[place]
            named = wire._replace(source=way(wire.source), target=way(wire.target))
            if named != wire:
                self._cut(place)
                self._stand(place, named, source, target)
        self._wires = dict(sorted(self._wires.items()))

    def _moved(self, uid: int) -> None:
        """Forget the ways down to the node *uid* and to what hangs under it."""
        self._tails.clear()
        under = [uid]
        while under:
            uid = under.pop()
            self._ways.pop(uid, None)
            under += self.nodes[uid].children

    def hand(self, node: MaNode, name: str, to: MaNode, called: str, label: str = "", share: bool = False) -> None:
        """Have the node *to* hold as *called* (its nice name *label*) what *node* holds as its attribute
        *name*: what the file says of it, what sets it and what reads it. One *to* has not is added, as
        it is declared of *node*, which holds it no more; with *share* both do, and what reads it stays.
        What *to* has by that name already is this from then on (:meth:`handed`)."""
        names = self.handed(node, name, to, called)
        for was, now in names.items():
            if self.lacks(to, now):
                row = self.row(node, was)
                self.say(to, self._declared(row, now, names.get(row[3]), label if was == name else ""))
        for was, now in names.items():  # once a vector has its parts
            says = re.compile(rf'(\s*setAttr\b[^"]*"\.)(?:{was}|{re.escape(self.row(node, was)[0])})(?=["\[.])')
            for statement in [statement for statement in node.text if says.match(statement)]:
                self.say(to, says.sub(rf"\g<1>{now}", statement).strip().rstrip(";"))
        for plug, end in [(plug, end) for plug, end in node.sources.items() if self._begins(plug) in names]:
            self.unwire([] if share else [(node, plug)])
            self.wire(self.nodes[end[0]], end[1], to, names[self._begins(plug)] + plug[len(self._begins(plug)) :])
        for plug, ends in [(plug, list(ends)) for plug, ends in node.outs.items() if self._begins(plug) in names and not share]:
            for uid, into in ends:
                self.unwire([(self.nodes[uid], into)])
                self.wire(to, names[self._begins(plug)] + plug[len(self._begins(plug)) :], self.nodes[uid], into)
        for was in () if share else names:
            self._unsay(node, was)

    def handed(self, node: MaNode, name: str, to: MaNode, called: str) -> Dict[str, str]:
        """``{an attribute of *node*: what *to* has it as}`` once *to* holds its *name* as *called*
        (:meth:`hand`): that, the texts about it, its parts."""
        kids, theirs = self.children_of(node, name), None if self.lacks(to, called) else self.types.children(to.type).get(called)
        names = {name: called, **{f"{name}{end}": f"{called}{end}" for end in self.BESIDE.values() if f"{name}{end}" in node.added}}
        return {**names, **dict(zip(kids, theirs or [f"{called}{kid[len(name) :] if kid.startswith(name) else at}" for at, kid in enumerate(kids)]))}

    @staticmethod
    def _begins(plug: str) -> str:
        """The attribute a canonical *plug* begins with, its index off."""
        return plug.split(".", 1)[0].split("[", 1)[0]

    def _declared(self, row: Sequence[Any], name: str, above: Optional[str], label: str) -> str:
        """The statement that adds an attribute called *name*, one of those of *above*, as *row* declares it."""
        kind, (fields, about) = str(row[1]), [*row[5:7], None, None][:2]
        about = {**(about or {}), "label": label}
        if row[4] and not isinstance(row[4], (list, tuple, str)):
            about["default"] = row[4]
        if kind == "angle":  # Maya writes these as it holds them
            about = {word: math.radians(value) if isinstance(value, (int, float)) and word != "color" else value for word, value in about.items()}
        said, bounds = self._about(about)
        made = f'-dt "{kind[2:].lower() if kind == "t:String" else kind[2:]}"' if kind.startswith("t:") else f'-at "{next(word for word, held in _Reader.KIND.items() if held == kind)}"'
        if kind == "enum":
            made += " -en " + self.quoted(":".join(f"{word}={number}" for number, word in sorted((fields or {}).items(), key=lambda field: int(field[0]))))
        kids = f" -nc {kind[0]}" if kind[:1].isdigit() else ""
        flags = "".join(f" {flag} true" if flag != "-m" else " -m" for letter, flag in (("k", "-k"), ("a", "-m"), ("h", "-h")) if letter in row[2])
        color = " -uac" if about.get("color") else ""
        return f'addAttr -ci true{flags} -sn "{name}" -ln "{name}"{said}{bounds}{color} {made}{kids}' + (f' -p "{above}"' if above else "")

    def forget(self, node: MaNode, name: str) -> None:
        """Take the attribute *name* something gave *node* off it."""
        attr = self.long(node, name)
        if attr in node.added:
            self._unsay(node, attr)

    def _unsay(self, node: MaNode, attr: str) -> None:
        """Take what is said of *node*'s attribute *attr* off it, and that itself where something gave it."""
        self.touch(node)
        short = self.row(node, attr)[0]

        def of(plug: str) -> bool:
            return plug.split(".", 1)[0].split("[", 1)[0] == attr

        for place in self._meeting((node.id,)):
            if any(uid == node.id and of(plug) for uid, plug in self._ends[place]):
                self._sever(place)
        for held in (node.values, node.flags, node.sizes, node.bulk):
            for plug in [plug for plug in held if of(plug)]:
                del held[plug]
        node.added.pop(attr, None)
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
        "doubleAngle": "angle", "floatAngle": "angle", "doubleLinear": "distance", "floatLinear": "distance",
        "double3": "3Double", "float3": "3Float", "long3": "3Int", "short3": "3Short",
        "double2": "2Double", "float2": "2Float", "long2": "2Int", "short2": "2Short", "reflectance": "3Float", "spectrum": "3Float",
        "enum": "enum", "message": "message", "compound": "compound", "matrix": "matrix", "fltMatrix": "matrix", "time": "time",
    }  # fmt: skip

    def __init__(self, scene: MaText, prefix: str, path: str):
        self.scene, self.path, self.prefix = scene, path, prefix
        self.at: Optional[MaNode] = None
        #: Whether the node last named is read: one of a type a part of a file leaves out
        #: (``MaText.load``'s *only*) is not, nor any statement of it.
        self.kept = True
        self.edits = MaEdits(self)

    #: What a file states after its wires, of nodes it names: light links, and metadata with the structures it is of.
    CLOSING = frozenset(("relationship", "dataStructure", "applyMetadata"))

    def keep(self, verb: str, statement: str) -> None:
        """Hold *statement* with what it is of, so it can be written again as it stands."""
        if self.at is not None and (verb in ("setAttr", "addAttr", "lockNode") or verb == "instanceable" and not self.scene.valued):
            self.at.text.append(statement)
        elif verb == "requires" and statement not in self.scene.head:
            self.scene.head.append(statement)
        elif verb in self.CLOSING and not self.scene.valued:
            self.scene.closing.append(statement)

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
        self.kept = self.scene._only is None or rest[0][0] in self.scene._only
        if not self.kept:
            self.at = None
            return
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
            self.kept = self.at is not None
            if self.at is not None:
                self.at.units = self.scene.units

    def do_lockNode(self, tokens) -> None:
        held, rest = self.flags(tokens, {"-l": 1, "-lock": 1, "-lu": 1, "-lockUnpublished": 1})
        node = self.one(rest[0][0]) if rest else self.at
        if node is not None:  # Maya writes the flag as a number (``lockNode -l 1``)
            node.locked = bool(self._number(held.get("-l", held.get("-lock", "on"))))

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
        # As the table keeps them, in centimeters and degrees: Maya writes them as it holds them,
        # whatever the file is stated in, an angle's in radians.
        number = (lambda said: math.degrees(float(said))) if kind == "angle" else float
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
        row = [of("-sn", "-shortName") or name, kind, flags, of("-p", "-parent"), number(default) if default is not None else (0.0 if kind not in ("compound",) and not str(kind).startswith("t:") else None)]
        if row[3]:
            row[3] = self.scene.long(self.at, row[3]) or row[3]
        ends = (("min", "-min", "-minValue"), ("max", "-max", "-maxValue"), ("soft_min", "-smn", "-softMinValue"), ("soft_max", "-smx", "-softMaxValue"))
        limits: Dict[str, Any] = {word: number(of(*named)) for word, *named in ends if of(*named) is not None}
        if of("-nn", "-niceName"):
            limits["label"] = of("-nn", "-niceName")
        if of("-uac", "-usedAsColor"):
            limits["color"] = True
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
        path, _dot, named = text.partition(".")
        node = self.one(path) if path else self.at
        plug = self.scene.canon(node, named) if node is not None else None
        if plug is None:
            self._astray("setAttr", text, node)
            return
        steps = MaText.STEP.findall(named)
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
            return MaText.real(text)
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
            return [MaText.real(v) for v in words[:16]]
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
            # Maya refuses the whole wire where the word of a lock is quoted.
            said = {flag: MaText.quoted(value) if flag in ("-rd", "-referenceDest") else value for flag, value in held.items() if value is not True}
            words = "".join(f" {flag} {said[flag]}" if flag in said else f" {flag}" for flag in held)
            if self.scene.join(MaWire(*source, *target, words)):
                return
        for (text, _quoted), end in zip(rest, (source, target)):
            node = self.scene.nodes[end[0][-1]] if end else None
            if node is None or self.scene.canon(node, end[1]) is None:
                self._astray("connectAttr", text, node)

    def _astray(self, verb: str, plug: str, node: Optional[MaNode]) -> None:
        """Note that *verb* names a *plug* its *node*, or none that is read, has (:attr:`MaText.astray`): not of a node
        every scene has, nor of a type only a plug-in declares."""
        path, _dot, attr = plug.partition(".")
        if node is None and path and not path.startswith(":") or node is not None and not node.default and node.type in self.scene.types:
            self.scene.astray.setdefault(f"{self.named(path) if path else node.name}.{attr}", verb)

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
        stated = rest[-1][0]  # after its flags, of which ``-shd "displayLayers"`` may come more than once
        path = self.file(stated)
        if path is None:
            self.scene.missing.append(stated)
            return
        space, before = (held.get("-ns") or held.get("-namespace") or "").strip(":"), held.get("-rpr")
        units, held = self.scene.units, set(self.scene.roots)
        try:
            self.scene.read(path, self.prefix + (f"{space}:" if space else f"{before}_" if before and before != ":" else ""))
        finally:
            self.scene.units = units  # the other file's numbers are in its own
            self.edits.brought[node] = [uid for uid in self.scene.roots if uid not in held]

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

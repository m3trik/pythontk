# !/usr/bin/python
# coding=utf-8
"""Some objects of a ``.ma`` as a file of their own, with all they are worked out from."""

import os
import re
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Set

from pythontk.file_utils.ma_file.ma_text import MaNode, MaText, MaWire


class MaCut:
    """A ``.ma`` read once, any of whose objects are cut out as a small file to import.

    With an object comes what it is worked out from: its shapes and their history, its keys,
    its shaders and textures, what drives it, and each object read on the way, under its own
    parents. What only orders it (a set, a display layer, an asset) stays behind, and so does
    what the file says of its scene: its settings, its views, its scripts, the plug-ins that
    nothing cut out is of. Every statement is
    written as it stands: a mesh costs its lines, never its numbers.

    Attributes:
        scene: What the file holds, how it is hung and wired (``MaText.load``, no values).

    Example:
        >>> MaCut("O:/rig.ma").write(["|rig|hip"], "O:/hip.ma")
    """

    #: What stays behind though an object reads it: what orders a scene, and what runs in one.
    BEHIND = frozenset(
        (
            "container", "dagContainer", "displayLayer", "displayLayerManager", "poseInterpolatorManager",
            "renderLayer", "renderLayerManager", "script", "shapeEditorManager",
        )
    )  # fmt: skip
    #: The attribute a ``setAttr`` of a node's own is of.
    _PLUG = re.compile(r'\s*setAttr [^"]*"\.(\w+)')
    #: What lists others in the plugs of an array, and is not made of them.
    LISTS = frozenset(("animLayer", "dagPose"))
    #: The plugs a set lists its members in.
    MEMBERS = frozenset(("dagSetMembers", "dnSetMembers", "groupNodes"))

    def __init__(self, path: str):
        """
        Parameters:
            path: A file that is all of its scene (:meth:`alone`).

        Raises:
            ValueError: The file ends halfway.
        """
        if not self._ended(path):
            raise ValueError(f"{os.path.basename(path)} ends halfway")
        self.scene = MaText.load(path, values=False)
        assets = [node for node in self.scene.nodes.values() if node.type == "hyperLayout" and not node.default]
        for uid in {uid for layout in assets for uid, _plug in layout.sources.values()}:
            member = self.scene.nodes[uid]  # locked by its asset, which stays behind
            member.text = [said for said in member.text if not said.lstrip().startswith("lockNode")]

    @staticmethod
    def alone(path: str) -> bool:
        """Whether the ``.ma`` at *path* is all of its scene: it references no other file,
        which Maya states before the first node."""
        with open(path, encoding=MaText.codec(path), errors="surrogateescape") as fh:
            for statement in MaText.statements(fh):
                verb = statement.split(None, 1)[0]
                if verb in ("file", "createNode"):
                    return verb == "createNode"
        return True

    @staticmethod
    def _ended(path: str) -> bool:
        """Whether the last line of the file at *path* ends a statement, or is a comment."""
        with open(path, "rb") as fh:
            fh.seek(max(os.path.getsize(path) - 65536, 0))
            last = fh.read().rstrip().rpartition(b"\n")[2]
        return last.startswith(b"//") or last.endswith(b";")

    def write(
        self, paths: Iterable[str], out: str, below: bool = False, said: Optional[Callable[[MaNode], List[str]]] = None
    ) -> str:
        """Write the objects at *paths* to the ``.ma`` at *out*, and return it.

        Parameters:
            paths: Each by its full path, as the file names it.
            out: The file to write.
            below: With all that hangs under them; else with their shapes alone.
            said: The statements to write of a node, where they are to differ from its own
                (``MaNode.text``): a path in them is read from the folder of *out*.

        Raises:
            ValueError: The file has no object at one of *paths*.
        """
        scene, held = self.scene, self._held(paths, below)
        part = MaText.new(**scene.units)
        part.valued = False
        part.file_info = dict(scene.file_info)  # Maya reads an old file's colors by it, and imports none
        for node in part.nodes.values():  # each its scene's own: nothing is said of one
            node.text.clear()
        part.head = self._requires(held)
        made: Dict[int, MaNode] = {}
        for uid, node in scene.nodes.items():  # as the file has them: each after its first parent
            if uid not in held:
                continue
            above = made[node.parents[0]] if node.parents else None
            made[uid] = one = part.make(node.type, node.name, above)
            if one.name != node.name:
                part.rename(one, node.name)
            one.uuid, one.text, one.units = node.uuid, said(node) if said else node.text, node.units
        for uid in made:
            for above in scene.nodes[uid].parents[1:]:
                part.hang(made[uid], made[above])
        for wire in scene.wires:
            if self._joins(wire, held):
                (source, way), (target, to) = (
                    (made[ids[-1]], [made[uid].id for uid in ids]) if ids[-1] in made else (part.find(scene.nodes[ids[-1]].name)[0], ())
                    for ids in (wire.source, wire.target)
                )
                part.wire(source, wire.out, target, wire.into, wire.words.strip(), way, to)
        part.closing = self._closing(held)
        return part.write(out)

    def _joins(self, wire: MaWire, held: Set[int]) -> bool:
        """Whether *wire* is of the nodes *held*: between two, out of a node every scene has,
        or into the next free place of a list of one's; what else one is given is a value."""
        source, target = (self.scene.nodes[way[-1]] for way in (wire.source, wire.target))
        if target.id not in held:
            return source.id in held and target.default and not {"-na", "-nextAvailable"}.isdisjoint(wire.words.split())
        return source.id in held or source.default

    def _closing(self, held: Set[int]) -> List[str]:
        """What the file states last of the nodes *held*: each light link between two of them
        (every scene links what it holds to the set of all lights), and the metadata on one,
        after the structures it is of."""
        kept, structures = [], []
        for said in self.scene.closing:
            words = [word for word, _quoted in MaText.tokens(said)]
            if words[0] == "dataStructure":
                structures.append(said)
                continue
            ends = [self.scene.find(plug.partition(".")[0]) for plug in (words[3:5] if words[0] == "relationship" else words[-1:])]
            if all(found and found[0].id in held for found in ends):
                kept.append(said)
        metadata = "".join(said for said in kept if said.startswith("applyMetadata"))
        named = ((re.search(r'"name=([^:"]+)', said), said) for said in structures if metadata)
        return [said for name, said in named if not name or name.group(1) in metadata] + kept

    def _requires(self, held: Set[int]) -> List[str]:
        """The file's words for the plug-ins the nodes *held* are of: Maya notes in a scene
        each one that a file it imports names. One stays that names a type or data of theirs.
        Which gave an attribute that nothing declares is not known: then all stay."""
        nodes = [self.scene.nodes[uid] for uid in held]
        types = {node.type for node in nodes}
        stated = {said: re.findall(r'-(nodeType|nt|dataType|dt) "([^"]+)"', said) for said in self.scene.head}
        claimed = {name for names in stated.values() for flag, name in names if flag[0] == "n"}
        givers = {by[0] for by in map(self.scene.types.plugin, types) if by}
        odd = any(kind not in self.scene.types and kind not in claimed for kind in types)
        wired: Dict[int, List[str]] = {}
        for wire in self.scene.wires if len(stated) > 1 else ():
            if self._joins(wire, held):
                for way, plug in ((wire.source, wire.out), (wire.target, wire.into)):
                    wired.setdefault(way[-1], []).append(plug)
        for node in nodes if len(stated) > 1 else ():
            for attr in self._strange(node, wired.get(node.id, ())):
                if attr.startswith("ai"):
                    givers.add("mtoa")
                else:
                    odd = True

        def needed(said: str) -> bool:
            names = stated[said]
            if odd or re.match(r'requires\s+maya\s', said) or any(f'"{giver}"' in said for giver in givers):
                return True
            return any(
                name in types if flag[0] == "n" else any(f'"{name}"' in line for node in nodes for line in node.text) for flag, name in names
            )

        return [said for said in self.scene.head if needed(said)]

    def _strange(self, node: MaNode, wired: Iterable[str]) -> Iterator[str]:
        """The attributes a plug-in gave *node*, one of Maya's own, of those it has a value
        for and those *wired*."""
        if node.type not in self.scene.types or self.scene.types.plugin(node.type):
            return
        stated = [name.group(1) for name in map(self._PLUG.match, node.text) if name]
        for name in dict.fromkeys([*stated, *(re.split(r"[.\[]", plug)[0] for plug in wired)]):
            if self.scene.lacks(node, self.scene.long(node, name) or name):
                yield name

    def _held(self, paths: Iterable[str], below: bool) -> Set[int]:
        """The nodes that the objects at *paths* are, hang under and are worked out from."""
        scene, nodes = self.scene, self.scene.nodes
        held: Set[int] = set()
        going = []

        def take(uid: int) -> None:
            while uid not in held and not nodes[uid].default:
                held.add(uid)
                going.append(uid)
                for above in nodes[uid].parents[1:]:
                    take(above)
                if not nodes[uid].parents:
                    break
                uid = nodes[uid].parents[0]

        for path in paths:
            ways = scene.ways(path)
            if not ways:
                raise ValueError(f"the file has no {path}")
            under = [way[-1] for way in ways]
            while under:
                uid = under.pop()
                take(uid)
                under += [kid for kid in nodes[uid].children if below or not scene.is_a(nodes[kid], "transform")]
        poses = set()
        while going:
            node = nodes[going.pop()]
            for uid in [uid for plug, (uid, _out) in node.sources.items() if not self._lists(node, plug)] + (
                scene._read_by(node, "shadingEngine") if scene.is_a(node, "shape") else []
            ):
                if nodes[uid].type == "dagPose":
                    poses.add(uid)
                elif nodes[uid].type not in self.BEHIND:
                    take(uid)
        # A pose of some of its joints is none.
        whole = {pose for pose in poses if all(uid in held or uid == pose for uid, _plug in nodes[pose].sources.values())}
        return held | whole

    def _lists(self, node: MaNode, plug: str) -> bool:
        """Whether *plug* of *node* only lists what it is given."""
        name, array, _place = plug.partition("[")
        return bool(array) and (node.type in self.LISTS or name in self.MEMBERS and self.scene.is_a(node, "objectSet"))

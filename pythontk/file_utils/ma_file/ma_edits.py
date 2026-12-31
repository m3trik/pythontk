# !/usr/bin/python
# coding=utf-8
"""What a ``.ma`` changes of a file it references, made as Maya makes it."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_text import MaNode, _Reader

__all__ = ["MaEdits"]

logger = logging.getLogger(__name__)


class MaEdits:
    """The changes one file makes to those it references.

    Maya keeps them apart from what it reads: each ``reference`` node lists its own (a number
    for the verb, then what it names), a wire between a referenced node and one of the file's
    goes by a place that node holds for it (``placeHolderList``), and what the file hangs under
    a referenced node waits under a ``fosterParent``. Made, the scene is what Maya shows, and
    nothing of that is left in it.
    """

    #: ``{the verb's number: (the method that makes it, how many words it takes)}``; the
    #: words of 5 and 7 are counted as they are read.
    VERBS = {
        0: ("hang", 3), 1: ("add", 4), 2: ("set", 3), 3: ("part", 3), 4: ("delete", 3),
        5: ("wire", 0), 7: ("link", 0), 8: ("lock", 2), 9: ("unlock", 2),
    }  # fmt: skip
    #: An unlocked attribute is set after: text that states both reads only so.
    ORDER = {9: 1.5}
    HELD, NODES = "placeHolderList[", ("fosterParent", "reference")

    def __init__(self, reader: "_Reader"):
        self.reader, self.scene = reader, reader.scene
        self.stated: List[Tuple[int, List[str]]] = []
        self.nodes: List[int] = []  # what stands for the references here
        #: ``{a reference node's name: what its file has at the root}``.
        self.brought: Dict[str, List[int]] = {}

    def read(self, words: Sequence[Tuple[str, bool]]) -> None:
        """Take in the list one ``reference`` node holds: its own name, then, for each file
        read through it, that one's node, how many edits it has and those."""
        at = 1

        def take(count: int) -> List[str]:
            nonlocal at
            at += count
            return [text for text, _quoted in words[at - count : at]]

        while at < len(words):
            if words[at][1]:
                at += 2
                continue
            code = int(take(1)[0])
            if code not in self.VERBS:
                self._unread(f"reference edit {code}")
                return  # how long it is cannot be told
            count = self.VERBS[code][1]
            if code == 5:
                count = 6 if take(1) == ["0"] else 4
            said = take(count)
            if code == 7:  # ``"link" ":lightLinker1" 2 "a.message" "b.message" 0``
                said = take(2)
                for _ends in range(2):
                    said += take(int(take(1)[0]))
            self.stated.append((code, said))

    def make(self) -> None:
        """Make them all, and leave nothing that only stood for a reference."""
        self._group()
        for code, said in sorted(self.stated, key=lambda edit: self.ORDER.get(edit[0], edit[0])):
            getattr(self, self.VERBS[code][0])(*said)
        for uid in reversed(self.nodes):
            node = self.scene.nodes.get(uid)
            if node is not None and not node.children:
                self.scene.drop(uid)

    def _group(self) -> None:
        """Hang what a reference brought under the group it was made with (*Group*), which is
        wired to its node (``associatedNode``)."""
        for uid in self.nodes:
            node = self.scene.nodes[uid]
            above = node.sources.get("associatedNode[0]")
            for top in self.brought.get(node.name, ()) if above else ():
                held = self.scene.nodes.get(top)
                if held is not None and not held.parents and not held.shared:
                    self.scene.hang(held, self.scene.nodes[above[0]], [top])

    def _ways(self, path: str) -> List[List[int]]:
        """Each way down to what an edit names, which may leave out a reference's group."""
        return self.reader.ways(path) or self.reader.ways(path.lstrip("|"))

    def _one(self, path: str) -> Optional["MaNode"]:
        way = next(iter(self._ways(path)), None)
        return self.scene.nodes[way[-1]] if way else None

    def _unread(self, what: str) -> None:
        self.scene.unread[what] = self.scene.unread.get(what, 0) + 1

    def _lost(self, what: str) -> None:
        """Maya too leaves out an edit of what the file has no more."""
        logger.debug("%s: an edit of %s finds nothing to change", self.reader.path, what)

    def _say(self, path: str, statement: str) -> None:
        node = self._one(path)
        try:
            self.scene.say(node, statement) if node else self._lost(path)
        except ValueError:
            self._lost(f"{path}: {statement}")

    # -------------------------------------------------------------- the verbs
    def hang(self, path: str, above: str, flags: str) -> None:
        way, target = next(iter(self._ways(path)), None), self._one(above)
        if way is None or (target is None and above.strip("|")):
            return self._lost(path)
        node = self.scene.nodes[way[-1]]
        if target is None or target.id not in node.parents:
            self.scene.hang(node, target, None if "-add" in flags.split() else way)

    def add(self, path: str, name: str, short: str, flags: str) -> None:
        self._say(path, f'addAttr -sn "{short}" -ln "{name}"{flags}')

    def set(self, path: str, attr: str, value: str) -> None:
        node = self._one(path)
        if node is None:
            return self._lost(path)
        if node.units != self.scene.units:
            value = self._converted(node, attr, value)
        self._say(path, f'setAttr ".{attr}"{value}')

    def _converted(self, node: "MaNode", attr: str, value: str) -> str:
        """*value*, in this file's units, in those *node*'s own file is in."""
        from pythontk.file_utils.ma_file.ma_eval import MaEval

        plug = self.scene.canon(node, attr)
        leaf = self.scene.leaf(plug) if plug else ""
        row = self.scene.row(node, next(iter(self.scene.children_of(node, leaf)), leaf)) or ("", "")
        here, there = (MaEval.scales(units).get(row[1], 1.0) for units in (self.scene.units, node.units))
        if here == there:
            return value
        flags, numbers = self.reader.flags(self.scene.tokens(value), self.reader.SET)
        said = [word for flag, held in flags.items() for word in (flag, *(() if held is True else (f'"{held}"' if flag == "-type" else held,)))]
        return " " + " ".join(said + [self.scene.word(float(word) * here / there) for word, _quoted in numbers])

    def part(self, source: str, target: str, _flags: str) -> None:
        self.reader.part(source, target) or self.reader.part(source.lstrip("|"), target.lstrip("|")) or self._lost(target)

    def delete(self, path: str, attr: str, _flags: str) -> None:
        node = self._one(path)
        self.scene.forget(node, attr) if node else self._lost(path)

    def wire(self, _holder: str, *said: str) -> None:
        """``src "RN.placeHolderList[1]" flags``, or ``src dst "RN…[1]" "RN…[2]" flags``: the
        wires the file makes at those places start, or end, at what they stand for."""
        places = [plug for plug in said if self.HELD in plug]
        for plug, place in zip(said, places):
            at, end = self.reader.end(place), self.reader.end(plug) or self.reader.end(plug.lstrip("|"))
            if at and end:
                self.scene.rewire(at, end)
            else:
                self._lost(plug)

    def link(self, *said: str) -> None:
        self.reader.linked(*said)

    def lock(self, path: str, attr: str) -> None:
        self._say(path, f'setAttr -l on ".{attr}"')

    def unlock(self, path: str, attr: str) -> None:
        self._say(path, f'setAttr -l off ".{attr}"')

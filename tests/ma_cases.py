# coding=utf-8
"""The scenes Maya wrote for the converter's tests, each with what Maya plays of it: one of them
alone, or any number joined as one scene, each under a namespace of its own.

A case is two files of ``fixtures``: ``<name>.ma.gz``, and ``<name>.json.gz``, what Maya plays of it
(``test_maya_scene_trip.py`` says how); one that references others has those there by the
names it says. Nothing of a joined scene is kept: it is made of its cases where it is asked for.

``python pythontk/tests/ma_cases.py <file.ma> [case ...]`` writes the scene of all cases, or of those
named, for a person to open in Maya, and beside it, as ``<file>.json``, what is to play in it; those
that say something else of all of their scene (up along Z, other units, another rate, another frame it
opens at), or play much longer, in one more each.
"""

import gzip
import json
import math
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pythontk as ptk


class MaCases:
    """The cases *names* as one scene."""

    FIXTURES = Path(__file__).resolve().parent / "fixtures"
    #: Between a case and a name of it, as Maya has a referenced file's.
    APART = ":"
    #: What a scene has one of, whatever it was joined of: Maya's own, and the layer all layers are over.
    ONE = ("BaseAnimation", "layerManager", "defaultLayer", "renderLayerManager", "defaultRenderLayer", "lightLinker1", "shapeEditorManager", "poseInterpolatorManager")  # fmt: skip
    #: The lists those name the rest in, a place each.
    LISTS = ("BaseAnimation.chsl", "BaseAnimation.cdly", "layerManager.dli")
    #: The frames it opens to, played and in all.
    RANGE = "playbackOptions -min 1 -max 24 -ast 1 -aet 24 "

    _SCRIPT = re.compile(r"^createNode script [^\n]*\n(?:\t[^\n]*\n)*", re.M)
    _MADE_BY = re.compile(r'^requires maya [^\n]*\n', re.M)
    _CHOSEN = re.compile(r"^select -ne [^\n]*\n(?:\t[^\n]*\n)*", re.M)
    _ONE = re.compile(r'^createNode (\w+)( -s)? -n "(%s)";' % "|".join(ONE), re.M)
    _LISTED = re.compile(r'"(%s)\[(\d+)\]' % "|".join(map(re.escape, LISTS)))
    #: One of these, or a camera of Maya's own, with all it says; a wire between two of them; how long a list of one is.
    _SAID = re.compile(r"^createNode \w+ -s [^\n]*\n(?:\t[^\n]*\n)*", re.M)
    _BETWEEN = re.compile(r'^connectAttr ":?(?:%s)\.[^"]*" ":?(?:%s|default\w+)\.[^\n]*\n' % ("|".join(ONE), "|".join(ONE)), re.M)
    #: What a file says its numbers and its rate are in, and the frame it opens at; a wire into the scene's own clock.
    _OPENS = re.compile(r"^currentUnit [^\n]*\n|^select -ne :time1;\n(?:\t[^\n]*\n)*", re.M)
    _CLOCK = re.compile(r'^connectAttr "[^"]*" ":?time1\.', re.M)
    #: The keys of a curve over time, a time and a value each.
    _PLAYS = re.compile(r'^createNode animCurveT\w [^\n]*\n(?:\t(?!setAttr[^\n]*"\.ktv)[^\n]*\n)*\tsetAttr[^\n]*"\.ktv\[[^"]*"([^;]*);', re.M)
    #: How many frames a joined scene plays: its cost is each of its frames by all of its nodes, so what plays longer goes with its like.
    LONG = 30
    #: What a scene plays one alone of.
    _COMPOSED = re.compile(rb"^createNode timeEditorTracks ", re.M)
    _LAYERED = tuple(re.compile(rb"^createNode %s " % kind, re.M) for kind in (b"animLayer", b"joint"))
    #: Another file that one references.
    _FILES = re.compile(r'^file -r [^;]*"([^"/]+\.ma)";', re.M)
    _LONG = re.compile(r'^\tsetAttr -s \d+ "\.(?:cdly|chsl|dli)";\n', re.M)

    def __init__(self, names: Iterable[str]):
        self.names = list(names)

    @classmethod
    def space(cls, name: str) -> str:
        """The namespace the case *name* has in a joined scene."""
        return name[3:] if name.startswith("ma_") else name

    @classmethod
    def source(cls, name: str) -> bytes:
        """The case *name* as Maya wrote it."""
        with gzip.open(cls.FIXTURES / f"{name}.ma.gz", "rb") as said:
            return said.read()

    @classmethod
    def beside(cls, name: str, folder: str) -> None:
        """Put in *folder* each file the case *name* references, by the name that says it: a fixture too."""
        for file in dict.fromkeys(cls._FILES.findall(cls.source(name).decode("cp1252", "surrogateescape"))):
            with gzip.open(cls.FIXTURES / f"{file}.gz", "rb") as said:
                Path(folder, file).write_bytes(said.read())

    @classmethod
    def of_all(cls, name: str) -> Tuple[Dict[str, str], float, str, str, int]:
        """What the file of the case *name* says of all of its scene, which has one of each: its units
        and rate, the frame it opens at, its up axis, and what warps the scene's own clock; and how many
        times :data:`LONG` it plays."""
        text = cls.source(name).decode("cp1252", "surrogateescape").replace("\r\n", "\n")
        said = ptk.MaText.parse("".join(cls._OPENS.findall(text) + cls._SAID.findall(text)).encode("cp1252", "surrogateescape"))
        values = ptk.MaEval(said)
        last = max((float(time) for keys in cls._PLAYS.findall(text) for time in keys.split()[::2]), default=1.0)
        return dict(said.worked), values.saved_frame, values.up, name if cls._CLOCK.search(text) else "", math.ceil((last - 1.0) / cls.LONG) or 1

    @classmethod
    def wholes(cls, names: Iterable[str]) -> List[List[str]]:
        """*names* in as few scenes as they go in: those together that say the same of all of it (:meth:`of_all`),
        and one alone of them that plays by the Time Editor, of which a scene plays one composition: that one first, as
        what a scene has one of is as the first says it (:meth:`_of_a_whole`). Those with joints that animation layers
        play go apart from that one: where they land, the joints at a scene's top are one skeleton, which plays layers or
        clips, so its clips would go home as keys (a known issue of the mapping)."""
        held: Dict[str, List[str]] = {}
        composed: Counter = Counter()
        for name in names:
            said, composes = json.dumps(cls.of_all(name), sort_keys=True), bool(cls._COMPOSED.search(cls.source(name)))
            if all(kind.search(cls.source(name)) for kind in cls._LAYERED):
                said += " layered"
            if composes:
                composed[said] += 1
                said += f" {composed[said]}" * (composed[said] > 1)
            whole = held.setdefault(said, [])
            whole.insert(0 if composes else len(whole), name)
        return sorted(held.values(), key=len, reverse=True)

    @classmethod
    def truth(cls, name: str) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        """``({frame: {node or plug: numbers}}, {a plug moved by hand: the same})`` of the case *name*."""
        with gzip.open(cls.FIXTURES / f"{name}.json.gz", "rt", encoding="utf-8") as said:
            plays = json.load(said)
        return plays.get("frames", plays), plays.pop("moved", {})  # a character's says what it is about beside them

    def join(self, path: str) -> str:
        """Write the scene of these cases to *path*, and return it."""
        units, opens, *_rest = self.of_all(self.names[0])
        whole, taken = ptk.MaText.new(**units), dict.fromkeys(self.LISTS, 0)
        said: Dict[str, None] = {}
        with tempfile.TemporaryDirectory(dir=Path(path).parent) as folder:
            for name in self.names:
                text = self.source(name).decode("cp1252", "surrogateescape").replace("\r\n", "\n")
                part = Path(folder, f"{name}.ma")
                self.beside(name, folder)
                part.write_bytes(self._of_a_whole(text, taken, said).encode("cp1252", "surrogateescape"))
                whole.read(str(part), self.space(name) + self.APART)
        for plug in ("o", "unw"):
            whole.put(whole.find("time1")[0], plug, opens)
        whole.say(whole.make("script", "sceneConfigurationScriptNode"), f'setAttr ".b" -type "string" {ptk.MaText.quoted(self.RANGE)};', 'setAttr ".st" 6;')
        return whole.write(str(path))

    def _of_a_whole(self, text: str, taken: Dict[str, int], said: Dict[str, None]) -> str:
        """*text* less what a file says of all of its scene, what a scene has one of told as such, by
        the first alone that *said* it, and what it lists after those *taken*."""
        for all_of_it in (self._MADE_BY, self._SCRIPT, self._CHOSEN):
            text = all_of_it.sub("", text)
        text = self._ONE.sub(r'createNode \1 -s -n "\3";', text)

        def once(found: "re.Match[str]") -> str:
            head = found[0].partition("\n")[0]
            new, said[head] = head not in said, None
            return self._LONG.sub("", found[0]) if new else ""

        text = self._BETWEEN.sub(once, self._SAID.sub(once, text))
        first, most = dict(taken), dict(taken)

        def place(found: "re.Match[str]") -> str:
            listed, at = found[1], int(found[2]) + first[found[1]]
            most[listed] = max(most[listed], at + 1)
            return f'"{listed}[{at}]'

        text = self._LISTED.sub(place, text)
        taken.update(most)
        return text

    def plays(self) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Dict[str, Any]]]]:
        """:meth:`truth` of the joined scene, a frame of any case once; what a hand moves by its case."""
        whole: Dict[str, Dict[str, Any]] = {}
        moved = {}
        for name in self.names:
            own, by_hand = self.truth(name)
            before = self.space(name) + self.APART
            for frame, said in own.items():
                whole.setdefault(f"{float(frame):g}", {}).update({before + node: numbers for node, numbers in said.items()})
            moved[name] = {before + plug: {before + node: numbers for node, numbers in said.items()} for plug, said in by_hand.items()}
        return dict(sorted(whole.items(), key=lambda row: float(row[0]))), moved


def main(words: List[str]) -> None:
    path, *names = words
    names = names or sorted(file.name[: -len(".ma.gz")] for file in MaCases.FIXTURES.glob("ma_*.ma.gz") if (MaCases.FIXTURES / file.name.replace(".ma.gz", ".json.gz")).exists())
    for at, cases in enumerate(map(MaCases, MaCases.wholes(names))):
        file = Path(path).with_stem(f"{Path(path).stem}{at or ''}")
        cases.join(str(file))
        file.with_suffix(".json").write_text(json.dumps({"plays": cases.plays()[0]}), encoding="utf-8")
        print(f"{len(cases.names)} cases in {file}")


if __name__ == "__main__":
    main(sys.argv[1:])

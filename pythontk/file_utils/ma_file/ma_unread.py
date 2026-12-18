# !/usr/bin/python
# coding=utf-8
"""What a ``.ma`` holds that only Maya can work out."""

from typing import Dict, Iterable, List, Tuple

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_ik import MaIk
from pythontk.file_utils.ma_file.ma_shapes import MaMesh
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class MaUnread:
    """The objects whose shape or motion the text does not give, each with what it needs."""

    CHANNELS = ("translate", "rotate", "scale", "visibility", "offsetParentMatrix")
    #: What deforms a mesh and arrives as itself.
    CARRIED = ("skinCluster", "blendShape", "tweak")
    NAMES = 4  # how many of them a sentence lists

    def __init__(self, scene: MaText, values: MaEval):
        self.scene, self.values = scene, values
        self.holed: Dict[int, int] = {}  # {a mesh's id: how many of its faces have holes}

    def sentences(self) -> List[str]:
        """A sentence for each way the file falls short; none where it gives everything."""
        out = []
        shapes = {self._named(uid): kind for uid, (kind, _node, _plug) in self.shapes().items()}
        motion = {self.scene.nodes[uid].name: kind for uid, (kind, _channels) in self.motion().items()}
        if shapes:
            out.append(
                f"{self._listed(shapes, 'mesh arrives as it was', 'meshes arrive as they were')} before modeling steps still "
                f"live in the history ({self._kinds(shapes)}). Deleting the history in Maya and saving brings the result."
            )
        if motion:
            out.append(
                f"{self._listed(motion, 'object stands still', 'objects stand still')}: only Maya works out what moves them "
                f"({self._kinds(motion)}). Baking their keys in Maya and saving brings the motion."
            )
        if self.holed:
            names = self._some(map(self._named, self.holed))
            out.append(f"{sum(self.holed.values())} face(s) with a hole in them are filled ({names}): triangulate them in Maya to keep it.")
        if self.scene.missing:
            out.append(f"{len(self.scene.missing)} referenced file(s) not read, which are not there, or no .ma: {self._some(self.scene.missing)}.")
        links = self.scene.unread.get("relationship")
        if links:
            out.append(f"{links} light link(s) left out: each light lights everything.")
        nodes = self.scene.nodes.values()
        unknown = {self._named(node.id): node.type for node in nodes if node.parents and node.type not in self.scene.types}
        if unknown:
            out.append(f"{self._listed(unknown, 'shape is', 'shapes are')} left out: only Maya knows what a plug-in draws ({self._kinds(unknown)}).")
        edits = [what for what in self.scene.unread if what.startswith("reference edit")]
        if edits:
            out.append(f"Not all this file changes of those it references is made ({', '.join(edits)}).")
        return out

    def shapes(self) -> Dict[int, Tuple[str, MaNode, str]]:
        """``{a mesh's id: (the kind of step its result waits on, a node, its plug)}``, the
        node and plug being where the geometry goes in that, stated there, leaves nothing to
        be worked out but a skin and blend shapes."""
        out = {}
        for node in self.scene.nodes.values():
            if node.type != "mesh" or not node.parents or self.values.get(node, "intermediateObject"):
                continue
            mesh = MaMesh.of(self.values, node)
            if mesh is None:
                if node.sources.get("inMesh"):
                    out[node.id] = "its history", node, "inMesh"
                continue
            if mesh.holed:
                self.holed[node.id] = len(mesh.holed)
            left = {step.id for step in mesh.deforms if step.type not in self.CARRIED}
            for step, into, plug in mesh.above:
                if step.id in left or step.name in mesh.behind:
                    out[node.id] = step.type, into, plug
                    break
        return out

    def motion(self) -> Dict[int, Tuple[str, List[str]]]:
        """``{an object's id: (the kind of node that moves it and is not worked out, the
        channels it moves)}``."""
        out: Dict[int, Tuple[str, List[str]]] = {}
        for uid, solve in MaIk.chains(self.values).items():
            if solve.kind not in solve.SOLVERS:  # a chain's joints are wired to nothing
                out[uid] = solve.kind, ["rotate"]
        for node in self.scene.nodes.values():
            if not self.scene.is_a(node, "transform") or self.scene.is_a(node, "constraint"):
                continue
            for plug, end in node.sources.items():
                leaf = MaText.leaf(plug)
                channel = next((name for name in self.CHANNELS if leaf.startswith(name)), None)
                kind = channel and self._only_maya(end)
                if kind:
                    held = out.setdefault(node.id, (kind, []))
                    if channel not in held[1]:
                        held[1].append(channel)
        return out

    def _only_maya(self, end: Tuple[int, str]) -> str:
        """The kind of the first node behind *end* that is not worked out, else nothing."""
        going, seen = [end], set()
        while going:
            uid, plug = going.pop()
            at = self.scene.nodes[uid]
            if self.scene.is_a(at, "dagNode") and not self.scene.is_a(at, "constraint"):
                if MaText.leaf(plug).startswith("out") and at.type != "mesh":  # a follicle's
                    return at.type
                continue
            if uid in seen:
                continue
            seen.add(uid)
            if not self._worked(at):
                return at.type
            if at.type == "curveInfo" and self.values._made(at):
                continue  # the curve's own history is read with it
            going += [end for own, end in at.sources.items() if (self.scene.row(at, MaText.leaf(own)) or ("", ""))[1] != "message"]
        return ""

    def _worked(self, node: MaNode) -> bool:
        if node.type == "expression":
            return bool(self.values._made(node)) or not node.outs
        if node.type == "curveInfo":
            return bool(self.values._made(node))
        return self.values.computes(node) or node.default or not node.sources

    # ---------------------------------------------------------------- the words
    def _named(self, uid: int) -> str:
        """What a person calls the shape *uid*: its transform."""
        return self.scene.nodes[self.scene.nodes[uid].parents[0]].name

    @classmethod
    def _some(cls, names: Iterable[str]) -> str:
        names = list(names)
        more = len(names) - cls.NAMES
        return ", ".join(names[: cls.NAMES]) + (f" and {more} more" if more > 0 else "")

    @classmethod
    def _listed(cls, held: Dict[str, str], one: str, many: str) -> str:
        noun, _space, does = (one if len(held) == 1 else many).partition(" ")
        return f"{len(held)} {noun} ({cls._some(held)}) {does}"

    @staticmethod
    def _kinds(held: Dict[str, str]) -> str:
        return ", ".join(sorted(set(held.values())))

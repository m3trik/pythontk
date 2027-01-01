# !/usr/bin/python
# coding=utf-8
"""What each of several curves that one node draws holds of its own (:class:`MaSeveralCurves`)."""

import itertools
import re
from typing import Any, Dict, List, Sequence, Tuple

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_many_shapes import MaManyShapes
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.usd.layers import UsdLayers


class MaSeveralCurves:
    """The curves of a node that draws several, as another app has them: one object whose data they
    share, where Maya gives each a shape with attributes, a color and a switch of its own.

    The first shape stands for that data. What another holds is handed to it in the text, before anything
    else is read (:meth:`fold`), by both their names (``boxShape.reach``, :meth:`_called`), with its keys, what drives it and
    what reads it: so it crosses as any attribute of the first does. A setting that is as the first has it is
    not said twice. What shows one curve and not another has no like there, where all are drawn: it is such
    an attribute too, and :attr:`switched` tells of it.

    The way home hands each back (:meth:`part`), to the curve in its place by the names the first keeps of
    them all (:attr:`NAMES`), and has the others set as the first is where none says otherwise. With more
    curves drawn there since, those come last; with fewer, what was said of any stays with the first. One that
    several nodes drew (a rig's settings, at hand on each control) is one again where it is as it was (:meth:`_share`).

    Example:
        >>> several = MaSeveralCurves(scene, MaEval(scene))
        >>> several.fold()
        >>> several.switched   # {"hand": ["boxShape.visibility"]}
        >>> MaSeveralCurves(home, MaEval(home)).part()
    """

    #: What the first of them keeps of what they are all called, in order: ``hand|settings``, one another node draws too.
    NAMES = "curveNames"
    #: What shows each alone, and what says nothing of it: a shape is shown.
    SHOWN, PLAIN = MaNodes.SHOWN, ("", True)

    def __init__(self, text: MaText, values: MaEval):
        self.text, self.values = text, values
        #: ``{a node's name: what shows, or hides, one of its curves alone}``.
        self.switched: Dict[str, List[str]] = {}

    def _several(self) -> List[Tuple[MaNode, List[MaNode]]]:
        """``[(a node, the curves it draws as one)]`` of each that draws several (``MaManyShapes.things``), no
        edges of a mesh (``MaNodes.VERTEX``) and no hair: the first its alone, or all of them drawn by others alike,
        which are one to another app too."""
        out = []
        for uid in dict.fromkeys(uid for node in self.text.nodes.values() if node.type in ("nurbsCurve", "bezierCurve") for uid in node.parents):
            above = self.text.nodes[uid]
            drawn = [shape for thing in MaManyShapes.things(self.values, above) for shape in thing if self.text.is_a(shape, "nurbsCurve")]
            if len(drawn) < 2 or any(MaNodes.VERTEX in shape.added for shape in drawn) or all(self.values.get(shape, "aiRenderCurve") for shape in drawn):
                continue
            by = drawn[0].parents
            if by == [uid] or by[0] == uid and all(shape.parents == by for shape in drawn):
                out.append((above, drawn))
        return out

    # ------------------------------------------------------------------ there
    def fold(self) -> None:
        """Hand what each curve of such a node holds of its own to the first of them. What one that several nodes
        draw was given goes to the first of these; how it is drawn, to each."""
        shared: List[Tuple[MaNode, str, MaNode]] = []
        handed: List[Tuple[MaNode, str, MaNode]] = []
        for node, shapes in self._several():
            first, names = shapes[0], [shape.name if shape.parents[0] == node.id else f"{self.text.nodes[shape.parents[0]].name}|{shape.name}" for shape in shapes]
            shows = [self._set_by(shape, self.SHOWN) for shape in shapes]
            own = [[] if shape is first else self._own(shape, first) for shape in shapes]
            if any(show != shows[0] for show in shows):
                own = [[*held, *([self.SHOWN] if show != self.PLAIN else [])] for held, show in zip(own, shows)]
                self.switched[node.name] = [f"{shape.name}.{self.SHOWN}" for shape, show in zip(shapes, shows) if show != self.PLAIN]
            if any(own) or names != self._plain(names):
                self.text.give(first, self.NAMES, " ".join(names), {"description": "What Maya calls these curves, in order"})
            for shape, held in zip(shapes, own):
                whole = shape.parents[0] == node.id
                (handed if whole else shared).extend((shape, attr, first) for attr in held if whole or attr not in shape.added)
        for share, those in ((True, shared), (False, handed)):  # what is shared, while it is there to share
            for shape, attr, first in those:
                self.text.hand(shape, attr, first, *self._called(shape, attr, first), share=share)
        self.values.forget(wires=True)

    def _called(self, shape: MaNode, attr: str, first: MaNode) -> Tuple[str, str]:
        """``(what *first* has the attribute *attr* of *shape* as, its nice name there)``: whose it is, then
        what it is called and what a person calls it (``boxShape_reach``, ``boxShape.reach``), as far apart as
        it takes for a name neither *first* nor the node they are of has (``boxShape__reach``)."""
        said, held = self.text.about(shape, attr).get("label", "").lstrip(".") or attr, self.text.nodes[first.parents[0]].added

        def named(apart: int) -> str:
            return f"{UsdLayers.spelled(shape.name)}{'_' * apart}{attr}"

        def free(called: str) -> bool:
            return all(self.text.lacks(first, name) and name not in held for name in self.text.handed(shape, attr, first, called).values())

        apart = next(apart for apart in itertools.count(1) if free(named(apart)))
        return named(apart), f"{shape.name}{'.' * apart}{said}"

    @staticmethod
    def _plain(names: Sequence[str]) -> List[str]:
        """What Maya calls curves made one after another where the first is called as the first of *names* is."""
        stem = names[0].rstrip("0123456789")
        return [names[0], *(f"{stem}{int(names[0][len(stem) :] or 0) + at}" for at in range(1, len(names)))]

    def _set_by(self, node: MaNode, attr: str) -> Tuple[Any, Any]:
        """``(what sets *attr* of *node*, what it is where nothing does)``: alike for two set alike."""
        source, curve = self.values.source(node, attr), self.values.keyed(node, attr)
        if curve is not None:
            return self.values.key_curve(curve, self.values.fps), None
        return ("", self.values.get(node, attr)) if source is None else ((source[0].id, source[1]), None)

    def _own(self, shape: MaNode, first: MaNode) -> List[str]:
        """What *shape* holds of its own: each attribute it was given, and each setting that is not as
        *first* has it."""
        rows, out = {**self.values.settings(first), **self.values.given(shape)}, []
        for name, row in rows.items():
            part = (rows.get(row[3]) or ("", ""))[1] in MaText.VECTORS
            if part or row[1] in ("message", "compound", "matrix") or {"a", "n"} & set(row[2]) or name in (*MaNodes.GIVEN_POINTS, *MaNodes.STRAND, *MaNodes.MARKS):
                continue
            beside = any(name.endswith(end) and name[: -len(end)] in shape.added for end in MaText.BESIDE.values())  # goes with that
            plugs = (name, *self.text.children_of(shape, name))
            if not beside and (name in shape.added or any(self._set_by(shape, plug) != self._set_by(first, plug) for plug in plugs)):
                out.append(name)
        return out

    # ------------------------------------------------------------------ home
    def part(self) -> None:
        """Hand each curve of such a node what the first holds of it (:meth:`fold`), and set the others as
        the first is."""
        shared: List[Tuple[MaNode, MaNode, str]] = []
        for node, shapes in self._several():
            first, own = shapes[0], [set() for _shape in shapes]
            kept = str(first.values.get(self.NAMES) or "").split() if self.NAMES in first.added else []
            for end in ("", *MaText.BESIDE.values()):
                self.text.forget(first, f"{self.NAMES}{end}")
            kept = kept if len(kept) <= len(shapes) else []
            shared += [(shape, node, name) for shape, name in zip(shapes, kept) if "|" in name]
            kept = [name.rpartition("|")[2] for name in kept]
            for attr in list(first.added):
                of, apart, said = re.match(r"([^.]*)(\.*)(.*)", str(self.text.about(first, attr).get("label", "")) if attr in first.added else "", re.S).groups()
                called, at = attr[len(of) + len(apart) :], kept.index(of) if of in kept else None
                called = called if called == self.SHOWN else MaNodes.own_name(called, first.type)
                if apart and said and at is not None and called not in own[at]:
                    handed = self.text.handed(first, attr, shapes[at], called)
                    self.text.hand(first, attr, shapes[at], called, said if called != said else "")
                    own[at].add(called)
                    for was, now in handed.items():  # the keys of it are called after whose it is
                        curve = self.values.keyed(shapes[at], now)
                        if curve is not None and curve.name == f"{first.name}_{was}":
                            self.text.rename(curve, self.text.free_name(f"{of}_{now}", curve.type))
            for shape, held in list(zip(shapes, own))[1:]:
                for name in self.values.settings(first):
                    if name not in held and any(self._set_by(shape, plug) != self._set_by(first, plug) for plug in (name, *self.text.children_of(first, name))):
                        self.text.hand(first, name, shape, name, share=True)
            others = [(shape, name) for shape, name in list(zip(shapes, kept))[1:] if name != shape.name]
            for called in (lambda name: f"{name}_", str):  # out of each other's way first: one may have what another is to be called
                for shape, name in others:
                    self.text.rename(shape, self.text.free_name(called(name), shape.type, self.text.nodes[shape.parents[0]]))
            for shape, _name in others:
                self.text.forget(shape, MaText.GIVEN_NAME)
        self.values.forget(wires=True)
        self._share(shared)

    def _share(self, shared: Sequence[Tuple[MaNode, MaNode, str]]) -> None:
        """Have the one curve a node draws of its own drawn by each other node that did, in place of its copy of it:
        ``(the copy, its node, whose the curve is: "hand|settings")``. One that is no copy of it now stays."""

        def told(shape: MaNode, curve: MaNode) -> Any:
            """What is said of *shape* but what *curve* alone was given."""
            return [{name: held for name, held in said.items() if MaText.leaf(name) not in curve.added} for said in (shape.values, shape.sources)]

        for shape, node, name in shared:
            curves = [curve for curve in self.text.find(name) if curve.type == shape.type and curve is not shape]
            if len(curves) == 1 and not any(shape.outs.values()) and told(shape, curves[0]) == told(curves[0], curves[0]):
                self.text.drop(shape.id)
                self.text.hang(curves[0], node)
        self.values.forget(wires=True)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

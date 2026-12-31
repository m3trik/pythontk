# !/usr/bin/python
# coding=utf-8
"""A transform of a ``.ma`` that draws more than one thing (:class:`MaManyShapes`)."""

from typing import Collection, Dict, Iterable, List, Optional, Set, Tuple

from pythontk.core_utils.containment import Containment
from pythontk.core_utils.engines.lighting.light_factors import LightFactors
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_lights import MaLights
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText


class MaManyShapes:
    """What a transform draws, where Maya hangs any shapes under one and an object of another app draws
    one mesh, one camera, one light, or curves alone, or surfaces.

    Each thing past the first (:meth:`things`) gets a transform of its own, under the one that drew it
    and at no move from it, by its shape's name: how a person tells the same to an app of one thing an
    object, so it stands, shows, plays and is driven as any node. It is written into the text before
    anything else is read (:meth:`part`), which leaves every reader one case.

    On the way home such a node says it is a shape (:attr:`KIND`, in the word an app keeps a node's
    type by), and its shapes go back under the transform it hangs from (:meth:`join`); but one a person
    moved, keyed, gave something or hung something under since is a node of its own, and stays one.

    Example:
        >>> many = MaManyShapes(MaTextScene(text))
        >>> many.part()
        >>> many.parted   # the ids of the transforms made: {31, 32}
    """

    #: The type of node a transform made here is, to an app that says what each returns as.
    KIND = "shape"
    #: What a node draws, the first its own: what bends others stands where its transform does, and a
    #: light looks from there whatever that is turned about.
    ORDER = ("lattice", "mesh", "camera", "nurbsSurface", "nurbsCurve", "light", "locator")
    #: What a curve that is edges of the mesh beside it says of each of its points: the point of the
    #: mesh it is. It is a part of that, and nothing by itself.
    VERTEX = "vertex"
    #: What of a node made here is said by its shape as well: its name as a person gave it, and whether it shows.
    SAID = (MaText.GIVEN_NAME, "visibility")

    def __init__(self, scene: MaTextScene, faults: Optional[Containment] = None):
        """
        Parameters:
            faults: Where a fault goes: it costs the shapes of the transform it was met at, which
                draws its first alone; alone by default, where a fault raises.
        """
        self.faults = faults or Containment(strict=True)
        self.text, self.values = scene.scene, scene.values
        #: The ids of the transforms made.
        self.parted: Set[int] = set()

    @classmethod
    def things(cls, values: MaEval, node: MaNode) -> List[List[MaNode]]:
        """What the transform *node* draws, each thing the shapes one object draws, the first *node*'s
        own: a joint's the curves it is drawn by. One curve is a thing by itself where something goes by
        it alone (:meth:`_alone`). Not a curve that is edges of its mesh, nor what lands as none of these
        (a follicle, a deformer's handle, a surface of no points)."""
        scene, joint = values.scene, values.scene.is_a(node, "joint")
        found: Dict[Tuple[int, int], List[MaNode]] = {}
        shapes = list(MaMesh.under(values, node))
        meshed, first = any(shape.type == "mesh" for shape in shapes), next((shape for shape in shapes if scene.is_a(shape, "nurbsCurve")), None)
        for shape in shapes:
            curve, surface = scene.is_a(shape, "nurbsCurve"), shape.type == "nurbsSurface"  # a bezierCurve is one
            kind = "light" if shape.type in LightFactors.lights(MaLights.HOST) else "nurbsCurve" if curve else shape.type
            if kind not in cls.ORDER or meshed and curve and scene.array_of(shape, cls.VERTEX) or surface and not MaNurbsSurface.worn(values, shape).points:
                continue
            alone = cls._alone(values, shape, shape is first and not joint) if curve else not surface or MaNurbsSurface.caged(values, shape)
            found.setdefault((-1 if joint and curve and not alone else cls.ORDER.index(kind), shape.id if alone else 0), []).append(shape)
        return [found[at] for at in sorted(found, key=lambda at: at[0])]  # of one kind, as they hang there

    @staticmethod
    def _alone(values: MaEval, shape: MaNode, first: bool) -> bool:
        """Whether another app needs the curve *shape* by itself: what bends an object there bends all it
        draws, and what goes by one (along it, to a place on it) goes by the *first* of its curves."""
        read = not first and any(ends and (values.scene.row(shape, MaText.leaf(plug)) or ("", ""))[1] == "t:NurbsCurve" for plug, ends in shape.outs.items())
        return read or bool(MaCurveShape.worn(values, shape).deforms)

    def part(self) -> None:
        """Give each thing but the first that a transform draws a transform of its own."""
        going: List[Tuple[MaNode, List[MaNode]]] = []
        for node in [node for node in self.text.nodes.values() if node.children and self.text.is_a(node, "transform")]:
            said = f"What {node.name} draws beyond one thing could not be told apart: it arrives without"
            things = self.faults.step(("many", node.id), said, self.things, self.values, node) or []
            own = things[:1] if things and (not self.text.is_a(node, "joint") or self._draws(things[0])) else []
            going += [(node, thing) for thing in things[len(own) :]]
        left = {shape.id: len(shape.parents) for _node, thing in going for shape in thing}
        for _node, thing in going:
            for shape in thing:
                left[shape.id] -= 1
        names = {thing[0].id: self.text.given(thing[0]) for _node, thing in going}
        for shape in {thing[0].id: thing[0] for _node, thing in going}.values():
            if not left[shape.id]:  # else it is another's own, by its name there
                self.text.forget(shape, MaText.GIVEN_NAME)
                self.text.rename(shape, MaText.shape_of(shape.name))
        for node, thing in going:
            made = self.text.make("transform", names[thing[0].id], node)
            if made.name != names[thing[0].id]:
                self.text.give(made, MaText.GIVEN_NAME, names[thing[0].id])
            self.parted.add(made.id)
            for shape in thing:
                self.text.slip(shape, node, made)
        if going:
            self.values.forget(wires=True)

    def _draws(self, thing: Collection[MaNode]) -> bool:
        """Whether another app draws a joint by *thing*: curves, none of which is needed by itself."""
        return all(self.text.is_a(shape, "nurbsCurve") and not self._alone(self.values, shape, False) for shape in thing)

    @classmethod
    def join(cls, text: MaText, nodes: Iterable[MaNode]) -> None:
        """Put the shapes of each of *nodes*, transforms that say they are shapes (:attr:`KIND`), back under
        what it hangs from, the first by its name; but of one that says or holds more."""
        for node in nodes:
            shapes = [text.nodes[uid] for uid in node.children]
            above = text.nodes[node.parents[0]] if len(node.parents) == 1 else None
            ends = {plug: [text.nodes[uid] for uid, _into in to] for plug, to in node.outs.items() if to}
            own = {*node.values, *node.added, *node.sources, *node.flags} - set(cls.SAID)
            grouped = all(plug.startswith("instObjGroups") and all(end.type == "objectSet" for end in to) for plug, to in ends.items())
            blinks = "visibility" in {*node.values, *node.sources} and any("visibility" in {*shape.values, *shape.sources} for shape in shapes)
            if above is None or not shapes or not all(text.is_a(shape, "shape") for shape in shapes) or own or blinks or not grouped:
                continue
            cls._take(text, node, above, shapes)

    @classmethod
    def _take(cls, text: MaText, node: MaNode, above: MaNode, shapes: List[MaNode]) -> None:
        """Have *shapes* hang under *above* in place of *node*, which goes, saying what it said."""
        name, given, shown, plays = node.name, node.values.get(MaText.GIVEN_NAME), node.values.get("visibility"), node.sources.get("visibility")
        for group in {end.id: end for plug, to in node.outs.items() for end in (text.nodes[uid] for uid, _into in to)}.values():
            if not any(text.nodes[uid] is group for plug, to in above.outs.items() if plug.startswith("instObjGroups") for uid, _into in to):
                for shape in shapes:
                    text.wire(shape, "iog", group, "dsm", "-na")
        for shape in shapes:
            text.slip(shape, node, above)
            if plays is not None:
                text.wire(text.nodes[plays[0]], plays[1], shape, "v")
            elif shown is not None:
                text.put(shape, "v", bool(shown))
        text.drop(node.id)
        stem = shapes[0].name
        for shape in shapes:  # each other as it was numbered after the first
            if stem != name and shape.name.startswith(stem):
                text.rename(shape, text.free_name(f"{name}{shape.name[len(stem):]}", shape.type, above))
        if isinstance(given, str) and given and MaText.GIVEN_NAME not in shapes[0].added:
            text.give(shapes[0], MaText.GIVEN_NAME, given)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# !/usr/bin/python
# coding=utf-8
"""A mesh shown smooth (:class:`MaSmooth`): Maya's smooth mesh preview of a cage, and another
app's subdivision of one, both ways."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, NamedTuple, Optional, Union

import numpy as np

from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_text import MaNode, MaNodeTypes, MaText


class MaSmooth(NamedTuple):
    """How a cage, which every deformer moves, is shown smooth.

    Both apps subdivide it as Catmull and Clark do: by the same settings the same cage shows the
    same points at each level, a crease of either kind, a corner, a border, a hole, a triangle or
    a face of more corners and all (measured in Maya 2025 and Blender 5.1, at levels 1 to 3). That
    is the net of so many levels, never the limit surface, which Maya does not give.

    Example:
        >>> MaSmooth(1, 3).words()
        {'displaySmoothMesh': 2, 'smoothLevel': 1, 'useSmoothPreviewForRender': 0, 'renderSmoothLevel': 3}
        >>> MaSmooth.of({"displaySmoothMesh": 2, "smoothLevel": 3}) == MaSmooth(3, 3)
        True
    """

    #: How often it is cut, in the viewport and in a render.
    levels: int = 2
    render_levels: int = 2
    #: Whether each shows it smooth, or its cage.
    shown: bool = True
    rendered: bool = True
    #: Whether a border keeps its corners.
    corners: bool = True
    #: What of a UV map keeps its place (:attr:`MAPS`).
    keeps: str = "borders"
    #: Whether the cage's hard edges are soft on what is shown.
    soft: bool = False

    #: The preview's settings that these say. Every other one of Maya's rides by its name.
    NAMES = (
        "displaySmoothMesh", "smoothLevel", "renderSmoothLevel", "useSmoothPreviewForRender", "useGlobalSmoothDrawType", "smoothDrawType",
        "osdVertBoundary", "boundaryRule", "osdFvarBoundary", "osdFvarPropagateCorners", "smoothUVs", "keepMapBorders", "propagateEdgeHardness",
    )  # fmt: skip
    #: Maya's older way of its two (``smoothDrawType``), the one that can keep an edge hard: it
    #: shows the same points as OpenSubdiv's, by its own settings.
    NATIVE = 0
    #: What a map keeps by OpenSubdiv's ``osdFvarBoundary`` and ``osdFvarPropagateCorners``.
    MAPS = {"everything": (0, 0), "corners": (1, 0), "joints": (1, 1), "nothing": (2, 0), "borders": (3, 0)}
    #: The settings that change what Maya shows and that no other app has, by the way that reads them,
    #: with what each is as Maya makes it.
    ALONE = {True: {"keepBorder": 0, "keepHardEdge": 0, "continuity": 1.0}, False: {"osdSmoothTriangles": 0, "osdCreaseMethod": 0}}
    #: What leads the settings of another app's subdivision that ride the mesh by name, and the
    #: one that says there is one where nothing of Maya's does: it is hidden.
    LED, HIDDEN = "subdivision", "subdivisionShowViewport"
    #: How sharp Maya's sharpest crease is: a crease counts the levels it stays sharp for, and
    #: one that outlasts this stays so for good.
    SHARPEST = 10.0

    # ------------------------------------------------------------------ Maya's words
    @classmethod
    def made(cls, name: str) -> Any:
        """What Maya makes a mesh's setting *name* with."""
        return MaNodeTypes.get().rows("mesh")[name][4]

    @classmethod
    def number(cls, name: str, value: Union[int, float, str]) -> Union[int, float]:
        """*value* of the setting *name* as a number, where it is a choice's word."""
        row = MaNodeTypes.get().rows("mesh")[name]
        return next((int(key) for key, word in (row[5] if len(row) > 5 else {}).items() if word == value), 0) if isinstance(value, str) else value

    @classmethod
    def of(cls, said: Union[Mapping[str, Any], Callable[[str], Any]], hard: bool = False, laid: bool = False) -> "MaSmooth":
        """How a mesh of the settings *said* is shown: a dict of what is set, or what gives each.

        Parameters:
            hard: Whether its cage has an edge that parts how its two faces are shaded
                (:meth:`parted`).
            laid: Whether something stands on its surface (a rivet). It stands on the cage in
                Maya, and on what is shown elsewhere: so there the cage is.
        """
        get = said if callable(said) else lambda name: said.get(name, cls.made(name))
        whole = lambda name: int(get(name) or 0)  # noqa: E731
        on = bool(whole("displaySmoothMesh")) and not laid
        levels = whole("smoothLevel")
        native = not whole("useGlobalSmoothDrawType") and whole("smoothDrawType") == cls.NATIVE
        if native:
            corners = whole("boundaryRule") == 1
            keeps = ("nothing" if not whole("keepMapBorders") else "borders") if whole("smoothUVs") else "everything"
        else:
            corners, how = whole("osdVertBoundary") == 1, whole("osdFvarBoundary")
            keeps = next(name for name, held in cls.MAPS.items() if held == (how, whole("osdFvarPropagateCorners") if how == 1 else 0))
        kept = native and (whole("propagateEdgeHardness") or whole("keepHardEdge"))
        return cls(levels, levels if whole("useSmoothPreviewForRender") else whole("renderSmoothLevel"), on, on, corners, keeps, hard and not kept)

    def words(self, hard: bool = False) -> Dict[str, int]:
        """The settings that have Maya show this, but those as Maya makes them. *hard*: as
        :meth:`of`; an edge that shows hard is only Maya's older way's to keep."""
        seen = self.shown or self.rendered  # one that only the other shows is cut no times
        level, render = self.levels if self.shown or not seen else 0, self.render_levels if self.rendered or not seen else 0
        said = {"displaySmoothMesh": 2 * seen, "smoothLevel": level}
        if render != level:
            said.update(useSmoothPreviewForRender=0, renderSmoothLevel=min(render, 7))
        if hard and not self.soft:
            said.update(useGlobalSmoothDrawType=0, smoothDrawType=self.NATIVE, propagateEdgeHardness=1, boundaryRule=1 if self.corners else 2)
            said.update({"smoothUVs": 0} if self.keeps == "everything" else {"keepMapBorders": 0 if self.keeps == "nothing" else 2})
        else:
            said.update(osdVertBoundary=1 if self.corners else 2)
            said.update(zip(("osdFvarBoundary", "osdFvarPropagateCorners"), self.MAPS[self.keeps]))
        return {name: int(value) for name, value in said.items() if value != self.made(name)}

    def told(self, ridden: Mapping[str, Any], hard: bool = False, laid: bool = False) -> Dict[str, int]:
        """:meth:`words`, as the settings *ridden* (:meth:`rides`) say the same: all of them, or
        each that still does since a person set something else."""
        said = self.words(hard)
        ridden = {name: self.number(name, value) for name, value in ridden.items() if name in self.NAMES}
        same = lambda trial: self.of(trial, hard, laid) == self.of(said, hard, laid)  # noqa: E731
        if same({**said, **ridden}):
            said.update(ridden)
        else:
            for name, value in ridden.items():
                if same({**said, name: value}):
                    said[name] = value
        return {name: value for name, value in said.items() if value != self.made(name)}

    def stands(self) -> bool:
        """Whether there is something of it to show: not where its preview is off, at the levels
        Maya makes each mesh with."""
        return self.shown or self.rendered or self[:2] != MaSmooth()[:2]

    # ------------------------------------------------------------------ a mesh of a file
    @classmethod
    def read(cls, values: MaEval, node: MaNode, hard: bool = False) -> Optional["MaSmooth"]:
        """How the mesh *node* is shown smooth; ``None`` where nothing says it is, nor how it
        would be (:meth:`stands`)."""
        held = cls.of(lambda name: values.get(node, name), hard, cls.laid_on(values.scene, node))
        return held if values.get(node, "displaySmoothMesh") or held.stands() or cls.HIDDEN in node.added else None

    @classmethod
    def rides(cls, values: MaEval, node: MaNode, hard: bool = False) -> Dict[str, bool]:
        """``{setting: whether it rides by name}`` of each of :attr:`NAMES` of the mesh *node*: one
        that what it is shown by does not say does (:meth:`read`, :meth:`words`), or that moves."""
        held = cls.read(values, node, hard)
        said = held.words(hard) if held is not None else {}
        return {name: name in node.sources or int(values.get(node, name) or 0) != said.get(name, cls.made(name)) for name in cls.NAMES}

    @classmethod
    def alone(cls, values: MaEval, node: MaNode) -> Dict[str, Any]:
        """What the mesh *node* is shown by that no other app has (:attr:`ALONE`)."""
        native = not values.get(node, "useGlobalSmoothDrawType") and int(values.get(node, "smoothDrawType") or 0) == cls.NATIVE
        return {name: value for name, value in ((name, values.get(node, name)) for name in cls.ALONE[native]) if float(value or 0) != cls.ALONE[native][name]}

    @staticmethod
    def laid_on(scene: MaText, node: MaNode) -> bool:
        """Whether something of *scene* stands on the surface of the mesh *node*, or goes to its points."""
        ends = {uid for plug, held in node.outs.items() if plug.partition("[")[0] in ("worldMesh", "outMesh") for uid, _into in held}
        return any(end.type in ("follicle", "uvPin", "proximityPin", "blendShape") or scene.is_a(end, "constraint") for end in map(scene.nodes.get, ends))

    @staticmethod
    def parted(hard: Any, sides: Any) -> bool:
        """Whether an edge that is *hard* (a truth for each) has two faces to part, *sides* the
        edge at each face corner: a border shows none."""
        hard = np.asarray(hard, bool)
        return bool(hard.any() and (np.bincount(np.asarray(sides, "i8"), minlength=len(hard))[: len(hard)][hard] > 1).any())

    # ------------------------------------------------------------------ how sharp a crease is
    @classmethod
    def share(cls, level: Any) -> Any:
        """A crease that stays sharp for *level* levels as the root of their share of
        :attr:`SHARPEST`, as Blender holds one (measured on what each shows, from 0.5 to 10)."""
        return np.sqrt(np.clip(level, 0.0, cls.SHARPEST) / cls.SHARPEST)

    @classmethod
    def level(cls, share: Any) -> Any:
        """:meth:`share`, the other way."""
        return np.square(share) * cls.SHARPEST


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

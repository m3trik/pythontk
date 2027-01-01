# !/usr/bin/python
# coding=utf-8
"""How what moves a mesh, step by step, stands in an app that shapes one before it bends it."""

from typing import Dict, List, NamedTuple, Optional, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_blend_shape import MaBlendShape
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_mush import MaMush
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_shapes import MaMesh, MaSkin
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.math_utils._math_utils import MathUtils


class MaLive(NamedTuple):
    """A target that is another mesh, as it stands now."""

    mesh: MaNode  # its shape, a surface's where that is what goes to it
    world: bool  # whether it is counted where it stands in the world, not in its own space
    rests: bool  # whether how far it is counts from the mesh at rest, not from where it is by then
    share: float  # how much of it the envelope and its group give, whatever its weight


class MaStack:
    """The steps of a mesh (:attr:`MaMesh.order`) in an app that adds up its shape keys, each so
    far from the mesh at rest, and then has each modifier do its part of what the one before
    made (each held to what Maya 2025 draws).

    A blend shape is those keys. Where the first comes after something that bends the mesh, their
    sum waits until then (:attr:`late`); one that comes further on yet is no part of that sum
    (:attr:`apart`): each of its targets is a step of its own, and so is a target that is a mesh
    as it stands (:attr:`lives`, ``MaMesh.gone_to``), and points moved by hand on a bent mesh
    (:attr:`MaMesh.late`). What fits none of these bends near to how Maya does, and
    :attr:`why` says by what.

    Parameters:
        values: The scene's values.
        mesh: The mesh, as ``MaMesh.of`` reads it.
    """

    def __init__(self, values: MaEval, mesh: MaMesh):
        self.values, self.mesh = values, mesh
        #: The blend shape after which the sum of the keys is given; ``None``: it comes first.
        self.late: Optional[MaNode] = None
        self.apart: List[MaNode] = []  # each blend shape that is no part of that sum
        #: ``{(a blend shape's id, a weight's plug): the mesh that target is}``.
        self.lives: Dict[Tuple[int, str], MaLive] = {}
        #: How much of the way its skin takes each point goes, where that is one share for good.
        self.share = 1.0
        #: The skin, where its envelope is any other share: a step of its own past the skin, back to
        #: where each point is without it.
        self.eased: Optional[MaNode] = None
        self.why: List[str] = []
        self._shapes()
        self._skins()

    def _shapes(self) -> None:
        """Which blend shapes come between the same two steps that bend the mesh, as one that
        brings it toward another from where it is by then does too."""
        values, places, bent, rests = self.values, {}, 0, True
        for step in self.mesh.order:
            if step.type != "blendShape":
                bent, rests = bent + (step in self.mesh.deforms), rests and step not in self.mesh.deforms
                continue
            blend = MaBlendShape(values, step, self.mesh.index(step))
            targets, gone = list(blend.targets()), MaMesh.gone_to(values, step, blend.index, rests)
            for target in (target for target in targets if target.plug in gone):
                on = next(iter(gone[target.plug].values()))
                kind, of = ("mesh", MaMesh.of) if self.mesh.surface is None else ("nurbsSurface", MaNurbsSurface.worn)
                held = of(values, on) if on.type == kind and [target.full(item) for item in target.items] == [1.0] else None
                if held is None or len(held.points) != len(self.mesh.points) or not rests and len(gone) > 1:
                    self._say("a live target")
                    continue
                self.lives[step.id, target.plug] = MaLive(on, not blend.is_local, rests, blend.scaled(target.plug)[0])
            bent += bool(gone) and not rests
            if len(gone) < len(targets):
                places.setdefault(bent, []).append(step)
            rests = rests and not targets
        for at, place in enumerate(sorted(places)):
            if at:
                self.apart += places[place]
            elif place:
                self.late = places[place][-1]

    def _skins(self) -> None:
        values = self.values
        steps = [step for step in self.mesh.deforms if step.type in ("skinCluster", "blendShape")]
        skins = [step for step in steps if step.type == "skinCluster"]
        if any(values.source(step, "envelope") or abs(values.number(step, "envelope", 1.0) - 1.0) > 1e-9 for step in skins):
            if len(skins) == 1 and self._stands(skins[0]) and values.source(skins[0], "envelope") is None and 0.0 <= values.number(skins[0], "envelope") <= 1.0:
                self.share = values.number(skins[0], "envelope")
            elif len(skins) == 1:
                self.eased = skins[0]
            elif any(not MaDeforms.idle(values, step) for step in skins):
                self._say("an Envelope")
        skins = [step for step in skins if not MaDeforms.idle(values, step)]  # one that is off bends nothing otherwise
        methods = {int(values.number(step, "skinningMethod")) for step in skins}
        if any(method > 1 for method in methods):
            self._say("Weight Blended")
        elif methods - {0} and any(MaSkin.sizes(values, step) for step in skins):
            self._say("Dual Quaternion of joints that are sized")
        if any(step.type == "deltaMush" and MaMush.MARK in step.added for step in self.mesh.deforms):
            self._say("a Corrective Smooth")

    def _stands(self, step: MaNode) -> bool:
        """Whether the mesh of the skin *step* stands for good where it was bound: another app
        has it nowhere else, and the way from there to where its joints take it is the same."""
        values, skin = self.values, MaSkin(self.values, step)
        shapes = list(skin.drawn(values))
        if len(shapes) != 1 or len(shapes[0].parents) != 1:
            return False
        above = (values.scene.nodes[uid] for uid in values.scene.chains(shapes[0].id)[0])
        world = np.array(values.world(shapes[0]), "f8")
        still = not any(plug.startswith(values.PLACES) for node in above for plug in node.sources)
        return still and MathUtils.is_near(world, np.array(skin.geometry, "f8"), 1e-5)

    def _say(self, why: str) -> None:
        if why not in self.why:
            self.why.append(why)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

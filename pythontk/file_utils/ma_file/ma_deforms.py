# !/usr/bin/python
# coding=utf-8
"""Where a mesh's points, or a curve's, stand once all that deforms it has moved them (:class:`MaDeforms`)."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.file_utils.ma_file.ma_blend_shape import MaBlendShape, MaTarget
from pythontk.file_utils.ma_file.ma_cluster import MaCluster
from pythontk.file_utils.ma_file.ma_deform_numbers import MaDeformNumbers
from pythontk.file_utils.ma_file.ma_falloff import MaFalloff
from pythontk.file_utils.ma_file.ma_lattice import MaLattice
from pythontk.file_utils.ma_file.ma_mush import MaMush
from pythontk.file_utils.ma_file.ma_nonlinear import MaNonLinear
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh, MaSkin
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.file_utils.ma_file.ma_wire_deformer import MaWireDeformer

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaDeforms:
    """The points of one mesh at one frame, sent through each step of its history that moves
    them, in order: its blend shapes, skins, lattices, clusters and the rest, each by the law
    its own class holds. A step only Maya works out leaves the mesh unknown (``None``), never
    near.

    Parameters:
        values: The scene's values.
        shape: The mesh's shape, at whose place in the world its deformers meet it.
        mesh: The mesh, as ``MaMesh.of`` reads it.
    """

    #: ``{the type of a step: the method that sends points through it}``.
    LAWS = {"blendShape": "_shaped", "skinCluster": "_skinned", "ffd": "_caged", "nonLinear": "_bent", "cluster": "_pulled", "softMod": "_pulled", "deltaMush": "_mushed", "wire": "_wired"}

    def __init__(self, values: MaEval, shape: MaNode, mesh: MaMesh):
        self.values, self.shape, self.mesh = values, shape, mesh

    @classmethod
    def points(cls, values: MaEval, shape: MaNode, mesh: Optional[MaMesh] = None) -> Optional[Any]:
        """Where each point of the mesh *shape* stands now, a row of each, in its own space;
        ``None`` where only Maya works that out, or the file holds no mesh of it. *mesh*: what
        it is known to be."""

        def moved() -> Optional[Any]:
            held = mesh or MaMesh.of(values, shape)
            return None if held is None or held.behind or held.first is None else cls(values, shape, held)._moved()

        return values.shaped(shape, "points", moved)

    def _moved(self) -> Optional[Any]:
        out = self._rest()
        if self.mesh.played:
            out = out.copy()
            for at, axis, node, plug in self.mesh.played:
                out[at, axis] += self.values.number(node, plug)
            out = self.mesh.settled(out, self._rest())
        for step in self.mesh.order:
            out = self.through(step, out)
            if out is None:
                return None
        return out

    #: The node states in which a deformer of any kind gives its points on as they come: *Has No Effect*
    #: and *Blocking*; it works in each that waits (measured in Maya 2025).
    OFF = (1, 2)

    @classmethod
    def off(cls, values: MaEval, step: MaNode) -> bool:
        """Whether the deformer *step* is switched off now (:attr:`OFF`)."""
        return int(values.number(step, MaDeformNumbers.STATE)) in cls.OFF

    @classmethod
    def works(cls, state: float) -> float:
        """What another app holds for the node state *state* of a deformer, a key's value: 1 where that
        works, 0 where it is switched off, by the whole number Maya takes it for (a half goes away from
        0, measured in Maya 2025).

        Example:
            >>> [MaDeforms.works(state) for state in (0.0, 0.5, 2.4, 2.5, -1.0)]
            [1.0, 0.0, 0.0, 1.0, 1.0]
        """
        return float(RigExpr.MEANS["round"](state) not in cls.OFF)

    @classmethod
    def idle(cls, values: MaEval, step: MaNode) -> bool:
        """Whether the deformer *step* is switched off for good: nothing plays its node state."""
        return cls.off(values, step) and values.source(step, MaDeformNumbers.STATE) is None

    def through(self, step: MaNode, points: Any) -> Optional[Any]:
        """Where *points*, a row of each, stand after *step*; ``None`` where only Maya knows."""
        law = self.LAWS.get(step.type)
        if law is not None and self.off(self.values, step):
            return points
        out = MaMesh.nudged(self.values, step, points) if law is None else getattr(self, law)(step, points)
        return None if out is None else self.mesh.settled(out, points)

    def _rest(self) -> Any:
        """The points as they come to the first step, read once."""
        key = self.shape.id, "rest"
        held = self.values.still.get(key)
        if held is None or held[0] is not self.mesh:
            rows = np.array([point[:3] for point in self.mesh.first], "f8").reshape(-1, 3)
            held = self.values.still[key] = self.mesh, rows
        return held[1]

    # --------------------------------------------------------------- which points it takes
    def _shares(self, step: MaNode, count: int) -> Optional[Any]:
        """How much of each of *count* points *step* takes: what is painted on it of those it
        is given (:meth:`_given`); ``None`` where only Maya knows."""
        index = self.mesh.index(step)
        key = step.id, f"shares[{index}]"
        if key not in self.values.still:
            self.values.still[key] = self._painted(step, index, count)
        return self.values.still[key]

    def _taken(self, step: MaNode, index: int, count: int) -> Optional[Any]:
        """Which points of its geometry *index* the deformer *step* may move: those it is given
        (:meth:`_given`), or, by a ``softMod`` that masks none, all."""
        masks = step.type != "softMod" or MaFalloff.masks(self.values, step)
        return self._given(step, index, count) if masks else np.ones(count, bool)

    def _painted(self, step: MaNode, index: int, count: int) -> Optional[Any]:
        given = self._taken(step, index, count)
        if given is None or any(plug.startswith(("weightList", "weightFunction")) for plug in step.sources):
            return None
        out = given.astype("f8")
        # A skin's weights are its joints'.
        out = out if step.type == "skinCluster" else out * self._stated(step, f"weightList[{index}].weights", count)
        return self.mesh.settled(out, 0.0)

    def _stated(self, step: MaNode, plug: str, count: int) -> Any:
        """How much of each of *count* points the weights *plug* of *step* say, all of those it
        says nothing of."""
        key = step.id, plug
        if key not in self.values.still:
            held = self.values.still[key] = np.ones(count)
            for point, (share,) in self.values.run(step, plug, 1).items():
                if point < count:
                    held[point] = share
            held = self.values.still[key] = self.mesh.settled(held, 1.0)
        return self.values.still[key]

    def _given(self, step: MaNode, index: int, count: int) -> Optional[Any]:
        """Which points of its geometry *index* go into *step*: those its group names (a file
        before Maya 2022), or its *Component Tag Expression*."""
        values, out = self.values, np.ones(count, bool)
        fed = values.source(step, f"input[{index}].inputGeometry")
        if fed is not None and fed[0].type == "groupParts":
            held = values.stored(fed[0], "inputComponents")
            words = held[1][1:] if isinstance(held, tuple) else ()
            out = self._points_of(words, count) if len(words) else out
        said = values.get(step, f"input[{index}].componentTagExpression")
        tagged = self._tagged("*" if said is None else str(said), step, count)
        return None if tagged is None else self.mesh.settled(out & tagged, False)

    #: What a tag expression is made of: a tag's name (``*`` any run of its letters), ``!`` what is
    #: in none of the next, ``+`` either of two, ``-`` the first less the next, ``^`` both, taken
    #: from left to right. One said any other way names nothing (measured in Maya 2025).
    WORDS = re.compile(r"\s*([\w:*]+|[-+^!()])")

    def _tagged(self, said: str, step: MaNode, count: int) -> Optional[Any]:
        """The points the component tag expression *said* of *step* names; ``None`` where a tag
        of it is one the file does not state."""
        words, nothing = self.WORDS.findall(said), np.zeros(count, bool)

        def one() -> Any:
            word = words.pop(0)
            if word == "!":
                return ~one()
            if word == "(":
                held = more()
                words.pop(0)
                return held
            return self._tag(word, step, count)

        def more() -> Any:
            held = one()
            while words and words[0] != ")":
                by, other = words.pop(0), one()
                held = {"+": held | other, "-": held & ~other, "^": held & other}[by]
            return held

        try:
            held = nothing if self.WORDS.sub("", said).strip() else more()
        except (IndexError, KeyError):  # it ends too soon, or has nothing between two tags
            return nothing
        except self.Unsaid:
            return None
        return nothing if words and held is not nothing else held

    class Unsaid(Exception):
        """A tag the file names and does not state."""

    def _tag(self, name: str, step: MaNode, count: int) -> Any:
        """The points of every component tag called *name* that comes to *step*; raises
        :class:`Unsaid` where none does and what makes the mesh gives it tags of its own."""
        if name == "*":
            return np.ones(count, bool)
        values, out, found = self.values, np.zeros(count, bool), False
        above = [node for node, _into, _plug in self.mesh.above]
        like = re.compile(re.escape(name).replace(r"\*", ".*") + "$")
        for node in above[above.index(step) + 1 :] if step in above else above:
            for at in values.indices(node, "componentTags"):
                if like.match(str(values.stored(node, f"componentTags[{at}].componentTagName") or "")):
                    held, found = values.stored(node, f"componentTags[{at}].componentTagContents"), True
                    out |= self._points_of(held[1][1:] if isinstance(held, tuple) else (), count)
        if not found and above and above[-1].type not in ("mesh", "lattice", "nurbsSurface") and not values.scene.is_a(above[-1], "nurbsCurve"):
            raise self.Unsaid(name)
        return out

    def _points_of(self, words: Sequence[Any], count: int) -> Any:
        """The points of the components *words* name (``"vtx[0:5]"``): those of an edge or a
        face its own, those of a lattice by its three axes (``MaMesh.named``)."""
        out = np.zeros(count, bool)
        for word in map(str, words):
            if self.mesh.divisions is not None or self.mesh.surface is not None:
                out[self.mesh.named(word)] = True
                continue
            hit = re.match(r"(vtx|cv|e|f)\[(?:\*|(\d+)(?::(\d+))?)\]$", word)
            if hit is None:
                continue
            first, last = (int(hit.group(2)), int(hit.group(3) or hit.group(2)) + 1) if hit.group(2) else (0, None)
            if hit.group(1) in ("vtx", "cv"):
                out[first:last] = True
            else:
                rows = self.mesh.faces if hit.group(1) == "f" else [edge[:2] for edge in self.mesh.edges]
                out[[point for row in rows[first:last] for point in row]] = True
        return out

    # -------------------------------------------------------------------- its own space
    def _world(self) -> Any:
        return np.reshape(self.values.world(self.shape), (4, 4))

    @staticmethod
    def _through(points: Any, frame: Any) -> Any:
        return points @ frame[:3, :3] + frame[3, :3]

    def _over(self, step: MaNode, points: Any, bend: Callable[[Any], Any]) -> Optional[Any]:
        """*points* sent through *bend*, which moves points of the world, each by its share."""
        shares = self._shares(step, len(points))
        if shares is None:
            return None
        world = self._world()
        out, taken = points.copy(), shares != 0.0
        bent = self._through(bend(self._through(points[taken], world)), np.linalg.inv(world))
        out[taken] += shares[taken, None] * (bent - points[taken])
        return out

    # ------------------------------------------------------------------- one law each
    def _skinned(self, step: MaNode, points: Any) -> Optional[Any]:
        shares = self._shares(step, len(points))
        return None if shares is None else points + shares[:, None] * (MaSkin(self.values, step).moved(points) - points)

    #: ``{the type of a deformer that takes a share of the way it bends a point: its reader}``.
    BENDS = {"ffd": MaLattice, "nonLinear": MaNonLinear}

    def bends(self, step: MaNode) -> Optional[Tuple[Any, Any]]:
        """``(the lattice, or the bend, twist or the like *step* is, how much it takes of each
        point)``; ``None`` where the file does not say."""
        held, shares = self.BENDS[step.type].of(self.values, step, part=True), self._shares(step, len(self.mesh.first or ()))
        return None if held is None or shares is None else (held, shares)

    def _caged(self, step: MaNode, points: Any) -> Optional[Any]:
        held = MaLattice.of(self.values, step, part=True)
        if held is None:
            return None
        lattice, rest = (self.values.world(self.values.scene.nodes[node.parents[0]]) for node in (held.lattice, held.base))
        return self._over(step, points, lambda rows: held.deformed(rows, lattice, rest))

    def _bent(self, step: MaNode, points: Any) -> Optional[Any]:
        held = MaNonLinear.of(self.values, step, part=True)
        return None if held is None else self._over(step, points, lambda rows: held.moved(self.values, rows))

    def mushes(self, step: MaNode, apart: bool = False) -> Optional[Tuple[MaMush, Any]]:
        """``(the delta mush *step*, how much it takes of each point)``; ``None`` where only Maya
        works it out: one given a part of the mesh smooths that alone, in a way of its own.
        *apart*: where another app can have it, whose blur draws a point to each neighbor alike,
        and plays none of its settings but the envelope."""
        held, count = MaMush.of(self.values, step), len(self.mesh.first or ())
        if apart and held is not None and (not held.even or held.plays(self.values, step)):
            return None
        shares, given = self._shares(step, count), self._given(step, self.mesh.index(step), count)
        return None if held is None or shares is None or given is None or not given.all() else (held, shares)

    def _mushed(self, step: MaNode, points: Any) -> Optional[Any]:
        found = self.mushes(step)
        if found is None:
            return None
        wired = self.values.source(step, f"originalGeometry[{self.mesh.index(step)}]")
        rest = MaMesh.of(self.values, wired[0]) if wired is not None and wired[0].type == "mesh" else None
        rest = self._rest() if rest is None or len(rest.points) != len(points) else np.array([point[:3] for point in rest.points], "f8")
        kept = {} if found[0].plays(self.values, step) else self.values.still.setdefault((step.id, self.shape.id, "mush"), {})
        share = found[1][:, None] * self.values.number(step, "envelope", 1.0)
        return points + share * (found[0].moved(points, rest, self.mesh.faces, self.mesh.edges, kept) - points)

    def _wired(self, step: MaNode, points: Any) -> Optional[Any]:
        held, found = MaWireDeformer.of(self.values, step), self.values.still.setdefault((step.id, self.shape.id, "wire"), {})
        shares, given = self._shares(step, len(points)), self._given(step, self.mesh.index(step), len(points))
        if held is None or shares is None or given is None:
            return None
        world, out = self._world(), points.copy()
        out[given] = self._through(held.moved(self._through(points[given], world), found, shares[given]), np.linalg.inv(world))
        return out

    def wires(self, step: MaNode) -> Optional[Tuple[MaWireDeformer, Any, List[Tuple[MaNode, MaNode]]]]:
        """``(the wire step, how much it takes of each point, its curves (``MaWireDeformer.ends``))`` where
        another app can have it: each of those is the curve a transform draws, and what moves its
        points is there too. ``None``: only here is it worked out, or in Maya."""
        held, shares = MaWireDeformer.of(self.values, step), self._shares(step, len(self.mesh.first or ()))
        ends = None if held is None or shares is None or not len(shares) else MaWireDeformer.ends(self.values, step)
        if not ends or shares.min() < 0.0 or shares.max() > 1.0:
            return None
        if held.crossing and not self._given(step, self.mesh.index(step), len(shares)).all():
            return None  # one painted to nothing goes by the sum, one it is not given stays: one number there
        return (held, shares, ends) if all(self._arrives(shape) for both in ends for shape in both) else None

    def _arrives(self, curve: MaNode) -> bool:
        """Whether what moves the points of the shape *curve* moves them in another app too: its
        joints, clusters that hold them (:meth:`holds`), or what works there as on a mesh
        (:meth:`worked`)."""
        over = MaDeforms(self.values, curve, MaCurveShape.bends(self.values, curve))
        steps, held = over.mesh.deforms, over.held()
        if any(plug.startswith("controlPoints[") for plug in curve.sources) or not steps:
            return not steps
        return held is not None and all(stood is None for *_held, stood in held) or over.worked() is not None or {step.type for step in steps} == {"skinCluster"}

    #: What moves a curve's points in another app by the same law as a mesh's: ``{the type of a
    #: step: the method that says it is there}``.
    WORKED = {"wire": "wires", "softMod": "pulls"}

    def worked(self) -> Optional[List[Tuple[MaNode, Any]]]:
        """What moves the curve's points in another app as it would a mesh's, the first to first:
        ``[(a step, what its method of :attr:`WORKED` says)]``, over blend shapes or none, each
        taking all of each point, which another app has as they are; ``None`` where something
        else moves them too, or one is not there."""
        steps = self.mesh.deforms
        keyed = [step.type for step in steps].count("blendShape")
        if not self.mesh.first or self.mesh.late or keyed == len(steps) or any(step.type != "blendShape" for step in steps[:keyed]) or any(step.type not in self.WORKED for step in steps[keyed:]):
            return None
        rest = MaCurveShape.rest(self.values, self.shape)
        if rest is None or rest.by_handles or not (rest.degree == 1 or rest.plain):
            return None
        found = [(step, getattr(self, self.WORKED[step.type])(step)) for step in steps[keyed:]]
        return None if any(held is None or self._unworked(step) for step, held in found) else found

    def _unworked(self, step: MaNode) -> str:
        """What keeps *step* from moving a curve's points in another app where it would a mesh's:
        those hold no weight there, and no number of it plays but whether it is on."""
        plays = [plug for plug in step.sources if MaDeformNumbers.has(step, plug) and plug != MaDeformNumbers.STATE]
        return f"{plays[0]} plays" if plays else "" if (self._shares(step, len(self.mesh.first)) == 1.0).all() else "its weights"

    def pulls(self, step: MaNode) -> Optional[Tuple[MaCluster, Any, Any]]:
        """``(the cluster, or the soft modification, step, how much it takes of each point, which of
        them it is given)`` where another app can have it (:meth:`unpulled`); ``None``: only here is it
        worked out, or in Maya."""
        if self.unpulled(step):
            return None
        shares = self._shares(step, len(self.mesh.first))
        return MaCluster.of(self.values, step), shares, self._given(step, self.mesh.index(step), len(shares))

    def unpulled(self, step: MaNode) -> str:
        """What keeps another app from having the cluster, or the soft modification, *step*, as a
        person knows it; empty where nothing does: it carries plainly (``MaCluster.unplain``) by
        what falls off so (``MaFalloff.unplain``), by no joint, which is no object there, and no weight
        of nothing means two things: a point a cluster is not given stays, and one it is given goes as
        what the handle hangs under."""
        values, soft = self.values, step.type == "softMod"
        why = MaFalloff.unplain(values, step) if soft else ""
        held, shares = MaCluster.of(values, step), self._shares(step, len(self.mesh.first or ()))
        if why or held is None:
            return why or "its handle is wired otherwise than Maya's tool does"
        if self.mesh.first is None:
            return "the points it moves are keyed, or only Maya works them out"
        if shares is None or not len(shares) or shares.min() < 0.0 or shares.max() > 1.0:
            return "weights that play, or past 0 or 1"
        center = MaFalloff.about(values, step)[:1] if soft else ()
        if any(node.type == "joint" for node in (*held.held_by(values), *filter(None, center))):
            return "it goes with a joint"
        if not held.bound_to(values)[1]:
            return "bindPreMatrix plays"
        given = self._given(step, self.mesh.index(step), len(shares))
        if soft and held.falloff.around and not MaFalloff.masks(values, step) and not given.all():
            return "Falloff Around Selection without Falloff Masking"
        if not held.stays(values) and (held.relative or not given.all() and (given & (shares == 0.0)).any()):
            return "points it takes nothing of, some of which it is not given"
        if self._takes(step, shares, 1.0) and held.stands_in(values) is None:
            return "offsetParentMatrix plays"
        return held.unplain(values, self._takes(step, shares, 0.0, 1.0)) or (self._unworked(step) if values.scene.is_a(self.shape, "nurbsCurve") else "")  # a lattice may be a mesh there

    def _takes(self, step: MaNode, shares: Any, *but: float) -> bool:
        """Whether *step*, a cluster or a soft modification of *shares* so great, takes any share of a point *but* these."""
        envelope = self.values.number(step, "envelope", 1.0)
        return step.type == "softMod" or self.values.source(step, "envelope") is not None or not np.isin(shares * envelope, but).all()

    def held(self) -> Optional[List[Tuple[MaNode, MaCluster, Any, Any, Any, Any]]]:
        """What holds points of the shape as another app's hooks do, the first to first: ``[(a
        cluster, *what it :meth:`holds`)]``, over blend shapes or none. ``None`` where something else
        moves them too, or only Maya knows; one that is switched off for good (:meth:`idle`) keeps
        nothing else from it: it is left out where it is no such hook (:meth:`unheld`)."""
        left = self.unheld()
        steps = [step for step in self.mesh.deforms if step not in left]
        keyed = [step.type for step in steps].count("blendShape")
        found = [(step, self.holds(step)) for step in steps[keyed:] if step.type == "cluster"]
        if not self.mesh.first or self.mesh.late or keyed + len(found) != len(steps) or any(step.type != "blendShape" for step in steps[:keyed]) or any(held is None for _step, held in found):
            return None
        taken = [point for step, (_held, points, *_how) in found if not self.idle(self.values, step) for point in points.tolist()]
        if len(taken) != len({*taken}) and any(held[-1] is not None for _step, held in found):
            return None  # the next would take a point on from where the shape has gone, not from where it was bound
        return [(step, *held) for step, held in found]

    def unheld(self) -> List[MaNode]:
        """The clusters that are switched off for good and hold nothing as a hook does (:meth:`holds`)."""
        return [step for step in self.mesh.deforms if step.type == "cluster" and self.idle(self.values, step) and self.holds(step) is None]

    def holds(self, step: MaNode) -> Optional[Tuple[MaCluster, Any, Any, Any, Any]]:
        """``(the cluster step, the points it takes, what takes one from the shape's own space into
        its handle's, how much of each, where the shape has gone from, if it has
        (``MaCluster.bound_at``))`` where it holds them as another app's hook does: each
        whole, wherever the handle goes, and wherever the shape itself does, or a share of each,
        or as much as its envelope plays, where that is a share of the straight way
        (``MaCluster.shares_evenly``) and the shape is where it was bound; ``None`` of any other."""
        values, count = self.values, len(self.mesh.first or ())
        held, shares, index = MaCluster.of(values, step), self._shares(step, count), self.mesh.index(step)
        if held is None or shares is None:
            return None
        plays = values.source(step, "envelope") is not None
        shares = shares if plays else shares * values.number(step, "envelope", 1.0)
        taken, given = shares > 0.0, self._given(step, index, count)
        whole = not plays and (shares[taken] == 1.0).all()
        if not taken.any() or shares.min() < 0.0 or shares.max() > 1.0 or plays and ((shares[taken] != 1.0).any() or not self._in_part(step)):
            return None
        if (not whole or (given & ~taken).any() and not held.stays(values)) and not held.shares_evenly(values):
            return None
        owner = values.scene.nodes[self.shape.parents[0]]
        into, stood = held.into(values, owner, index), held.bound_at(values, owner, index)
        if stood is not None and (not whole or self.mesh.divisions is not None):
            return None  # a lattice that has gone lands as a cage, which its clusters carry as a mesh
        return None if into is None else (held, np.flatnonzero(taken), into, shares[taken], stood)

    def _in_part(self, step: MaNode) -> bool:
        """Whether the keys of the envelope of *step* are all it plays, from none to all of it."""
        key = self.values.keyed(step, "envelope")
        curve = None if key is None else self.values.key_curve(key, 1.0)
        if curve is None or {curve.pre_infinity, curve.post_infinity} & {"linear", "cycle_offset"}:
            return False
        low, high = curve.value_bounds()
        return low > -1e-6 and high < 1.0 + 1e-6

    def _pulled(self, step: MaNode, points: Any) -> Optional[Any]:
        held, shares = MaCluster.of(self.values, step), self._shares(step, len(points))
        if held is None or shares is None:
            return None
        # A point it is not given stays; one painted to nothing goes as what a cluster's handle hangs under.
        out, index = points.copy(), self.mesh.index(step)
        given, near = self._taken(step, index, len(points)), self._given(step, index, len(points))
        if near is None:
            return None
        moved = held.moved(self.values, points[given], shares[given] * self.values.number(step, "envelope", 1.0), index, near[given])
        if moved is None:
            return None
        out[given] = moved
        return out

    def _shaped(self, step: MaNode, points: Any) -> Optional[Any]:
        values = self.values
        blend, shares = MaBlendShape(values, step, self.mesh.index(step)), self._shares(step, len(points))
        if shares is None:
            return None
        out = np.zeros_like(points)
        for target in blend.targets():
            by, plays = blend.scaled(target.plug)
            by *= math.prod(blend.gives(plug) for plug in plays)  # of what its steps give, never of which one shows
            fulls, weight = [target.full(item) for item in target.items], values.number(step, target.plug)
            along = [float(blend.along(fulls, which, weight)) for which in range(len(fulls))]
            if not any(along) or blend.hidden(target.plug):
                continue
            if values.number(step, f"{target.stem}.postDeformersMode"):
                return None  # moved as the mesh turns there
            moved = np.zeros_like(points)
            for item, share in zip(target.items, along):
                held = self._moves(blend, target, item, points) if share else ((), 0.0)
                if held is None:
                    return None
                moved[held[0]] += share * by * held[1]
            out += self._stated(step, f"{target.stem}.targetWeights", len(points))[:, None] * moved
        return points + shares[:, None] * out

    def _stands(self, live: Tuple[MaNode, str]) -> Optional[Any]:
        """Where each point of the shape a target is wired to stands, in its own space."""
        if live[0].type in ("mesh", "nurbsSurface"):
            return self.points(self.values, live[0])
        if live[0].type == "lattice":
            held = MaLattice.alone(self.values, live[0])
            return None if held is None else np.array(held.points, "f8")
        curve = MaCurveShape.of(self.values, live[0]) if self.values.scene.is_a(live[0], "nurbsCurve") else None
        return None if curve is None else np.array(curve.points, "f8").reshape(-1, 3)

    def _moves(self, blend: MaBlendShape, target: MaTarget, item: int, points: Any) -> Optional[Tuple[Any, Any]]:
        """``(the points, how far each goes)`` of the step *item* of *target*: to where the mesh
        wired to it has each now, of the world or of the two meshes' own spaces as *Origin* says,
        else as the file states it, in this one's (measured in Maya 2025); ``None`` where only
        Maya knows."""
        values, live = self.values, self.values.source(blend.node, f"{target.step(item)}inputGeomTarget")
        if live is not None:
            made = self._stands(live)
            if made is None or len(made) != len(points):
                return None
            if not blend.is_local:
                made = self._through(made, np.reshape(values.world(live[0]), (4, 4)) @ np.linalg.inv(self._world()))
            return slice(None), made - points
        key = blend.node.id, target.step(item)
        if key not in values.still:
            which, moves = (np.array(held) for held in blend.stated(target.step(item), self.mesh.named) or ([], []))
            kept = which < len(points)
            values.still[key] = which[kept].astype("i8"), moves.reshape(-1, 3)[kept].astype("f8")
        return values.still[key]


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

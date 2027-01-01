# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s cluster, or its soft modification: the handle that carries some of a shape's points, each by a share."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_falloff import MaFalloff
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval


class MaCluster:
    """What a ``cluster`` node holds: a point it takes whole goes where its handle goes, and one
    it takes a share of goes that share of each of the handle's channels, its turn along the
    arc (each measured exact in Maya 2025). A deformer's *Envelope* is part of that share. A
    ``softMod`` is one too, whose shares fall off by how far a point is (:attr:`falloff`).

    Parameters:
        node: The ``cluster``, or the ``softMod``.
        handle: The transform that carries.
        relative: Whether what the handle hangs under carries nothing.
        before: What comes before the handle's own frame: where it is a control of the rig's
            that a cluster is bound to, back out of where that stood. Maya reads none where
            *relative* (measured in Maya 2025).
        rests: The handle's own frame that carries nothing.
        falloff: What a ``softMod`` takes of each point; ``None`` of a cluster.
    """

    #: ``{the type of such a deformer: (its handle's shape, how a new one turns a share)}``.
    KINDS = {"cluster": ("clusterHandle", 3), "softMod": ("softModHandle", 0)}

    def __init__(self, node: MaNode, handle: MaNode, relative: bool, before: Matrix, rests: Matrix, falloff: Optional[MaFalloff] = None):
        self.node, self.handle, self.relative, self.before, self.rests, self.falloff = node, handle, relative, before, rests, falloff

    @classmethod
    def of(cls, values: MaEval, node: MaNode) -> Optional["MaCluster"]:
        """The cluster *node* is now; ``None`` where its handle is not wired to it as Maya's
        tool wires one, or how far it reaches is only Maya's to say (``MaFalloff.of``)."""
        told, stands = values.source(node, f"{node.type}Xforms"), values.source(node, "matrix")
        if told is None or stands is None or told[0].type != cls.KINDS[node.type][0] or not stands[1].startswith("worldMatrix"):
            return None
        if told[0].parents[:1] != [stands[0].id]:
            return None
        relative, falloff = bool(values.get(node, "relative")), MaFalloff.of(values, node) if node.type == "softMod" else None
        if falloff is None and node.type == "softMod":
            return None
        return cls(node, stands[0], relative, MaMatrix.IDENTITY if relative else values.matrix(node, "bindPreMatrix"), values.matrix(node, "weightedCompensationMatrix"), falloff)

    #: The *Angle Interpolation*, which way round a share of the handle's turn goes: at each share
    #: the one whose angles are, all told, nearer to as much of each of the handle's, the one those
    #: say, the other, or the shorter (measured in Maya 2025; a softMod has no last).
    CLOSEST, POSITIVE, NEGATIVE, SHORTEST = range(4)
    #: Where none of the handle's angles is farther than this from its rest's, no share's are
    #: nearer to as much of them the longer way round.
    CLOSE = math.pi / 4.0
    #: Half a turn from its rest, as the cosine of its half: neither way round is the shorter. Maya tells the two by
    #: the handle's own angles, another app by what its frame's numbers are rounded to (single ones).
    HALF = 1e-6
    #: How far the pivots of its handle are moved: a share takes its square of these (measured in
    #: Maya 2025).
    SQUARED = ("scalePivotTranslate", "rotatePivotTranslate")
    #: What of its handle's frame no share is known of: with it, only a point taken whole is.
    WHOLE = ("jointOrient",)

    def frames(self, values: MaEval, shares: Any) -> Optional[Any]:
        """What each of *shares* of it does to a point of the world, a 4 by 4 of each (rows);
        ``None`` where only Maya knows."""
        own, space = values.matrix(self.handle, "matrix"), MaMatrix.IDENTITY
        if not self.relative:
            space = values.under(self.handle)
        parts = self._parted(values, own, shares)
        if parts is None:
            return None
        return np.reshape(self.before, (4, 4)) @ parts @ np.reshape(space, (4, 4))

    def _parted(self, values: MaEval, own: Matrix, shares: Any) -> Optional[Any]:
        """The handle's own frame *own*, each of *shares* of the way from its rest."""
        shares = np.asarray(shares, "f8").ravel()
        whole = np.isclose(shares, 1.0, rtol=0.0, atol=1e-9)
        out = np.where(whole[:, None, None], np.reshape(own, (4, 4)), np.reshape(self.rests, (4, 4)))
        some = np.flatnonzero(~whole & (np.abs(shares) > 1e-9))
        if not len(some):
            return out
        three, by = (lambda plug: np.array(values.three(self.handle, plug))), shares[some, None]
        if any(np.abs(three(plug)).max() > 1e-9 for plug in self.WHOLE):
            return None
        rests = MaMatrix.parts(self.rests)
        size, shear, move = (np.array(was) + by * (three(plug) - was) for was, plug in zip((rests[0], rests[1], rests[3]), ("scale", "shear", "translate")))
        pivots = three("scalePivot"), three("rotatePivot"), *(by**2 * three(plug) for plug in self.SQUARED)
        out[some] = self._about(size, shear, self._turned(values, rests[2], shares[some]), move, *pivots)
        return out

    def _turned(self, values: MaEval, rest: Matrix, shares: Any) -> Any:
        """How each of *shares* of it is turned, an ``(n, 3, 3)`` array: that much of its handle's
        rotate axis, then as far from its *rest* to the handle's own turn (measured in Maya 2025)."""
        angles, order = values.three(self.handle, "rotate"), int(values.number(self.handle, "rotateOrder"))
        axis = MaMatrix.slerp_each(MaMatrix.STILL, MaMatrix.spun(values.three(self.handle, "rotateAxis")), shares)
        return axis @ self._ways(values, rest, [angles], order, shares)[0]

    def _ways(self, values: MaEval, rest: Matrix, angles: Any, order: int, shares: Any) -> Tuple[Any, Any, Any]:
        """``(each of *shares* of the way from *rest* to the turn by each row of *angles*, those of one
        after those of another, which of them go a way round no frame tells: the longer, or one of
        two as long (:attr:`HALF`), about how far the angles of each, all told, may go before it does)``."""
        how, start = int(values.number(self.node, "angleInterpolation", self.KINDS[self.node.type][1])), MaMatrix.euler(rest)
        each, shares = np.repeat(np.arange(len(angles)), len(shares)), np.tile(shares, len(angles))
        ends, by = (MaMatrix.spun_of(rest), np.array([MaMatrix.spun(row, order) for row in angles])[each]), np.subtract(angles, start)
        near, across = MaMatrix.slerp_each(*ends, shares), MaMatrix.dot(ends[0], ends[1].T)
        room = 2.0 * np.arcsin(np.minimum(np.abs(across), 1.0))
        if how == self.SHORTEST or how == self.CLOSEST and np.abs(by).max() <= self.CLOSE:
            return near, np.abs(across) < self.HALF, room
        far = MaMatrix.slerp_each(*ends, shares, True)
        if how == self.CLOSEST:  # each way's angles are read as XYZ, whatever the handle's rotate order
            apart = [MaMatrix.apart_each(way, start + shares[:, None] * by[each]) for way in (near, far)]
            longer, room = apart[1] < apart[0] - 1e-9, np.minimum(room, (apart[1] - apart[0]) / 2.0 / np.clip(np.minimum(shares, 1.0 - shares), 1e-6, None))
        else:
            longer = (across < 0.0) == (how == self.POSITIVE)
        return np.where(longer[:, None, None], far, near), longer | (np.abs(across) < self.HALF), np.where(longer, -1.0, room)

    @staticmethod
    def _about(size: Any, shear: Any, turn: Any, move: Any, sized: Any, turned: Any, sized_on: Any = 0.0, turned_on: Any = 0.0) -> Any:
        """The frames of these parts, a row (of *turn*, a 3 x 3) each, *sized* and *turned* about
        those points, each of which is moved on by so much."""
        xy, xz, yz = np.moveaxis(np.asarray(shear, "f8"), -1, 0)
        slant = np.tile(np.eye(3), (len(turn), 1, 1))
        slant[:, 1, 0], slant[:, 2, 0], slant[:, 2, 1] = xy, xz, yz
        slant, out = np.atleast_2d(size)[:, :, None] * slant, np.tile(np.eye(4), (len(turn), 1, 1))
        between = sized + sized_on - turned - np.einsum("i,nij->nj", sized, slant)
        out[:, :3, :3] = slant @ turn
        out[:, 3, :3] = np.einsum("nj,njk->nk", between, turn) + turned + turned_on + move
        return out

    #: What of its handle, and of the node itself, only stands still in what carries alike
    #: (:meth:`unplain`).
    HELD, OWN = ("rotatePivot", "scalePivot", "shear", "rotateAxis", "jointOrient", "inheritsTransform"), ("relative", "angleInterpolation", "geomMatrix", "weightedCompensationMatrix")

    def unplain(self, values: MaEval, shared: bool = True) -> str:
        """What keeps a share of it from being that share of a move, a turn and a size about its
        handle's pivots on any frame, as a person knows it: what a handle Maya's own tools made
        does, and all another app need work out; empty where nothing does. Which way round a turn
        goes is asked only where a part of one is taken (*shared*)."""
        three, handle = (lambda plug: np.array(values.three(self.handle, plug))), self.handle
        plays = [plug for node, held in ((handle, self.HELD), (self.node, self.OWN)) for plug in node.sources if plug.startswith(held)]
        if plays:
            return f"{plays[0].split('[')[0]} plays"
        given = [plug for plug in (*self.WHOLE, "rotateAxis", "shear") if np.abs(three(plug)).max() > 1e-9]
        if given:
            return f"{given[0]} on its handle"
        if self.least(values) < 0.0:  # a turn too, read off a matrix
            return "a size below nothing on its handle"
        size, shear, turn, _move = MaMatrix.parts(self.rests)
        if self.relative and not np.allclose(self.rests, MaMatrix.IDENTITY, rtol=0.0, atol=1e-9) or np.abs(np.subtract(size, 1.0)).max() > 1e-6 or np.abs(shear).max() > 1e-6 or np.abs(three("rotatePivot")).max() > 1e-9 and not self._unturned(turn):
            return "how its handle stood as it was bound"
        return "" if not shared or self.turns_near(values) else "the way round its handle turns"

    #: What of its handle is asked as the file plays: how it is turned, how it is sized.
    PLAYED = ("rotate", "scale")

    @staticmethod
    def _curves(values: MaEval, handle: MaNode, plug: str) -> Tuple[Dict[int, MaNode], bool]:
        """``({axis: the key curve that gives it}, whether anything else gives one)`` of the three of *plug*."""
        fed = {at: held[0] for at, axis in enumerate(values.AXES) for held in (values.source(handle, f"{plug}{axis}"),) if held is not None}
        curves = {at: node for at, node in fed.items() if node.type.startswith("animCurve")}
        return curves, len(curves) < len(fed)

    def _given(self, values: MaEval, plug: str) -> Any:
        """The three of *plug* of its handle, a row each: now, and, where anything but key curves of its own gives
        them (a layer, a constraint, a formula, another node), at the frames the file plays that tell whether a share of
        it goes another way round, or a size below nothing (``MaTextScene.given``). A few passes over the frames look at every such handle of the scene."""
        if (self.handle.id, "given") not in values.still:
            from pythontk.file_utils.ma_file.ma_scene import MaTextScene

            by: Dict[int, List[MaCluster]] = {self.handle.id: [self]}
            for held in (self.of(values, node) for node in values.scene.nodes.values() if node.type in self.KINDS and node is not self.node):
                if held is not None:
                    by.setdefault(held.handle.id, []).append(held)
            others = [held for held in by.values() if any(self._curves(values, held[0].handle, name)[1] for name in self.PLAYED)]
            told = MaTextScene(values.scene, values).given([held[0].handle for held in others], self.PLAYED, lambda index, rows: self._room(values, others[index], rows))
            values.still.update({(uid, "given"): {} for uid in by})
            values.still.update({(held[0].handle.id, "given"): rows for held, rows in zip(others, told)})
        return np.array([values.three(self.handle, plug), *values.still[self.handle.id, "given"].get(plug, ())], "f8")

    @classmethod
    def _room(cls, values: MaEval, clusters: Sequence["MaCluster"], given: Any) -> Any:
        """How far each row of *given*, the turn and the size (:attr:`PLAYED`) of the one handle of *clusters*, may go before
        a share of one of them goes a way round no frame tells (:meth:`_ways`), and a size below nothing: as far as
        it likes of what a row does already, which no other need tell."""
        turns, sizes = np.asarray(given, "f8").transpose(1, 0, 2)
        order, sides = int(values.number(clusters[0].handle, "rotateOrder")), [held for held in clusters if held._shorter(values)]
        rooms = [held._ways(values, MaMatrix.parts(held.rests)[2], turns, order, cls.SHARES)[2].reshape(len(turns), -1).min(axis=1) for held in sides]
        turned, sized = (np.min([room for room in told if room.min() >= 0.0] or [np.full(len(turns), np.inf)], axis=0) for told in (rooms, [sizes.min(axis=1)]))
        return np.stack((turned, sized), axis=1)

    def least(self, values: MaEval) -> float:
        """The least size its handle has along an axis, now, at a key, or as the file plays."""
        curves = self._curves(values, self.handle, "scale")[0]
        return min([*self._given(values, "scale").ravel().tolist(), *(y for curve in curves.values() for y in values.curve(curve).ys)])

    @staticmethod
    def _unturned(turn: Matrix) -> bool:
        return bool(np.allclose(turn, MaMatrix.IDENTITY, rtol=0.0, atol=1e-9))

    def pivots(self, values: MaEval) -> Tuple[Any, Any, Any, Any]:
        """``(the point it turns about, the one it sizes about, how far this is moved, how far that)``
        of a handle that carries plainly (:meth:`unplain`), told from where that rests: of the
        last two a share takes its square (:attr:`SQUARED`)."""
        turned, sized, sized_on, turned_on = (np.array(values.three(self.handle, plug)) for plug in ("rotatePivot", "scalePivot", *self.SQUARED))
        return turned, sized, sized_on, turned_on @ np.reshape(MaMatrix.parts(self.rests)[2], (4, 4))[:3, :3].T

    def stands_in(self, values: MaEval) -> Optional[Matrix]:
        """The still frame its handle's own channels count from in what that hangs under;
        ``None`` where something plays it."""
        plug = "offsetParentMatrix"
        return None if any(held.startswith(plug) for held in self.handle.sources) else values.matrix(self.handle, plug)

    #: The shares of a turn that tell which way round all of them go.
    SHARES = np.linspace(0.1, 0.9, 9)

    def _shorter(self, values: MaEval) -> bool:
        """Whether a share of its handle's turn may go the shorter way round alone, by its *Angle Interpolation*."""
        return int(values.number(self.node, "angleInterpolation", self.KINDS[self.node.type][1])) in (self.CLOSEST, self.SHORTEST)

    def turns_near(self, values: MaEval) -> bool:
        """Whether each share of its handle's turn goes the shorter way round, and one is, on every frame the
        file plays (``MaTextScene.span``), as far as that says what turns it: told by its frame, it goes no
        other in another app. A curve may turn it past there between two frames, where neither app plays it."""
        from pythontk.file_utils.ma_file.ma_scene import MaTextScene

        if not self._shorter(values):
            return False
        told, (curves, others) = self._given(values, "rotate"), self._curves(values, self.handle, "rotate")
        clocked, driven = ({at: curve for at, curve in curves.items() if values.in_time(curve) is timed} for timed in (True, False))
        frames = values.stirs(self.handle, *MaTextScene(values.scene, values).span())[0] if clocked and not others else []
        inputs = [x for curve in map(values.curve, driven.values()) for a, b in zip(curve.xs, (*curve.xs[1:], curve.xs[-1])) for x in np.linspace(a, b, 8, False).tolist()]
        poses = np.concatenate([np.tile(told[0], (len(frames) + len(inputs), 1)), told])
        for at, curve in clocked.items():
            poses[: len(frames), at] = values.played(curve, frames) if frames else ()
        for at, curve in driven.items():
            poses[len(frames) : len(frames) + len(inputs), at] = values.curve(curve).at_each(inputs)
        rest, order = MaMatrix.parts(self.rests)[2], int(values.number(self.handle, "rotateOrder"))
        poses = np.unique(poses[np.abs(poses - MaMatrix.euler(rest)).max(axis=1) > self.CLOSE], axis=0)
        key, asked = (self.node.id, "turns_near"), (tuple(rest), order, poses.tobytes())
        if values.still.get(key, ((), False))[0] != asked:
            values.still[key] = asked, not len(poses) or not self._ways(values, rest, poses.tolist(), order, self.SHARES)[1].any()
        return values.still[key][1]

    def shares_evenly(self, values: MaEval) -> bool:
        """Whether a share of it takes a point that share of the straight way there, on every
        frame, and none of it takes one nowhere: its handle moves and sizes, and stands turned as
        it was bound. A share of a turn goes along the arc (measured in Maya 2025)."""
        three, handle = (lambda plug: np.array(values.three(self.handle, plug))), self.handle
        if any(plug.startswith(("rotate", "offsetParentMatrix", *self.HELD)) for plug in handle.sources) or any(plug.startswith(self.OWN[-1]) for plug in self.node.sources):
            return False
        if any(np.abs(three(plug)).max() > 1e-9 for plug in (*self.WHOLE, *self.SQUARED, "shear")):
            return False
        rests = MaMatrix.parts(self.rests)
        near = lambda one, other: np.allclose(one, other, rtol=0.0, atol=1e-5)  # noqa: E731
        if np.abs(rests[1]).max() > 1e-6 or not near(self._turned(values, rests[2], np.array((0.25, 0.5, 0.75, 1.0))), np.reshape(rests[2], (4, 4))[:3, :3]):
            return False
        space, over = MaMatrix.IDENTITY, self.handle.parents[:1]
        if not self.relative:
            bound = self.bound_to(values)[0]
            if over and self._moves(values, values.scene.nodes[over[0]]) and (bound is None or [bound.id] != over):
                return False
            space = values.under(handle)
        (none,) = self._about(rests[0], np.zeros((1, 3)), np.reshape(rests[2], (1, 4, 4))[:, :3, :3], rests[3], *map(three, ("scalePivot", "rotatePivot")))
        off = np.reshape(self.before, (4, 4)) @ none @ np.reshape(space, (4, 4))
        return near(off[:3, :3], np.eye(3)) and bool(np.abs(off[3, :3]).max() < 1e-5 * max(1.0, *map(abs, rests[3])))

    def bound_to(self, values: MaEval) -> Tuple[Optional[MaNode], bool]:
        """``(the transform it is bound to, whose own move carries nothing, or None, whether its
        place as it was bound is that or one the file states)``."""
        source = values.source(self.node, "bindPreMatrix")
        if source is None:
            return None, True
        return (source[0], True) if source[1].startswith("worldInverseMatrix") else (None, False)

    def held_by(self, values: MaEval) -> Tuple[MaNode, ...]:
        """The transforms whose places make its own: its handle, what that hangs under, and what
        it is bound to."""
        over = [values.scene.nodes[uid] for uid in self.handle.parents[:1]]
        return (self.handle, *over, *filter(None, self.bound_to(values)[:1]))

    def stays(self, values: MaEval) -> bool:
        """Whether a point it takes nothing of stands still on every frame: what the handle
        hangs under carries nothing, or is what the cluster is bound to, or never moves; any of
        a ``softMod``'s does (measured in Maya 2025)."""
        if self.relative or self.falloff is not None:
            return True
        bound, over = self.bound_to(values)[0], self.handle.parents[:1]
        if bound is not None:
            return [bound.id] == over
        if over and self._moves(values, values.scene.nodes[over[0]]):
            return False
        return MaMatrix.alike(MaMatrix.inverse(self.before), values.under(self.handle))

    @staticmethod
    def _moves(values: MaEval, node: Optional[MaNode]) -> bool:
        """Whether anything moves *node* or what it hangs under."""
        while node is not None:
            if any(plug.startswith(values.PLACES) for plug in node.sources):
                return True
            node = values.scene.nodes[node.parents[0]] if node.parents else None
        return False

    def _beside(self, values: MaEval, owner: MaNode) -> Optional[Matrix]:
        """Where the transform *owner* stands in what the handle hangs under, where that is one
        wherever the two go; ``None`` of two that go apart."""
        nodes, lines = values.scene.nodes, []
        for uid in (owner.id, next(iter(self.handle.parents), None)):
            lines.append([])
            while uid is not None:
                lines[-1].append(uid)
                uid = next(iter(nodes[uid].parents), None)
        apart = [nodes[uid] for line, other in (lines, lines[::-1]) for uid in line if uid not in other]
        if any(plug.startswith(values.PLACES) for node in apart for plug in node.sources) or not all(values.get(node, "inheritsTransform") for node in apart):
            return None
        return MaMatrix.mul(values.world(owner), MaMatrix.inverse(values.world(nodes[lines[1][0]])) if lines[1] else MaMatrix.IDENTITY)

    def into(self, values: MaEval, owner: MaNode, index: int = 0) -> Optional[Matrix]:
        """What takes a point of its geometry *index*, which the transform *owner* draws, into the
        handle's frame as it was bound, where that is one wherever *owner* goes: it counts from
        where that stood then (:meth:`bound_at`), *relative* from where it is in what the handle
        hangs under, or from as it stands (:meth:`count`). ``None`` elsewhere."""
        geometry, before = (values.source(self.node, plug) for plug in (f"geomMatrix[{index}]", "bindPreMatrix"))
        stated = values.matrix(self.node, f"geomMatrix[{index}]")
        if self.relative:
            stands = self._beside(values, owner) if geometry is None else None
            known = stands is not None and MaMatrix.alike(stated, stands)
        elif geometry is None:
            known = before is None or before[1].startswith("worldInverseMatrix") and not self._moves(values, before[0])
        else:
            by = before[0] if before is not None and before[0].type == "multMatrix" else None
            back = by and [plug for plug in by.sources if plug.startswith("matrixIn")] == ["matrixIn[0]"] and values.source(by, "matrixIn[0]")
            known = back and back[0] is geometry[0] is owner and back[1].startswith("worldInverseMatrix") and geometry[1].startswith("worldMatrix")
        return MaMatrix.mul(stated, self.before) if known else None

    def bound_at(self, values: MaEval, owner: MaNode, index: int = 0) -> Optional[Matrix]:
        """Where the transform *owner* stood as its geometry *index* was bound, where it has gone
        from there or goes: Maya still counts from there alone, so a point goes as far again as
        *owner* has (measured in Maya 2025). ``None`` where it is counted from as it stands."""
        if self.relative or values.source(self.node, f"geomMatrix[{index}]") is not None:
            return None
        stated = values.matrix(self.node, f"geomMatrix[{index}]")
        return stated if self._moves(values, owner) or not MaMatrix.alike(stated, values.world(owner)) else None

    @staticmethod
    def count(ma: MaText, node: MaNode, owner: MaNode, into: Matrix, stands: Optional[Matrix] = None, index: int = 0) -> None:
        """Have the cluster *node* take a point of its geometry *index*, which the transform
        *owner* draws, *into* its handle's frame: from where *owner* *stands* (of a *relative*
        one, in what the handle hangs under), or, where it moves (``None``), wherever it is."""
        if stands is not None:
            ma.put(node, f"gm[{index}]", *stands, kind="matrix")
            ma.put(node, "pm", *MaMatrix.mul(MaMatrix.inverse(stands), into), kind="matrix")
            return
        by = ma.make("multMatrix", f"{node.name}_counts#")
        ma.wire(owner, "wm", node, f"gm[{index}]")
        ma.wire(owner, "wim", by, "i[0]")
        ma.put(by, "i[1]", *into, kind="matrix")
        ma.wire(by, "o", node, "pm")

    @classmethod
    def make(cls, ma: MaText, name: str, handle: MaNode, relative: bool = False, kind: str = "cluster") -> MaNode:
        """A cluster called *name*, or a ``softMod`` (*kind*), that the transform *handle* carries by,
        its handle's shape under it, wired as Maya's tool wires one: it takes nothing yet."""
        node = ma.make(kind, name)
        named = handle.name if handle.name.endswith("Handle") else f"{handle.name}Handle"  # beside what the handle draws, called as it is
        shape = ma.make(cls.KINDS[kind][0], f"{named}Shape", handle, 'setAttr ".ihi" 0', 'setAttr -k off ".v"')
        if handle.values.get("rotatePivot"):  # where its icon is drawn
            ma.put(shape, "or", *handle.values["rotatePivot"], kind="double3")
        if relative:
            ma.put(node, "rel", True)
        ma.wire(handle, "wm", node, "ma")
        ma.wire(shape, "x", node, "x")
        return node

    def moved(self, values: MaEval, points: Any, shares: Any, index: int = 0, given: Any = None) -> Optional[Any]:
        """Where *points* (a row each, of the geometry *index*, in its own space) stand, each
        taken by its one of *shares*; ``None`` where only Maya knows. It counts them from where
        its geometry stood as the cluster was made, wherever that has gone since. *given*: which of
        them it is given (``MaFalloff.shares``)."""
        geometry, points = np.reshape(values.matrix(self.node, f"geomMatrix[{index}]"), (4, 4)), np.asarray(points, "f8")
        through = lambda rows, frame: rows @ frame[:3, :3] + frame[3, :3]  # noqa: E731
        world, back = through(points, geometry), np.linalg.inv(geometry)
        if self.falloff is not None:
            shares = shares * self.falloff.shares(world, given)
        apart, which = np.unique(np.asarray(shares, "f8"), return_inverse=True)
        frames = self.frames(values, apart)
        if frames is None:
            return None
        steps = frames[which.ravel()]
        moved = through(np.einsum("ni,nij->nj", world, steps[:, :3, :3]) + steps[:, 3, :3], back)
        return moved if self.falloff is None else np.where((shares != 0.0)[:, None] & np.array(self.falloff.along), moved, points)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

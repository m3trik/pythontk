# !/usr/bin/python
# coding=utf-8
"""A scene file's nodes: where each stands, how it moves, where it stood when bound.

Every format places a node by the same terms (a move, a turn about its own axes between two
fixed ones, a size, pivots) and keys them by curves. :class:`PlacedNodes` is that, with what
each format states filled in by its reader: :class:`pythontk.FbxNodes` and
:class:`pythontk.MaNodes`. So a host stands and plays what it made of a file by one set of
rules, whichever the file was.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.math_utils.key_curve import KeyCurve


class NodeChannel:
    """One number of a node over time: a :class:`pythontk.KeyCurve` on the reader's frames."""

    def __init__(self, curve: KeyCurve):
        self.curve = curve
        self.times = np.array([key.time for key in curve.keys], dtype=np.float64)
        self.values = np.array([key.value for key in curve.keys], dtype=np.float64)
        self.repeats = (curve.pre_infinity, curve.post_infinity) != ("constant", "constant")
        self._straight = np.array([key.interpolation == "linear" for key in curve.keys], dtype=bool)

    def holds(self) -> bool:
        """Whether every key has one value, as near as 32 bits keep it."""
        values = self.values
        return len(values) < 2 or float(np.ptp(values)) <= 1e-6 * max(1.0, float(np.abs(values).max()))

    def bends(self, i: int) -> bool:
        """Whether the span after key *i* eases."""
        return self.curve.keys[i].interpolation == "bezier"

    def baked(self, fps: float) -> bool:
        """Whether straight lines between its keys are the curve itself: a key on every
        frame, or nothing but straight spans."""
        if self.repeats or len(self.times) < 2:
            return not self.repeats
        return not ((np.diff(self.times) > 1.001) & ~self._straight[:-1]).any()

    def key_curve(self, fps: float, offset: float = 0.0) -> KeyCurve:
        """The curve with its tangents and steps, *offset* frames on."""
        return self.curve.with_keys_moved(range(len(self.times)), offset) if offset else self.curve

    def sample(self, at: Any) -> Any:
        """Its value at each of the frames *at*."""
        at = np.asarray(at, dtype=np.float64)
        if not len(self.times):
            return np.zeros(len(at))
        if self._straight.all() and not self.repeats:
            return np.interp(at, self.times, self.values)
        return np.array([self.curve.evaluate(float(t)) for t in at])


class PlacedNodes:
    """The nodes of one file, each one's place and motion.

    Matrices are 4 x 4 arrays that move a column of coordinates, in the file's own axes and
    unit (:attr:`upright` takes them to meters, Z up).

    A node holds ``uid``, ``name``, ``kind`` (``Null``, ``Mesh``, ``Camera``, ``Light`` or a
    joint's), ``parent``, ``children``, ``is_joint``, ``keeps_size`` (it sets its parent's
    scale aside), ``geometry_id`` and ``material_ids``.
    """

    #: The settings that move a node, by the format's names: its move, its turn (degrees), its size.
    MOVES: Tuple[str, str, str] = ("translate", "rotate", "scale")

    def __init__(self) -> None:
        self.nodes: Dict[int, Any] = {}
        #: Where a node stood when a skin was bound to it, in the file's space.
        self.binds: Dict[int, Any] = {}
        #: The joints a skin is bound to.
        self.linked: set = set()
        #: Where each skinned mesh's node stood then.
        self.skins: Dict[int, Any] = {}
        self.upright: Any = np.eye(4)
        #: The frames a second its times are told in, what it counts time in, a second, and
        #: the file's own frames a second.
        self.fps = self.ticks = self.own_fps = 24.0
        self._rest: Dict[int, Any] = {}
        self._bound: Dict[int, Any] = {}
        self._loose: Dict[int, bool] = {}

    # ------------------------------------------------------------ what a format fills in
    def setting(self, uid: int, name: str) -> Any:
        """Node *uid*'s setting *name* as a vector."""
        raise NotImplementedError

    def order(self, uid: int) -> str:
        """The axes node *uid* turns about, in order."""
        return "XYZ"

    def axes(self, uid: int) -> Tuple[Optional[Any], Optional[Any]]:
        """The fixed turns after and before node *uid*'s own, as matrices; ``None`` for none."""
        return None, None

    def pivots(self, uid: int) -> Tuple[Any, Any, Any, Any]:
        """What node *uid* turns about and how far that is moved, then the same of its size."""
        return (np.zeros(3),) * 4

    def shown(self, uid: int) -> bool:
        """Whether node *uid* is switched on."""
        return True

    def drawn(self, uid: int) -> Any:
        """What moves the thing node *uid* draws and nothing under it, where a camera and a
        light look down their own -Z."""
        return np.eye(4)

    def girth(self, uid: int) -> Optional[float]:
        """How wide a joint is drawn; ``None`` where nothing says."""
        return None

    def takes(self) -> List[str]:
        """The file's takes, in its order."""
        return []

    def curves(self, take: str) -> Dict[int, Dict[str, Dict[int, Any]]]:
        """What *take* keys: ``{node: {setting: {component: curve}}}``."""
        return {}

    def lens(self, uid: int, curves: Mapping[int, Mapping[str, Any]]) -> Dict[str, Tuple[Any, float]]:
        """What *curves* key of camera *uid*: ``focal`` (millimeters) and ``focus`` (the
        file's units), each as its curve and what that is times."""
        return {}

    # ------------------------------------------------------------------ places
    @staticmethod
    def moved(by: Any) -> Any:
        """Moves along the three axes, as matrices."""
        by = np.atleast_2d(np.asarray(by, dtype=np.float64))
        place = np.broadcast_to(np.eye(4), (len(by), 4, 4)).copy()
        place[:, :3, 3] = by
        return place

    @staticmethod
    def sized(by: Any) -> Any:
        """Sizes along the three axes, as matrices."""
        by = np.atleast_2d(np.asarray(by, dtype=np.float64))
        place = np.broadcast_to(np.eye(4), (len(by), 4, 4)).copy()
        for axis in range(3):
            place[:, axis, axis] = by[:, axis]
        return place

    @staticmethod
    def turned(degrees: Any, order: str = "XYZ") -> Any:
        """Turns about the axes of *order*, the first of them first, as matrices."""
        angles = np.radians(np.atleast_2d(np.asarray(degrees, dtype=np.float64)))
        place = np.broadcast_to(np.eye(4), (len(angles), 4, 4))
        for letter in order:
            axis = "XYZ".index(letter)
            a, b = (axis + 1) % 3, (axis + 2) % 3
            turn = np.broadcast_to(np.eye(4), (len(angles), 4, 4)).copy()
            cos, sin = np.cos(angles[:, axis]), np.sin(angles[:, axis])
            turn[:, a, a], turn[:, a, b], turn[:, b, a], turn[:, b, b] = cos, -sin, sin, cos
            place = turn @ place
        return place

    def swings(self, uid: int) -> bool:
        """Whether turning or sizing node *uid* moves the point it stands at."""
        pivot, _shift, hinge, slide = self.pivots(uid)
        return any(float(np.abs(off).max()) > 1e-6 for off in (pivot, hinge, slide))

    def local(self, uid: int, moves: Optional[Mapping[str, Any]] = None) -> Any:
        """Node *uid* over its parent: ``(4, 4)`` at rest, or ``(n, 4, 4)`` with
        *moves*, ``{setting: (n, 3), ...}`` (:meth:`sampled`)."""
        if moves is None and uid in self._rest:
            return self._rest[uid]
        move, turn, size = ((moves or {}).get(name, self.setting(uid, name)) for name in self.MOVES)
        pivot, shift, hinge, slide = self.pivots(uid)
        after, before = self.axes(uid)
        place = self.moved(np.atleast_2d(move) + shift + pivot)
        if after is not None:
            place = place @ after
        place = place @ self.turned(turn, self.order(uid))
        if before is not None:
            place = place @ before
        place = place @ self.moved(slide + hinge - pivot) @ self.sized(size) @ self.moved(-hinge)
        if moves is not None:
            return place
        self._rest[uid] = place[0]
        return place[0]

    def _hung(self, uid: int, above: Any, size: Any, local: Any = None) -> Any:
        """Node *uid* where it rests under a parent that stands at *above* with a
        *size* of its own, which a node that keeps its size sets aside: its place is
        still measured in it. *local* is its place over that parent, as it rests
        when None."""
        local = self.local(uid) if local is None else local
        place = above @ local
        if self.nodes[uid].keeps_size:
            place[:3, :3] = above[:3, :3] / np.where(size == 0, 1.0, size) @ local[:3, :3]
        return place

    def world(self, uid: int) -> Any:
        """Where node *uid* rests in the file's space."""
        above = self.nodes[uid].parent
        if above is None:
            return self.local(uid)
        return self._hung(uid, self.world(above), self.setting(above, self.MOVES[2]))

    def bound(self, uid: int) -> Any:
        """Where node *uid* stood when its skeleton was bound: as the file states
        it, else as it rests over what it hangs from. A joint with nothing bound
        at it or under it was held at no size: it stands at none of its own."""
        if uid not in self._bound:
            above = self.nodes[uid].parent
            place = self.binds.get(uid)
            if place is None:
                local = self.local(uid, {self.MOVES[2]: np.ones((1, 3))})[0] if self._unbound(uid) else self.local(uid)
                place = local if above is None else self._hung(uid, self.bound(above), self._bound_size(above), local)
            self._bound[uid] = place
        return self._bound[uid]

    def _unbound(self, uid: int) -> bool:
        """Whether node *uid* is a joint with nothing bound at it or under it."""
        if uid not in self._loose:
            node = self.nodes[uid]
            self._loose[uid] = (
                node.is_joint and uid not in self.binds and not any(self._holds_bound(child) for child in node.children)
            )
        return self._loose[uid]

    def _holds_bound(self, uid: int) -> bool:
        """Whether the file states where node *uid*, or one under it, was bound."""
        return uid in self.binds or any(self._holds_bound(child) for child in self.nodes[uid].children)

    def _bound_size(self, uid: int) -> Any:
        """The size of node *uid*'s own when its skeleton was bound."""
        above = self.nodes[uid].parent
        if uid not in self.binds:
            return np.ones(3) if self._unbound(uid) else self.setting(uid, self.MOVES[2])
        turn = self.binds[uid][:3, :3]
        if above is not None:
            over = self.bound(above)[:3, :3]
            if self.nodes[uid].keeps_size:
                over = over / self._bound_size(above)
            if abs(np.linalg.det(over)) > 1e-12:
                turn = np.linalg.inv(over) @ turn
        size = np.linalg.norm(turn, axis=0)
        return np.where(size == 0, 1.0, size)

    # ------------------------------------------------------------------ motion
    def sampled(self, uid: int, moves: Mapping[str, Mapping[int, Any]], at: Sequence[float]) -> Dict[str, Any]:
        """Node *uid*'s :attr:`MOVES` at each of the times *at* (``(n, 3)`` each),
        *moves* its curves in a take and the rest as the node rests."""
        out = {}
        for prop in self.MOVES:
            values = np.repeat(self.setting(uid, prop)[None, :], len(at), axis=0)
            for axis, channel in (moves.get(prop) or {}).items():
                values[:, axis] = channel.sample(at)
            out[prop] = values
        return out

    def frames(self, channels: Iterable[Any], fps: float) -> Any:
        """The times at which straight lines play *channels* as the file does:
        every key, and every frame a curve eases, steps or turns over between."""
        step, at = self.ticks / fps, []
        for channel in channels:
            at.append(channel.times)
            wide = np.flatnonzero(np.diff(channel.times) > step * 1.001) if len(channel.times) > 1 else ()
            for i in wide:
                if channel.values[i] == channel.values[i + 1] and not channel.bends(i):
                    continue
                first, last = channel.times[i] / step, channel.times[i + 1] / step
                between = np.arange(np.floor(first + 1.001), np.ceil(last - 1e-3)) * step
                at.append(np.round(between).astype(channel.times.dtype))
        return np.unique(np.concatenate(at)) if at else np.zeros(0)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

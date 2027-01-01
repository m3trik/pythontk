# !/usr/bin/python
# coding=utf-8
"""What was worked out, stated in a ``.ma``: a mesh from its numbers, what it is bound to
and how it rests, values as key curves, moving points as the shapes of one blend shape, the
faces a material is on as a group of them.

For whoever worked a scene out and writes it down: another app stating its own, or Maya
itself stating what no reader of the text can work out.
"""

import math
from typing import Any, Callable, Collection, Container, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_cluster import MaCluster
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_lattice import MaLattice
from pythontk.file_utils.ma_file.ma_math import MaMatrix, Matrix
from pythontk.file_utils.ma_file.ma_nurbs_surface import MaNurbsSurface
from pythontk.file_utils.ma_file.ma_shape_weights import MaShapeWeights
from pythontk.file_utils.ma_file.ma_shapes import MaMesh, MaSkin
from pythontk.file_utils.ma_file.ma_surface import MaSurface
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText, MaWords
from pythontk.math_utils.key_curve import KeyCurve
from pythontk.math_utils.point_motion import PointMotion


class MaParts:
    """Writes parts of a scene into one of text, as Maya itself states them."""

    #: How far a point played as shapes may stand from its sample, of the mesh's size.
    NEAR = 1e-5
    #: The curve that keys each kind of value; a number's is ``animCurveTU``.
    CURVES = {"distance": "animCurveTL", "angle": "animCurveTA", "time": "animCurveTT"}
    #: Each word of a ``KeyCurve`` as an ``animCurve`` holds it: past its ends, and its tangents.
    INFINITY = {"constant": 0, "linear": 1, "cycle": 3, "cycle_offset": 4, "oscillate": 5}
    FIXED, LINEAR = 1, 2
    TANGENTS = {"linear": 2, "step": 5, "stepnext": 17}
    #: Each word of a record's key (``ShotTransfer.KEY_INTERPOLATIONS``), into it and out of it.
    INTERPOLATIONS = {"step": (2, 5), "linear": (2, 2), "smooth": (18, 18)}

    def __init__(self, scene: MaText):
        self.scene = scene
        self._surfaces: Dict[int, MaNurbsSurface] = {}  # {a shape's id: the surface it is}
        self._posed: List[Tuple[MaNode, List[Tuple[MaNode, Optional[int], Any]]]] = []  # each bind pose, and each member's (it, which it hangs under, where it rests over that)

    # ------------------------------------------------------------------ words
    @staticmethod
    def floats(rows: Any) -> List[str]:
        """*rows* in the fewest digits that give each number back."""
        rows = np.asarray(rows)
        if rows.dtype == np.float32:
            return [f"{v:.9g}" for v in rows.ravel().tolist()]
        return [repr(v) for v in rows.ravel().tolist()]

    @staticmethod
    def ints(rows: Any) -> List[str]:
        return list(map(str, np.asarray(rows).ravel().tolist()))

    def matrix(self, node: MaNode, plug: str, rows: Any) -> None:
        """Set *plug* to a matrix of four rows, each axis and the place one, as Maya's are."""
        self.scene.put(node, plug, *np.asarray(rows, "f8").ravel().tolist(), kind="matrix")

    @staticmethod
    def spans(word: str, at: Any) -> str:
        """The components *word* numbered *at*, counted, each run as one."""
        at = np.asarray(at)
        if not len(at):
            return "0"
        breaks = np.flatnonzero(np.diff(at) > 1)
        runs = zip(at[np.concatenate(([0], breaks + 1))].tolist(), at[np.concatenate((breaks, [len(at) - 1]))].tolist())
        said = [f'"{word}[{a}]"' if a == b else f'"{word}[{a}:{b}]"' for a, b in runs]
        return f"{len(said)} {' '.join(said)}"

    #: ``{a shape whose points deformers move: (the plug one reads them off as they rest, what a
    #: point is called)}``.
    OWN = {"mesh": ("o", "vtx"), "nurbsCurve": ("l", "cv"), "bezierCurve": ("l", "cv"), "nurbsSurface": ("l", "cv"), "lattice": ("lo", "pt")}

    def points(self, held: MaNode, at: Any) -> str:
        """The points numbered *at*, counted, of the shape *held*, as :meth:`spans` spells them."""
        surface = self._surfaces.get(held.id)
        if held.type != "lattice" and surface is None:
            return self.spans(self.OWN[held.type][1], self._once(held, at)[0])
        said = surface.spans(surface.own[np.asarray(at)]) if surface is not None else MaLattice.spans(np.asarray(at).tolist(), MaLattice.read(held.values["cached"][1])[0])
        return " ".join([str(len(said)), *(f'"{word}"' for word in said)])

    def _once(self, held: MaNode, at: Any, *rows: Any) -> List[Any]:
        """``[*at*, points of the shape *held* by their numbers, *rows*, each a row for each of them]``
        less those that are a curve's first again, where it comes round: in Maya a target that names one
        moves the point twice, and a cluster on two of four points takes the whole curve (measured in 2025)."""
        words = held.values["cached"][1] if self.scene.is_a(held, "nurbsCurve") and isinstance(held.values.get("cached"), tuple) else ()
        at = np.asarray(at)
        kept = at < int(words[1]) if len(words) > 2 and int(words[2]) == MaNurbsSurface.PERIODIC else np.ones(len(at), bool)
        return [np.asarray(row)[kept] for row in (at, *rows)]

    def surface(self, surface: MaNurbsSurface, held: MaNode, *bent: MaNode) -> None:
        """State *surface* as what the ``nurbsSurface`` *held* is, by which its points, and those of each
        of *bent*, which show it bent, are counted from now on (:meth:`points`, :meth:`counted`)."""
        self._surfaces.update((shape.id, surface) for shape in (held, *bent))
        self.scene.put(held, "cc", *surface.words(), kind="nurbsSurface")

    def counted(self, held: MaNode, rows: Any) -> Any:
        """*rows*, one of each point of the shape *held*, as Maya counts those by their numbers: a
        point of a surface that comes round is there twice, and what a deformer holds of it too."""
        surface = self._surfaces.get(held.id)
        return rows if surface is None else [rows[at] for at in surface.folded]

    def moved(self, node: MaNode) -> None:
        """Have Maya add the moves *node* says of its points to what something else gives them
        (``MaMesh.takes``)."""
        if node.type in MaMesh.SWITCHED and not node.values.get("tweak"):
            self.scene.put(node, "tweak", True)

    # ------------------------------------------------------------------ values
    @staticmethod
    def steps(values: Any) -> Any:
        """Where *values* are keyed: each end of every step, and nothing between two that
        are one; empty where they all are."""
        values = np.asarray(values, "f8")
        step = np.abs(np.diff(values)) > 1e-9 * np.maximum(np.abs(values[1:]) + np.abs(values[:-1]), 0.1)
        return np.flatnonzero(np.concatenate((step, [False])) | np.concatenate(([False], step)))

    def play(
        self,
        node: MaNode,
        plug: str,
        frames: Sequence[float],
        values: Any,
        kind: str = "",
        name: str = "",
        keys: Sequence[KeyCurve] = (),
    ) -> bool:
        """Key *plug* by *values*, one at each of *frames*: by the keys that play them where
        *keys* has them, else as straight lines between them.

        Parameters:
            kind: The curve's node type, which says what its values are (by default what
                *plug* holds: a length, an angle, a number).
            name: What the curve is called (the node's and the plug's names otherwise).
            keys: The curves as they were set that may play *plug*, on the file's frames, in
                any unit. The one that does lands whole, its keys, tangents and steps
                (``KeyCurve.land``); where several do together, *values* are fit at their keys.
                With no *frames*, *values* is the one value *plug* holds, and a curve that
                holds one keeps its keys.

        Returns:
            Whether it was keyed; a *plug* whose values are one, and no curve keys, is left alone.
        """
        attr = MaText.leaf(self.scene.canon(node, plug) or plug)
        kind = kind or self.curves_as(node, attr)
        name = name or f"{node.name}_{plug}"

        def write(_index: int, stated: KeyCurve) -> bool:
            if not self.can_key(stated):
                return False
            curve = self.scene.make(kind, name)
            self.scene.wire(curve, "o", node, plug)
            return self.key(curve, stated)

        sources = [(index, curve) for index, curve in enumerate(keys) if curve.keys]
        if not len(frames):
            times = [time for _index, curve in sources for time in curve.times()] or [0.0]
            frames, values = [min(times), max(times) + 1.0], [values[0]] * 2
        if (self.scene.row(node, attr) or ("", ""))[1] in MaEval.COUNTED:  # it rounds what a curve gives it
            if any(write(0, moved) for _index, curve in sources for moved in curve.on_whole_numbers(frames, values)):
                return True
        if sources and KeyCurve.land(sources, [(0, True, frames, values)], write)[0]:
            return True
        at = self.steps(values)
        if not len(at):
            return False
        curve = self.scene.make(kind, name, None, 'setAttr ".tan" 2', 'setAttr ".wgt" no')
        values = np.asarray(values, "f8")
        words = [word for i in at.tolist() for word in (f"{float(frames[i]):.12g}", repr(MaText.typed(values[i])))]
        self.scene.run(curve, "ktv[]", words, 2)
        self.scene.wire(curve, "o", node, plug)
        return True

    def replay(self, frames: Sequence[float], says: Sequence[Callable[[], None]], keys: Sequence[KeyCurve] = ()) -> int:
        """Key what a statement plays: whatever it sets otherwise at one frame than at another.
        A value that is worked out (a light's level, a shader's roughness) is so keyed by the
        one rule that states it, whichever that is.

        Parameters:
            says: What states it at each of *frames*, by :meth:`MaText.put` and
                :meth:`MaText.give` on nodes the file has. Nothing it sets is set: the file
                holds what it was given. An attribute it gives a node that has it not is
                added where it moves.
            keys: The curves behind it, as they were set (:meth:`play`).

        Returns:
            How many plugs were keyed.
        """
        rows = []
        for say in says:
            with self.scene.trial() as said:
                say()
            rows.append(said)
        made = 0
        for (node, plug), first in rows[0].items() if rows else ():
            lines = [row.get((node, plug)) for row in rows]
            if any(line is None or len(line) != len(first) for line in lines) or not all(isinstance(v, (int, float)) for v in first):
                continue
            kids = self.scene.children_of(node, MaText.leaf(plug)) if len(first) > 1 else ()
            if self.scene.lacks(node, MaText.leaf(plug)):
                if len(first) > 1 or not len(self.steps(np.asarray(lines, "f8")[:, 0])):
                    continue
                self.scene.give(node, plug, *first)
            for column, values in enumerate(np.asarray(lines, "f8").T):
                one = f"{MaText.stem(plug)}{kids[column]}" if kids else plug
                if len(self.steps(values)) and one not in node.sources:
                    made += self.play(node, one, frames, values, keys=keys)
        return made

    def play_record(self, node: MaNode, attr: str, keys: Sequence[Sequence[Any]]) -> None:
        """Key *node*'s *attr* as a record tells it: ``[(frame, value, word), ...]``, a word of
        :attr:`INTERPOLATIONS` (``"smooth"`` where there is none)."""
        curve = self.scene.make("animCurveTU", f"{node.name}_{attr}", None, 'setAttr ".tan" 18', 'setAttr ".wgt" no')
        self.scene.run(curve, "ktv[]", [repr(float(v)) for key in keys for v in key[:2]], 2)
        kinds = [self.INTERPOLATIONS.get(key[2] if len(key) > 2 else "smooth", (18, 18)) for key in keys]
        for side, plug in enumerate(("kit", "kot")):
            if any(kind[side] != 18 for kind in kinds):
                self.scene.run(curve, f"{plug}[]", [str(kind[side]) for kind in kinds])
        self.scene.wire(curve, "o", node, attr)

    def curves_as(self, node: MaNode, attr: str) -> str:
        """The kind of curve that keys the *attr* of *node*: a distance's, an angle's, any
        other number's."""
        return self.CURVES.get((self.scene.row(node, attr) or ("", ""))[1], "animCurveTU")

    def key(self, node: MaNode, curve: KeyCurve) -> bool:
        """Make *curve* (in the file's units, its times frames, or what drives it as it is) the
        whole of the ``animCurve`` *node*, a span through samples by the keys that play it
        (``KeyCurve.without_samples``) and a handle past its span as it plays; False, with nothing changed, where it has no key. A plain
        number that is what a size of 0 lands as is 0 again (``MaMatrix.unsized``)."""
        curve = curve.without_samples()
        if not self.can_key(curve):
            return False
        keys = curve._without_reach()._without_hairs().keys
        own = MaEval.scales(node.units)
        second = own["time"] / MaEval.TICKS if node.is_time_curve else 1.0
        unit = own.get(MaEval.GIVES.get(node.type[10], ""), 1.0)
        weighted = curve.weighted and not self._at_thirds(keys)

        def tangent(handle: Sequence[float], way: float) -> Tuple[float, float]:
            x, y = max(handle[0] * way, 0.0) * second, handle[1] * way * unit
            if not x and not weighted:
                return 1.0, 0.0
            reach = 1.0 / 3.0 if weighted else math.hypot(x, y)
            return x / reach, y / reach

        into = [tangent(key.in_handle, -1.0) for key in keys]
        out = [tangent(key.out_handle, 1.0) for key in keys]
        kinds_out = [self.TANGENTS.get(key.interpolation, self.FIXED) for key in keys]
        # Maya goes on past an end by that key's own tangent, never along its span.
        if curve.pre_infinity == "linear":
            into[0] = tangent((-1.0, -curve._end_slope(True)), -1.0)
        if curve.post_infinity == "linear":
            out[-1] = tangent((1.0, curve._end_slope(False)), 1.0)
            kinds_out[-1] = self.FIXED if kinds_out[-1] == self.LINEAR else kinds_out[-1]
        kinds_in = [self.FIXED] + [self.LINEAR if kind == self.LINEAR else self.FIXED for kind in kinds_out[:-1]]
        self.scene.touch(node)
        for held in (node.text, node.bulk, node.values):
            held.clear()
        self.scene.say(node, 'setAttr ".tan" 1', f'setAttr ".wgt" {"yes" if weighted else "no"}')
        values = np.array([key.value for key in keys], "f8")
        values = np.where(MaMatrix.unsized(values), 0.0, values) if node.type[10] == "U" else values
        self.scene.run(node, "ktv[]", [repr(MaText.typed(value)) for key, given in zip(keys, values.tolist()) for value in (key.time, given)], 2)
        for plug, kinds in (("kit", kinds_in), ("kot", kinds_out)):
            if set(kinds) != {self.FIXED}:
                self.scene.run(node, f"{plug}[]", list(map(str, kinds)))
        if any(key.broken for key in keys):
            self.scene.run(node, "ktl[]", ["no" if key.broken else "yes" for key in keys])
        # One a tool had to add is a breakdown, which keeps its place between a person's keys,
        # and its tick is drawn apart; Maya clears both where a person keys over it.
        for plug, said in (("kbd", [key.breakdown or key.generated for key in keys]), ("kyts", [key.generated for key in keys])):
            if any(said):
                self.scene.run(node, f"{plug}[]", ["yes" if on else "no" for on in said])
        for plug, rows, part in (("kix", into, 0), ("kiy", into, 1), ("kox", out, 0), ("koy", out, 1)):
            self.scene.run(node, f"{plug}[]", [MaText.word(row[part]) for row in rows])
        for plug, mode in (("pre", curve.pre_infinity), ("pst", curve.post_infinity)):
            if mode != "constant":
                self.scene.put(node, plug, self.INFINITY[mode])
        return True

    @staticmethod
    def can_key(curve: KeyCurve) -> bool:
        """Whether an ``animCurve`` can hold *curve*: one with keys, no span of it through samples."""
        return bool(curve.keys) and not any(key.samples for key in curve.keys[:-1])

    @staticmethod
    def _at_thirds(keys: Sequence[Any]) -> bool:
        """Whether every handle of a cubic span ends a third of it out, as an unweighted
        tangent does."""
        for key, after in zip(keys, keys[1:]):
            third = (after.time - key.time) / 3.0
            near = 1e-6 * max(1.0, third)
            if key.interpolation == "bezier" and max(abs(key.out_handle[0] - third), abs(after.in_handle[0] + third)) > near:
                return False
        return True

    # ------------------------------------------------------------------ a mesh
    @staticmethod
    def edges(corners: Any, totals: Any, normals: Any = None) -> Tuple[Any, Any, Any]:
        """``(the points each edge joins, whether it is soft, the edge each side is)`` of faces
        of *totals* corners, *corners* being the point at each. An edge is soft where every
        face on it has one normal at each of its ends (*normals*: a row a corner; none: hard).
        A side whose face goes the other way round its edge is given as ``~edge``."""
        corners = np.asarray(corners, "i8")
        there = corners[MaParts._after(totals)]
        turned = corners > there
        low, high = np.minimum(corners, there), np.maximum(corners, there)
        _keys, where, side = np.unique(low * (corners.max() + 1) + high, return_index=True, return_inverse=True)
        sides = np.where(turned, ~side, side)
        soft = np.zeros(len(where), bool)
        if normals is not None:
            soft = (np.bincount(side, minlength=len(where)) > 1) & ~MaParts._parted(len(where), sides, totals, normals)
        return np.column_stack((low[where], high[where])), soft, sides

    @staticmethod
    def _after(totals: Any) -> Any:
        """The corner that follows each, around its face."""
        totals = np.asarray(totals, "i8")
        first, width = np.repeat(np.cumsum(totals) - totals, totals), np.repeat(totals, totals)
        return first + (np.arange(len(first)) - first + 1) % width

    @staticmethod
    def _ends(sides: Any, totals: Any) -> Tuple[Any, Any, Any]:
        """``(the edge each side is, the corner at the edge's first end, at its other)``."""
        sides = np.asarray(sides, "i8")
        here, after, turned = np.arange(len(sides)), MaParts._after(totals), sides < 0
        return np.where(turned, ~sides, sides), np.where(turned, after, here), np.where(turned, here, after)

    @staticmethod
    def _parted(count: int, sides: Any, totals: Any, normals: Any) -> Any:
        """Which of *count* edges has another normal on one of its faces than on the next."""
        normals = np.asarray(normals, "f4").reshape(-1, 3)
        side, low, high = MaParts._ends(sides, totals)
        near, lead = np.hstack((normals[low], normals[high])), np.zeros(count, "i8")
        lead[side[::-1]] = np.arange(len(side))[::-1]  # the first side of each
        out = np.zeros(count, bool)
        out[side[np.abs(near - near[lead[side]]).max(axis=1) > 1e-4]] = True
        return out

    @staticmethod
    def fans(soft: Any, sides: Any, totals: Any) -> Any:
        """The first of the corners each corner shares its normal with: those at one point
        whose faces only *soft* edges part (``MaMesh.corner_fans``, of arrays)."""
        side, low, high = MaParts._ends(sides, totals)
        lead = np.arange(len(side))
        order = np.argsort(side, kind="stable")
        order = order[np.asarray(soft, bool)[side[order]]]
        beside = side[order][1:] == side[order][:-1]  # two sides of one edge
        one, other = (np.concatenate((low[at], high[at])) for at in (order[:-1][beside], order[1:][beside]))
        while True:
            least = np.minimum(lead[one], lead[other])
            if (lead[one] == least).all() and (lead[other] == least).all():
                return lead
            for end in (one, other):
                np.minimum.at(lead, lead[end], least)
                np.minimum.at(lead, end, least)
            while (lead[lead] != lead).any():
                lead = lead[lead]

    def sets(self, shape: MaNode, uvs: Sequence[str], colors: Sequence[str], uv: str = "") -> None:
        """Say what *shape*'s UV and color sets are called, and that *uv* (the first otherwise)
        and the first color are the ones in use: a deformed shape is given its sets by its
        deformers, and says their names itself."""
        scene = self.scene
        for index, name in enumerate(uvs):
            scene.put(shape, f"uvst[{index}].uvsn", name, kind="string")
        if uvs:
            scene.put(shape, "cuvs", uv or uvs[0], kind="string")
        for index, name in enumerate(colors):
            scene.put(shape, f"clst[{index}].clsn", name, kind="string")
        if colors:
            scene.put(shape, "ccls", colors[0], kind="string")

    def mesh(
        self,
        shape: MaNode,
        points: Any,
        ends: Any,
        soft: Any,
        sides: Any,
        totals: Any,
        uvs: Sequence[Tuple[Any, Any]] = (),
        colors: Sequence[Tuple[Any, Any]] = (),
        normals: Any = None,
        deforms: bool = False,
    ) -> int:
        """Make *shape* the mesh of these numbers. Its points, edges and normals are read
        on this scene at once (:meth:`MaText.run`); its faces only once the file is read
        again: nothing measures them before, and a second copy of each would weigh as much
        as the mesh.

        Parameters:
            points: A row of each.
            ends, soft, sides: As :meth:`edges` gives them.
            totals: How many sides each face has.
            uvs, colors: Its sets, each ``(a row of each value, the one at each corner)``, -1 at
                each the set leaves out (:meth:`without`; a UV set all of a face's); :meth:`sets` names them.
            normals: The one shown at each corner. Those Maya would show by itself are not
                held: it is told how to weigh its faces so that it does (``vertexNormalMethod``,
                ``MaMesh.WEIGHED``); the rest are locked, an edge they differ across hard.
            deforms: Whether something reshapes it: none is locked then. They would stand
                as it moves, where its edges say what is round.

        Returns:
            How its faces are weighed: what a deformed shape is told too (:meth:`weigh`).
        """
        scene = self.scene
        for index, (values, _at) in enumerate(uvs):
            if len(values):
                scene.run(shape, f"uvst[{index}].uvsp[]", self.floats(values), 2, kind="float2")
        for index, (values, _at) in enumerate(colors):
            if len(values):
                scene.run(shape, f"clst[{index}].clsp[]", self.floats(values), 4)
        soft, method, locked, fans = np.asarray(soft, bool), 3, np.zeros(0, bool), None
        if normals is not None and len(sides):
            normals = np.asarray(normals, "f8").reshape(-1, 3)
            corners = np.asarray(ends).reshape(-1, 2)[np.where(np.asarray(sides) < 0, ~np.asarray(sides), sides), (np.asarray(sides) < 0).astype("i4")]
            fans = self.fans(soft, sides, totals)
            method, locked = self._own_normals(points, corners, totals, fans, normals)
            if locked.any() and not deforms:
                soft = soft & ~self._parted(len(ends), sides, totals, normals)
                fans = self.fans(soft, sides, totals)
                method, locked = self._own_normals(points, corners, totals, fans, normals)
        self.weigh(shape, method)
        scene.run(shape, "vt[]", self.floats(points), 3)
        scene.run(shape, "ed[]", self.ints(np.column_stack((ends, np.asarray(soft, "i4")))), 3)
        if locked.any() and not deforms:  # one for the corners that share it, as they come
            leads, own = np.unique(fans), np.bincount(fans, locked) == 0
            scene.run(shape, "n[]", self.floats(np.where(own[leads, None], self.UNLOCKED, normals[leads])), 3, kind="float3")
        maps = [(f"{word} {index}", self.ints(at)) for word, held in (("mu", uvs), ("mc", colors)) for index, (_values, at) in enumerate(held) if len(at)]
        self._faces(shape, self.ints(sides), np.asarray(totals).tolist(), maps)
        return method

    @staticmethod
    def without(values: Any, at: Any, left: Any) -> Tuple[Any, Any]:
        """The set ``(a row of each value, the one at each corner)`` with none, -1, at the corners
        *left* marks, and no row that none of the others has."""
        values, at, left = np.asarray(values), np.asarray(at).ravel(), np.asarray(left, bool)
        if not left.any():
            return values, at
        used, placed = np.unique(at[~left], return_inverse=True)
        at = np.full(len(at), -1, "i8")
        at[~left] = placed.ravel()
        return values[used], at

    #: What a file holds in the place of a normal Maya works out itself.
    UNLOCKED = 1e20
    #: How far two normals stand apart and are one: what an app that holds them in 16 bits keeps.
    SAME_NORMAL = 1e-3

    def part(self, shape: MaNode, split: int) -> None:
        """Have what reads the mesh *shape* find its faces of four corners parted by *split*
        (``MaSurface.split``). One that nothing feeds has a point of it moved into place, as
        by hand, for Maya to work it out by what it says."""
        self.scene.put(shape, MaSurface.SPLIT, split)
        if split == 2 or "inMesh" in shape.sources or any(plug.startswith("pnts[") for held in (shape.values, shape.bulk) for plug in held):
            return
        words = [word for _first, _last, part in sorted(shape.bulk["vrts[*]"], key=lambda run: run[0]) for word in part]
        at = next((i for i in range(0, len(words), 3) if any(map(float, words[i : i + 3]))), None)
        if at is not None:
            moved, words[at : at + 3] = words[at : at + 3], ["0"] * 3
            self.scene.run(shape, "vt[]", words, 3)
            self.scene.put(shape, f"pt[{at // 3}]", *map(float, moved), kind="float3")

    def weigh(self, shape: MaNode, method: int) -> None:
        """Have the mesh *shape* weigh its faces for its normals by *method*
        (``MaMesh.WEIGHED``), which Maya's own says nothing of."""
        if method != 3:
            self.scene.put(shape, "vnm", method)

    @classmethod
    def _own_normals(cls, points: Any, corners: Any, totals: Any, fans: Any, normals: Any) -> Tuple[int, Any]:
        """``(the method whose normals are the most of *normals*, Maya's own first; which
        corners it gives another)``."""
        best = None
        for method in (3, 1, 2, 0):
            off = np.abs(MaMesh.smoothed(points, corners, totals, fans, method) - normals).max(axis=1) > cls.SAME_NORMAL
            if best is None or off.sum() < best[1].sum():
                best = method, off
            if not off.any():
                break
        return best

    @staticmethod
    def _faces(shape: MaNode, sides: List[str], totals: List[int], maps: Sequence[Tuple[str, List[str]]]) -> None:
        """The faces, each its sides and its corners' place in every map, read back as a run
        (``MaNode.bulk``) by what asks the mesh being written where it runs (``MaSurface``)."""
        step, first, held_as = 512, 0, shape.bulk.setdefault("face[*]", [])
        for start in range(0, len(totals), step):
            part = totals[start : start + step]
            size = f" -s {len(totals)} -ch {len(sides)}" if not start else ""
            last = f":{start + len(part) - 1}" if len(part) > 1 else ""  # Maya reads no range of one
            head, text = f'\tsetAttr{size} ".fc[{start}{last}]" -type "polyFaces"', []
            for count in part:
                at = slice(first, first + count)
                text.append(f"\n\t\tf {count} {' '.join(sides[at])}")
                text += [f"\n\t\t{word} {count} {' '.join(held[at])}" for word, held in maps if any(corner != "-1" for corner in held[at])]
                first += count
            said = "".join(text)
            shape.text += [head, said, ";\n"]
            held_as.append((start, start + len(part) - 1, MaWords(said, 0)))

    # ------------------------------------------------------------------ joints
    def skin(
        self,
        held: MaNode,
        last: Tuple[MaNode, str],
        name: str,
        joints: Sequence[Tuple[MaNode, Any]],
        rows: Sequence[Sequence[str]],
        pose: MaNode,
        stands: Any = None,
        volume: bool = False,
        settings: Optional[Mapping[str, Any]] = None,
        locked: Container[int] = (),
        blends: Sequence[float] = (),
    ) -> Tuple[MaNode, str]:
        """Bind what *last* gives of the shape *held* (a mesh, a curve, a lattice) to *joints*, by
        a skin called *name*.

        Parameters:
            joints: Each with the inverse of where it stands as bound (a matrix of rows).
            rows: Each point's ``[joint's number, its weight, ...]``, as words.
            pose: The joints' bind pose (:meth:`pose`).
            stands: Where the mesh stands as bound; unmoved otherwise.
            volume: Keep it as full as it was where it twists (dual quaternions).
            settings: What the skin has set other than a bind makes it (``MaSkin.settings``).
            locked: The numbers of the joints whose weights painting leaves as they are. A
                joint has one lock, which each skin it is in reads: one that holds it another
                way than the first says its own.
            blends: How much of dual quaternions each point takes, the rest the weighted sum; one
                way for them all without.

        Returns:
            The skin, and the plug that gives the mesh on.
        """
        scene, rows = self.scene, self.counted(held, rows)
        blends = self.counted(held, blends) if len(blends) else ()
        skin = scene.make("skinCluster", name)
        scene.wire(*last, skin, "ip[0].ig")
        scene.wire(held, self.OWN[held.type][0], skin, "orggeom[0]")
        step = 1024
        if rows:
            scene.say(skin, f'setAttr -s {len(rows)} ".wl"')
        for start in range(0, len(rows), step):  # stated as the file reads them: the scene's own
            part = rows[start : start + step]
            scene.say(skin, f'setAttr ".wl[{start}:{start + len(part) - 1}].w"' + "".join(f"\n\t\t{len(row) // 2} {' '.join(row)}" for row in part))
        self.matrix(skin, "gm", np.eye(4) if stands is None else stands)
        loose = MaSkin.loose(map(float, row[1::2]) for row in rows)
        for setting, value in {**MaSkin.bound(volume, loose), **({"skinningMethod": 2} if len(blends) else {}), **(settings or {})}.items():
            if value or setting in (settings or ()):  # each is off, or none, in a skin that says nothing
                scene.put(skin, setting, value)
        if len(blends):
            scene.say(skin, f'setAttr -s {len(blends)} ".bw[0:{len(blends) - 1}]" {" ".join(f"{share:.9g}" for share in blends)}')
        for index, (joint, inverse) in enumerate(joints):
            self.matrix(skin, f"pm[{index}]", inverse)
            if not scene.long(joint, "lockInfluenceWeights"):  # what a skin reads of each joint it binds
                scene.say(joint, 'addAttr -ci true -sn "liw" -ln "lockInfluenceWeights" -min 0 -max 1 -at "bool"')
                if index in locked:
                    scene.put(joint, "lockInfluenceWeights", True)
            given = [("wm", "ma"), ("obcc", "ifcl")]
            if bool(joint.values.get("lockInfluenceWeights")) == (index in locked):
                given.insert(1, ("lockInfluenceWeights", "lw"))
            else:
                scene.put(skin, f"lockWeights[{index}]", index in locked)
            for out, into in given:
                scene.wire(joint, out, skin, f"{into}[{index}]")
        scene.wire(pose, "msg", skin, "bp")
        return skin, "og[0]"

    def cluster(
        self, held: MaNode, last: Tuple[MaNode, str], name: str, handle: MaNode, points: Optional[Sequence[int]], owner: MaNode, into: Any, stands: Any = None, relative: bool = False,
        shares: Sequence[float] = (), rests: Any = None,
    ) -> Tuple[MaNode, str]:  # fmt: skip
        """A ``cluster`` named *name* that has *handle* carry *points* of a curve, or a lattice, as
        Maya makes one: the points by a component tag of its name, and the handle a cluster's.

        Parameters:
            held: The curve's shape before any deformer.
            last: The node, and its plug, that gives the curve to the cluster.
            points: Those it takes; ``None`` for all.
            owner: What draws the curve.
            into: What takes a point into the handle's frame, and *stands*, where the curve does
                as that counts it, or ``None`` of one that moves (``MaCluster.count``, matrices
                of rows).
            relative: Whether what the handle hangs under carries nothing.
            shares: How much it takes of each of *points*, where not of all alike whole; one
                number, its envelope, of all.
            rests: The handle's own frame that carries nothing, where that is not its zeros: what
                a share is counted from.

        Returns:
            The cluster, and the plug that gives the curve on.
        """
        scene = self.scene
        made, count = MaCluster.make(scene, name, handle, relative), sum(said.endswith(".componentTagName") for said in held.values)
        MaCluster.count(scene, made, owner, into, stands)
        if points is not None:
            scene.put(held, f"gtag[{count}].gtagnm", made.name, kind="string")
            scene.say(held, f'setAttr ".gtag[{count}].gtagcmp" -type "componentList" {self.points(held, sorted(points))}')
            scene.put(made, "ip[0].gtg", made.name, kind="string")
        if len(shares) == 1:
            scene.put(made, "en", float(shares[0]))
        elif len(shares):
            for point, share in zip(*(rows.tolist() for rows in self._once(held, points, shares))):
                scene.put(made, f"wl[0].w[{point}]", float(share))
        if rests is not None:
            scene.put(made, "wcm", *rests, kind="matrix")
        scene.wire(*last, made, "ip[0].ig")
        scene.wire(held, self.OWN[held.type][0], made, "orggeom[0]")
        return made, "og[0]"

    def pose(self, rests: Mapping[int, Any], stands: Callable[[MaNode], Any], kept: Container[int] = ()) -> MaNode:
        """The bind pose of the joints *rests* numbers (or any transform a skin binds), each
        with where it rests (a matrix of rows). What they hang under is in it too, where it
        *stands*, as Maya puts a joint back by its place over its parent. One *kept*, and
        one that is no joint, says where it rests itself already."""
        scene = self.scene
        pose = scene.make("dagPose", "bindPose1", None, 'setAttr ".bp" yes')
        held = dict.fromkeys(uid for joint in rests for uid in scene.chains(joint)[0])
        at = {uid: index for index, uid in enumerate(held)}
        stood = [np.asarray(rests[uid] if uid in rests else stands(scene.nodes[uid]), "f8") for uid in held]
        members: List[Tuple[MaNode, Optional[int], Any]] = []
        self._posed.append((pose, members))
        for index, (uid, world) in enumerate(zip(held, stood)):
            node, over = scene.nodes[uid], at.get(next(iter(scene.nodes[uid].parents), None))
            members.append((node, over, world if over is None else world @ self.back(stood[over])))
            self.matrix(pose, f"xm[{index}]", members[-1][2])
            if uid in rests and uid not in kept and scene.canon(node, "bps"):  # a joint holds its own
                self.matrix(node, "bps", world)
                scene.wire(node, "bps", pose, f"wm[{index}]")
            else:
                self.matrix(pose, f"wm[{index}]", world)
            scene.wire(node, "msg", pose, f"m[{index}]")
            scene.wire(pose, "w" if over is None else f"m[{over}]", pose, f"p[{index}]")
        return pose

    @staticmethod
    def back(place: Any) -> Any:
        """What undoes *place*; of one with no size, which nothing undoes, as near as can be."""
        try:
            return np.linalg.inv(place)
        except np.linalg.LinAlgError:
            return np.linalg.pinv(place)

    def restorable(self, values: MaEval) -> None:
        """State each bind pose made here (:meth:`pose`) by the parts of its members, as Maya does: of a
        plain matrix its *Go to Bind Pose* makes nothing (measured in Maya 2025: *Pose not achieved*).
        Asked once every member has the pivots, the orients and the order it keeps, for those are said
        with it: a joint is put back by them, and by its own channels where these rest it."""
        for pose, members in self._posed:
            sizes: List[Sequence[float]] = []
            for index, (node, over, rests) in enumerate(members):
                above, aside = (1.0, 1.0, 1.0), not self.scene.is_a(node, "joint") or bool(values.get(node, "segmentScaleCompensate"))
                if aside and self.scene.is_a(node, "joint"):
                    wired = over is not None and values.source(node, "inverseScale") is not None
                    above = [1.0 / v if v else 1.0 for v in (sizes[over] if wired else values.three(node, "inverseScale"))]
                said = self._by_parts(values, node, rests.ravel().tolist(), above)
                sizes.append(said[:3])
                self.scene.put(pose, f"xm[{index}]", '"xform"', *said, aside, kind="matrix")

    @staticmethod
    def _by_parts(values: MaEval, node: MaNode, rests: Sequence[float], above: Sequence[float]) -> List[Any]:
        """The numbers of ``matrix "xform"`` (``MaEval._xform``) by which *node* stands at *rests* over what
        it hangs under, whose size it sets aside by *above*: by its own channels where they stand it so, else by
        their signs of its size, which nothing puts back as it plays on, where the two are mirrored alike."""
        joint, order = values.scene.is_a(node, "joint"), int(values.number(node, "rotateOrder"))
        axis, orient = (MaMatrix.rotation(values.three(node, plug)) if plug == "rotateAxis" or joint else MaMatrix.IDENTITY for plug in ("rotateAxis", "jointOrient"))
        held = [v for plug in ("scalePivot", "scalePivotTranslate", "rotatePivot", "rotatePivotTranslate") for v in values.three(node, plug)]
        held += [*MaMatrix.quaternion(axis), *MaMatrix.quaternion(orient), *above]

        def said(scale: Any, rotate: Any, move: Any, shear: Any) -> List[Any]:
            return [*scale, *rotate, order, *move, *shear, *held]

        def stands(numbers: Sequence[Any]) -> Matrix:
            return values._xform([*map(repr, numbers), "yes"])

        own = said(*(values.three(node, plug) for plug in ("scale", "rotate", "translate", "shear")))
        if MaMatrix.alike(stands(own), rests):
            return own
        scale, shear, turn, _place = MaMatrix.parts(MaMatrix.mul([*rests[:12], 0.0, 0.0, 0.0, 1.0], MaMatrix.inverse(MaMatrix.scaling(above))))
        ways = [math.copysign(1.0, one * other) if one else 1.0 for one, other in zip(values.three(node, "scale"), scale)]
        if math.prod(ways) > 0.0:
            (x, y, z), scale = ways, [v * way for v, way in zip(scale, ways)]
            shear, turn = [v * way for v, way in zip(shear, (x * y, x * z, y * z))], MaMatrix.product(MaMatrix.scaling(ways), turn)
        rotate = MaMatrix.euler(MaMatrix.product(MaMatrix.inverse(axis), turn, MaMatrix.inverse(orient)), order)
        there = stands(said(scale, rotate, (0.0, 0.0, 0.0), shear))
        return said(scale, MaMatrix.nearest(rotate, values.three(node, "rotate"), order), [a - b for a, b in zip(rests[12:15], there[12:15])], shear)

    def still(self, node: MaNode) -> None:
        """Lock where *node* stands: moved by its joints, it would move twice by hand."""
        for channel in "trs":
            self.scene.say(node, *(f'setAttr -l on ".{channel}{axis}"' for axis in "xyz"))

    # ------------------------------------------------------------------ faces
    def wear(self, above: MaNode, shape: MaNode, groups: Sequence[Tuple[MaNode, int]], faces: Any) -> None:
        """Put each shading group of *groups* on the faces of *shape*, as it hangs under
        *above*, that *faces* gives its number: a whole shape in its group, or a part of one
        through a group of its faces."""
        scene = self.scene
        which = len(shape.parents) - 1  # the one just hung, or one before it
        which = which if shape.parents[which] == above.id else shape.parents.index(above.id)
        way = scene.chains(shape.id)[which]
        if len(groups) == 1:
            scene.wire(shape, "iog", groups[0][0], "dsm", "-na", way=way)
            return
        for index, (group, number) in enumerate(groups):
            of = f"iog[{which}].og[{index}]"
            part = scene.make("groupId", "groupId1", None, 'setAttr ".ihi" 0')
            self.faces(shape, part, of, np.flatnonzero(np.asarray(faces) == number))
            scene.wire(part, "id", shape, f"{of}.gid", to=way)
            scene.wire(group, "mwc", shape, f"{of}.gco", to=way)
            scene.wire(shape, of, group, "dsm", "-na", way=way)
            scene.wire(part, "msg", group, "gn", "-na")

    def faces(self, shape: MaNode, part: MaNode, group: str, at: Any) -> None:
        """Say that *group* of the mesh *shape* (``iog[0].og[1]``), whose ``groupId`` is
        *part*, is the faces numbered *at*.

        A shape that is given its geometry is given its groups with it: Maya reads none off
        the shape itself then, so they are put in on the way, by a ``groupParts``.
        """
        said = f'-type "componentList" {self.spans("f", at)}'
        fed = shape.sources.get("inMesh")
        if fed is None:
            self.scene.say(shape, f'setAttr ".{group}.gcl" {said}')
            return
        self.scene.unwire([(shape, "inMesh")])
        made = self.scene.make("groupParts", "groupParts1", None, 'setAttr ".ihi" 0', f'setAttr ".ic" {said}')
        self.scene.wire(self.scene.nodes[fed[0]], fed[1], made, "ig")
        self.scene.wire(part, "id", made, "gi")
        self.scene.wire(made, "og", shape, "i")

    # ------------------------------------------------------------------ points
    #: What the weights of a target are called, after its name, and the attribute a blend
    #: shape is given to say so where they have a name of their own.
    MASK = "_weights"

    def targets(
        self,
        held: MaNode,
        last: Tuple[MaNode, str],
        name: str,
        targets: Iterable[Tuple[str, Any, Any, float, Any]],
        frames: Sequence[float] = (),
        keys: Optional[Mapping[str, Sequence[KeyCurve]]] = None,
        masks: Optional[Mapping[str, Tuple[str, Any]]] = None,
        muted: Collection[str] = (),
        steps: Optional[Mapping[str, Sequence[Tuple[float, Any, Any, str]]]] = None,
        settings: Optional[Mapping[str, Mapping[str, Any]]] = None,
        rests: bool = True,
    ) -> Tuple[MaNode, str]:
        """One blend shape called *name*, over what *last* gives of the mesh, curve or lattice
        *held*, its weights called as ``MaShapeWeights.words`` spells them, a name that is spelled
        otherwise beside it (``<weight>_givenName``).

        Parameters:
            targets: Each ``(its name, the points it moves, how far, its value now, its
                values at *frames* or ``None``)``.
            keys: The curves that were set on each, by its name (:meth:`play`).
            masks: ``{its name: (what its weights are called, how much of it each point
                takes)}`` of each that does not move every point whole.
            muted: The names of those that move nothing, whatever their values.
            steps: ``{its name: [(how far on, the points it moves there, how far, what it is
                called there)]}`` of each that is another shape on its way, in place of its own.
            settings: ``{its name: {a setting only another app has: its value}}``, each an
                attribute named for the two (``MaNodes.shape_settings`` reads them).
            rests: Whether *held* gives the shape it has at rest, which the blend shape is told.

        Returns:
            The blend shape, and the plug that gives the mesh on.
        """
        scene, targets = self.scene, list(targets)
        blend = scene.make("blendShape", name)
        scene.wire(*last, blend, "ip[0].ig")
        if rests:
            scene.wire(held, self.OWN[held.type][0], blend, "orggeom[0]")
        aliases: List[str] = []
        words = MaShapeWeights.words(called for called, *_rest in targets)
        for index, ((called, at, moves, now, values), word) in enumerate(zip(targets, words)):
            set_by, mask, still = (keys or {}).get(called, ()), (masks or {}).get(called), called in muted
            for full, at, moves, step in (steps or {}).get(called, ((1.0, at, moves, ""),)):
                (at, moves), item = self._once(held, at, moves), MaShapeWeights.item(full)
                where = f"it[0].itg[{index}].iti[{item}]"
                points = np.column_stack((moves, np.ones(len(moves)))).astype("f8")
                scene.say(blend, f'setAttr ".{where}.ipt" -type "pointArray" {len(at)} ' + " ".join(self.floats(points)))
                scene.say(blend, f'setAttr ".{where}.ict" -type "componentList" {self.points(held, at)}')
                if step:
                    scene.say(blend, f'setAttr ".ibig[{index}].ibi[{item}].ibtn" -type "string" {scene.quoted(step)}')
            aliases += [word, f"weight[{index}]"]
            scene.put(blend, f"w[{index}]", now)
            if mask is not None:
                scene.run(blend, f"it[0].itg[{index}].tw[]", self.floats(self.counted(held, mask[1])))
                if mask[0] != f"{word}{self.MASK}":
                    scene.give(blend, f"{word}{self.MASK}", mask[0])
            if called != word:
                scene.give(blend, f"{word}_{MaText.GIVEN_NAME}", called)
            for setting, value in (settings or {}).get(called, {}).items():
                scene.give(blend, f"{word}_{setting}", value)
            if still:  # the first is what its editor shows, the second what it plays by (measured)
                scene.put(blend, f"tgvs[{index}]", False)
                scene.put(blend, f"tpvs[{index}]", False)
            if values is not None or set_by:
                played = (frames, values) if values is not None and len(frames) else ((), [now])
                self.play(blend, f"w[{index}]", *played, name=f"{blend.name}_{word}", keys=set_by)
        scene.say(blend, 'addAttr -ci true -h true -sn "aal" -ln "attributeAliasList" -dt "attributeAlias"')
        scene.say(blend, f'setAttr ".aal" -type "attributeAlias" {len(aliases)} ' + " ".join(map(scene.quoted, aliases)))
        return blend, "og[0]"

    def deform(self, held: MaNode, last: Tuple[MaNode, str], name: str, rest: Any, points: Any, frames: Sequence[float]) -> Tuple[Tuple[MaNode, str], float]:
        """The fewest targets that play *points* (frames x points x 3) over what *last* gives
        of the mesh *held*, which stands at *rest*.

        Returns:
            ``((the node, its plug) that gives the mesh on, how far off the farthest point
            is)``, the second 0 where that is within :attr:`NEAR` of the mesh's size.
        """
        rest = np.asarray(rest, "f8")
        within = self.NEAR * float(np.linalg.norm(np.ptp(rest, axis=0))) if len(rest) else 0.0
        weights, shapes, off = PointMotion.shapes(np.asarray(points) - rest, within)
        if len(shapes):
            last = self.shapes(held, last, name, shapes, weights, frames)
        return last, off if off > within else 0.0

    def shapes(
        self, held: MaNode, last: Tuple[MaNode, str], name: str, shapes: Any, weights: Any, frames: Sequence[float]
    ) -> Tuple[MaNode, str]:
        """*shapes* (shapes x points x 3) as targets, each played by its row of *weights*."""
        near = 1e-9 * np.abs(shapes).max()
        targets = (
            (f"{name}_deform{index + 1}", at, moves[at], float(played[0]), played)
            for index, (moves, played) in enumerate(zip(shapes, weights))
            for at in [np.flatnonzero(np.abs(moves).max(axis=1) > near)]
        )
        return self.targets(held, last, f"{name}{PointMotion.DEFORMATION}", targets, frames)

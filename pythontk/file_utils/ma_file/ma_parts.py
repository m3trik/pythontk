# !/usr/bin/python
# coding=utf-8
"""What was worked out, stated in a ``.ma``: a mesh from its numbers, what it is bound to
and how it rests, values as key curves, moving points as the shapes of one blend shape, the
faces a material is on as a group of them.

For whoever worked a scene out and writes it down: another app stating its own, or Maya
itself stating what no reader of the text can work out.
"""

from typing import Any, Callable, Container, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_text import MaNode, MaText
from pythontk.file_utils.usd.layers import UsdLayers
from pythontk.math_utils.point_motion import PointMotion


class MaParts:
    """Writes parts of a scene into one of text, as Maya itself states them."""

    #: How far a point played as shapes may stand from its sample, of the mesh's size.
    NEAR = 1e-5

    def __init__(self, scene: MaText):
        self.scene = scene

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

    # ------------------------------------------------------------------ values
    @staticmethod
    def steps(values: Any) -> Any:
        """Where *values* are keyed: each end of every step, and nothing between two that
        are one; empty where they all are."""
        values = np.asarray(values, "f8")
        step = np.abs(np.diff(values)) > 1e-9 * np.maximum(np.abs(values[1:]) + np.abs(values[:-1]), 0.1)
        return np.flatnonzero(np.concatenate((step, [False])) | np.concatenate(([False], step)))

    def play(self, node: MaNode, plug: str, frames: Sequence[float], values: Any, kind: str = "animCurveTU", name: str = "") -> bool:
        """Key *plug* by *values*, one at each of *frames*, as straight lines between them.

        Parameters:
            kind: The curve's node type, which says what its values are.
            name: What the curve is called (the node's and the plug's names otherwise).

        Returns:
            Whether they move; a *plug* whose values are one is left alone.
        """
        at = self.steps(values)
        if not len(at):
            return False
        curve = self.scene.make(kind, name or f"{node.name}_{plug}", None, 'setAttr ".tan" 2', 'setAttr ".wgt" no')
        values = np.asarray(values, "f8")
        words = [word for i in at.tolist() for word in (f"{float(frames[i]):.12g}", repr(float(values[i])))]
        self.scene.run(curve, "ktv[]", words, 2)
        self.scene.wire(curve, "o", node, plug)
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
    ) -> None:
        """Make *shape* the mesh of these numbers.

        Parameters:
            points: A row of each.
            ends, soft, sides: As :meth:`edges` gives them.
            totals: How many sides each face has.
            uvs, colors: Its sets, each ``(a row of each value, the one at each corner)``;
                :meth:`sets` names them.
            normals: One at each corner, held as given: an edge they differ across is hard.
                None of a mesh that deforms: they would stand as it moves, where its edges
                say what is round.
        """
        scene = self.scene
        for index, (values, _at) in enumerate(uvs):
            scene.run(shape, f"uvst[{index}].uvsp[]", self.floats(values), 2, kind="float2")
        for index, (values, _at) in enumerate(colors):
            scene.run(shape, f"clst[{index}].clsp[]", self.floats(values), 4)
        held = normals is not None and len(sides)
        if held:
            soft = np.asarray(soft, bool) & ~self._parted(len(ends), sides, totals, normals)
        scene.run(shape, "vt[]", self.floats(points), 3)
        scene.run(shape, "ed[]", self.ints(np.column_stack((ends, np.asarray(soft, "i4")))), 3)
        if held:  # one for the corners that share it, as they come
            normals = np.asarray(normals).reshape(-1, 3)[np.unique(self.fans(soft, sides, totals))]
            scene.run(shape, "n[]", self.floats(normals), 3, kind="float3")
        maps = [(f"{word} {index}", self.ints(at)) for word, held in (("mu", uvs), ("mc", colors)) for index, (_values, at) in enumerate(held)]
        self._faces(shape, self.ints(sides), np.asarray(totals).tolist(), maps)

    @staticmethod
    def _faces(shape: MaNode, sides: List[str], totals: List[int], maps: Sequence[Tuple[str, List[str]]]) -> None:
        """The faces, each its sides and its corners' place in every map."""
        step, first, text = 512, 0, shape.text
        for start in range(0, len(totals), step):
            part = totals[start : start + step]
            size = f" -s {len(totals)} -ch {len(sides)}" if not start else ""
            last = f":{start + len(part) - 1}" if len(part) > 1 else ""  # Maya reads no range of one
            text.append(f'\tsetAttr{size} ".fc[{start}{last}]" -type "polyFaces"')
            for count in part:
                at = slice(first, first + count)
                text.append(f"\n\t\tf {count} {' '.join(sides[at])}")
                text += [f"\n\t\t{word} {count} {' '.join(held[at])}" for word, held in maps]
                first += count
            text.append(";\n")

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
    ) -> Tuple[MaNode, str]:
        """Bind what *last* gives of the mesh *held* to *joints*, by a skin called *name*.

        Parameters:
            joints: Each with the inverse of where it stands as bound (a matrix of rows).
            rows: Each point's ``[joint's number, its weight, ...]``, as words.
            pose: The joints' bind pose (:meth:`pose`).
            stands: Where the mesh stands as bound; unmoved otherwise.
            volume: Keep it as full as it was where it twists (dual quaternions), what
                the joints stretch blended apart from how they turn.

        Returns:
            The skin, and the plug that gives the mesh on.
        """
        scene = self.scene
        skin = scene.make("skinCluster", name)
        scene.wire(*last, skin, "ip[0].ig")
        scene.wire(held, "o", skin, "orggeom[0]")
        text, step = skin.text, 1024
        for start in range(0, len(rows), step):
            part = rows[start : start + step]
            size = f'\tsetAttr -s {len(rows)} ".wl";\n' if not start else ""
            text.append(f'{size}\tsetAttr ".wl[{start}:{start + len(part) - 1}].w"')
            text += [f"\n\t\t{len(row) // 2} {' '.join(row)}" for row in part]
            text.append(";\n")
        self.matrix(skin, "gm", np.eye(4) if stands is None else stands)
        if volume:  # without the second, a joint that stretches takes the mesh off its rig
            scene.put(skin, "skm", 1)
            scene.put(skin, "dsnr", True)
        for index, (joint, inverse) in enumerate(joints):
            self.matrix(skin, f"pm[{index}]", inverse)
            for out, into in (("wm", "ma"), ("lockInfluenceWeights", "lw"), ("obcc", "ifcl")):
                scene.wire(joint, out, skin, f"{into}[{index}]")
        scene.wire(pose, "msg", skin, "bp")
        return skin, "og[0]"

    def pose(self, rests: Mapping[int, Any], stands: Callable[[MaNode], Any], kept: Container[int] = ()) -> MaNode:
        """The bind pose of the joints *rests* numbers, each with where it rests (a matrix of
        rows). What they hang under is in it too, where it *stands*, as Maya puts a joint
        back by its place over its parent. One *kept* says where it rests itself already."""
        scene = self.scene
        pose = scene.make("dagPose", "bindPose1", None, 'setAttr ".bp" yes')
        held = dict.fromkeys(uid for joint in rests for uid in scene.chains(joint)[0])
        at = {uid: index for index, uid in enumerate(held)}
        stood = [np.asarray(rests[uid] if uid in rests else stands(scene.nodes[uid]), "f8") for uid in held]
        for index, (uid, world) in enumerate(zip(held, stood)):
            node, over = scene.nodes[uid], at.get(next(iter(scene.nodes[uid].parents), None))
            self.matrix(pose, f"xm[{index}]", world if over is None else world @ np.linalg.inv(stood[over]))
            if uid in rests and uid not in kept:
                self.matrix(node, "bps", world)
                scene.wire(node, "bps", pose, f"wm[{index}]")
            else:
                self.matrix(pose, f"wm[{index}]", world)
            if uid in rests and not scene.long(node, "lockInfluenceWeights"):
                scene.say(node, 'addAttr -ci true -sn "liw" -ln "lockInfluenceWeights" -min 0 -max 1 -at "bool"')
            scene.wire(node, "msg", pose, f"m[{index}]")
            scene.wire(pose, "w" if over is None else f"m[{over}]", pose, f"p[{index}]")
        return pose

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
    def targets(
        self, held: MaNode, last: Tuple[MaNode, str], name: str, targets: Iterable[Tuple[str, Any, Any, float, Any]], frames: Sequence[float] = ()
    ) -> Tuple[MaNode, str]:
        """One blend shape called *name*, over what *last* gives of the mesh *held*.

        Parameters:
            targets: Each ``(its name, the points it moves, how far, its value now, its
                values at *frames* or ``None``)``.

        Returns:
            The blend shape, and the plug that gives the mesh on.
        """
        scene = self.scene
        blend = scene.make("blendShape", name)
        scene.wire(*last, blend, "ip[0].ig")
        scene.wire(held, "o", blend, "orggeom[0]")
        aliases: List[str] = []
        taken = set(scene.types.long(blend.type))
        for index, (word, at, moves, now, values) in enumerate(targets):
            where = f"it[0].itg[{index}].iti[6000]"
            points = np.column_stack((moves, np.ones(len(moves)))).astype("f8")
            scene.say(blend, f'setAttr ".{where}.ipt" -type "pointArray" {len(at)} ' + " ".join(self.floats(points)))
            scene.say(blend, f'setAttr ".{where}.ict" -type "componentList" {self.spans("vtx", at)}')
            word = UsdLayers.spelled(word)
            while word in taken:
                word += "_"
            taken.add(word)
            aliases += [word, f"weight[{index}]"]
            scene.put(blend, f"w[{index}]", now)
            if values is not None:
                self.play(blend, f"w[{index}]", frames, values, name=f"{blend.name}_{word}")
        scene.say(blend, 'addAttr -ci true -h true -sn "aal" -ln "attributeAliasList" -dt "attributeAlias"')
        scene.say(blend, f'setAttr ".aal" -type "attributeAlias" {len(aliases)} ' + " ".join(map(scene.quoted, aliases)))
        return blend, "og[0]"

    def deform(
        self, held: MaNode, last: Tuple[MaNode, str], name: str, rest: Any, points: Any, frames: Sequence[float], within: Optional[float] = None
    ) -> Tuple[Tuple[MaNode, str], float]:
        """The fewest targets that play *points* (frames x points x 3) over what *last* gives
        of the mesh *held*, which stands at *rest*.

        Returns:
            ``((the node, its plug) that gives the mesh on, how far off the farthest point
            is)``, the second 0 where that is within what was asked.
        """
        rest = np.asarray(rest, "f8")
        if within is None:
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

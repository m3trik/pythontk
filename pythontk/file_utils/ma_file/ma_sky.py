# !/usr/bin/python
# coding=utf-8
"""The sky dome of a ``.ma`` (``aiSkyDomeLight``) as the world another application lights a
scene with, both ways: how its image is turned, what it is, and what it is seen from.

A dome alone (:attr:`MaSky.alone`: its node only turns it) *is* that world, by its name, and
its node nothing else. Any other keeps its node, which something places, moves or reads, and
the world is seen from that. A dome of one color shows no turn, and no world holds one: it is
alone only where it is not turned, and is told without.
"""

import math
from typing import Any, Dict, Mapping, NamedTuple, Optional

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_nodes import MaReplay
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.math_utils.scene_crossing import SceneCrossing


class MaSky(NamedTuple):
    """The one sky dome that lights a scene (``MaReading.sky``).

    Attributes:
        node: The dome's transform.
        shape: The dome.
        said: What it is (``MaReading.world``'s entry): its ``name``, ``strength`` and
            ``exposure``, its ``color`` or its ``hdri``, the image's ``turn`` in what it
            hangs under, or ``angle``, in degrees, where that is about its pole alone; and,
            as ``attrs``, what was set on it that only it has.
        alone: Whether its node holds nothing but its turn: it is no node of its own then.
        seat: What it is seen from: the node it hangs under where it is alone, else its
            own; ``None`` where that is the scene.
        centered: Whether :attr:`seat` stays at the scene's origin.
        replay: What it states otherwise as the scene plays, if anything.
    """

    node: MaNode
    shape: MaNode
    said: Dict[str, Any]
    alone: bool
    seat: Optional[MaNode]
    centered: bool
    replay: Optional[MaReplay] = None

    #: What of a dome its world holds, or is said beside it.
    SAID = frozenset(
        ("color", "intensity", "format", "aiExposure", "aiUserOptions", "aiFilters", "aiNormalize")
    )
    #: A dome's own axes in its image's. A dome's image looks out of its node: its center along
    #: Z, its pole along Y; a world's out of the scene, Z up: its center along X, its pole
    #: along Z. A turn here is a 3 x 3 whose columns are where it takes the axes.
    IMAGE = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    #: Where the center of a dome that is not turned lies about a world's pole, in degrees:
    #: a dome turned by an angle about its pole alone is a world's image turned by what it
    #: lacks to it (:meth:`about`).
    QUARTER = 90.0

    @classmethod
    def seen(cls, turn: Any, up: str) -> Any:
        """What takes a direction, Z up, to the image of a dome turned by *turn* in a scene
        whose axis *up* is up; one of a node's own axes, which it keeps where it lands,
        with *up* ``"z"``."""
        import numpy as np

        return np.array(cls.IMAGE) @ np.asarray(turn, "f8").T @ np.array(SceneCrossing(up).turn).T

    @classmethod
    def turned(cls, seen: Any, up: str) -> Any:
        """The turn of the dome whose image *seen* takes a direction to: :meth:`seen` back."""
        import numpy as np

        return np.array(SceneCrossing(up).turn).T @ np.asarray(seen, "f8").T @ np.array(cls.IMAGE)

    @classmethod
    def about(cls, angle: float) -> float:
        """The angle, in degrees, of a world's image about its pole for a dome turned by
        *angle* about its own, and of the dome for the image, where Y is up: no turn of
        either is lost, however many times it goes round."""
        return cls.QUARTER - angle

    @classmethod
    def read(cls, nodes: Any, node: MaNode, shape: MaNode, said: Dict[str, Any]) -> "MaSky":
        """The dome *shape* of *node*, a node of the scene *nodes* (``ptk.MaNodes``) reads,
        told as *said* (``MaLights.dome``)."""
        values, scene = nodes.values, nodes.scene
        parents = [scene.nodes[uid] for uid in node.parents]
        above, turns = parents[0] if parents else None, said.get("hdri") is not None
        angles = {plug for plug in node.sources if turns and plug.startswith("rotate")}
        about = values.up == "y" and angles <= {"rotateY"} and not any(values.three(node, "rotate")[at] for at in (0, 2))
        own = {name for name in node.values if not (turns and name in ("rotate", "rotateX", "rotateY", "rotateZ"))}
        bare = all(cls._is_plain(scene, values, node, name) for name in own)
        alone = bare and set(node.sources) == angles and (about or not angles) and cls._is_read_by_none(scene, node) and not node.added
        alone = alone and len(parents) < 2 and [scene.nodes[uid].type for uid in node.children] == [shape.type]
        seat = above if alone else node
        said = dict(said, **(cls.turn_of(values, node if alone else None, about) if turns else {}))
        attrs = cls.attrs_of(nodes, shape)
        if attrs:
            said["attrs"] = attrs
        return cls(node, shape, said, alone, seat, seat is None or cls._is_centered(nodes, seat))

    @staticmethod
    def _is_read_by_none(scene: Any, node: MaNode) -> bool:
        """Whether nothing but the sets every scene has (which light what) reads *node*."""
        return all(scene.nodes[uid].default for ends in node.outs.values() for uid, _plug in ends)

    @staticmethod
    def _is_plain(scene: Any, values: Any, node: MaNode, name: str) -> bool:
        """Whether *node*'s attribute *name*, which the file states, is as Maya makes it."""
        row = scene.row(node, name)
        if row is None:
            return False
        return row[4] is None or values.get(node, name) == (tuple(row[4]) if isinstance(row[4], list) else row[4])

    @staticmethod
    def turn_of(values: Any, node: Optional[MaNode], about: bool) -> Dict[str, Any]:
        """How *node* turns its dome in what it hangs under, now, as :attr:`said` tells it;
        not at all for ``None``, a dome seen from its own node."""
        if node is None:
            return {"turn": [[float(row == column) for column in range(3)] for row in range(3)]}
        if about:
            return {"angle": math.degrees(values.three(node, "rotate")[1])}
        held = values.matrix(node, "matrix")
        return {"turn": [[float(held[4 * axis + row]) for axis in range(3)] for row in range(3)]}

    @classmethod
    def attrs_of(cls, nodes: Any, shape: MaNode) -> Dict[str, Any]:
        """``{name: value}`` of what was set on the dome *shape* that no world has, by the
        names it has there: Arnold's own, and a person's."""
        types = nodes.scene.types
        every = types.rows("locator")
        rows = {name: row for name, row in types.rows(shape.type).items() if name not in every and not {name, row[3]} & cls.SAID}
        held = nodes.noted(shape, rows)
        fresh = {name: row[4] for name, row in rows.items()}
        out = {name: value for name, value in held.items() if name in shape.values and value != fresh.get(name)}
        return {**out, **nodes.noted(shape, shape.added)}

    @staticmethod
    def _is_centered(nodes: Any, seat: MaNode) -> bool:
        """Whether *seat* stays at the origin: nothing above it, nor it, stands off it, or
        is moved but by a turn or a size."""
        scene, values = nodes.scene, nodes.values
        for uid in scene.chains(seat.id)[0]:
            node = scene.nodes[uid]
            place = values.world(node)
            if any(not plug.startswith(("rotate", "scale")) for plug in node.sources if plug.startswith(nodes.PLACES)):
                return False
            if max(abs(v) for v in place[12:15]) > 1e-6 or any(any(values.three(node, name)) for name in nodes.PIVOTS):
                return False
        return True

    @staticmethod
    def is_still(said: Mapping[str, Any]) -> bool:
        """Whether *said* turns its dome not at all in what it is seen from."""
        turn = said.get("turn")
        if turn is None:
            return not said.get("angle")
        return all(abs(turn[row][at] - (row == at)) < 1e-6 for row in range(3) for at in range(3))

    @staticmethod
    def place(scene: Any, node: MaNode, said: Mapping[str, Any]) -> None:
        """Turn *node*, a dome's, as *said* tells it, if it does."""
        if said.get("turn") is None and said.get("angle") is None:
            return
        if said.get("angle") is not None:
            scene.put(node, "r", 0.0, float(said["angle"]), 0.0, kind="double3")
            return
        flat = [0.0] * 16
        for axis in range(3):
            for row in range(3):
                flat[4 * axis + row] = float(said["turn"][row][axis])
        flat[15] = 1.0
        scene.put(node, "r", *(math.degrees(v) for v in MaMatrix.euler(flat)), kind="double3")

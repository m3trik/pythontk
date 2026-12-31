# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s blend shape: the targets that move a mesh's points, each by its weight."""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.file_utils.ma_file.ma_text import MaNode

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_eval import MaEval
    from pythontk.file_utils.ma_file.ma_text import MaText


class MaTarget(NamedTuple):
    """One target of a ``blendShape``."""

    plug: str  # its weight's (``weight[2]``)
    stem: str  # what its shape is stated under
    items: Tuple[int, ...]  # the plugs of the steps on the way to it, and of itself

    def full(self, item: int) -> float:
        """The weight at which the step *item* is whole."""
        return (item - 5000) / 1000.0

    def step(self, item: int) -> str:
        return f"{self.stem}.inputTargetItem[{item}]."


class MaBlendShape:
    """What a ``blendShape`` node makes of the geometry *index* that goes into it: each point is
    moved by the sum of how far each target moves it, so much of that as the target's weight
    says (:meth:`along`) times its own painted weight, what is painted on the whole node and the
    *Envelope* (each measured exact in Maya 2025, which leaves out its ``baseWeights``).

    Example:
        >>> [MaBlendShape.along([0.5, 1.0], which, [0.75, 1.5]).tolist() for which in (0, 1)]
        [[0.5, -1.0], [0.5, 2.0]]
    """

    #: The place a target's *Origin* counts its points in: of each mesh, not of the world.
    LOCAL = 1

    def __init__(self, values: MaEval, node: MaNode, index: int = 0):
        self.values, self.node, self.index = values, node, index

    @property
    def is_local(self) -> bool:
        """Whether a mesh wired to a target is counted in its own space, as this one is in its."""
        return int(self.values.number(self.node, "origin", 1.0)) == self.LOCAL

    def targets(self) -> Iterator[MaTarget]:
        """Its targets on that geometry, in order."""
        group = f"inputTarget[{self.index}].inputTargetGroup"
        for at in self.values.indices(self.node, group):
            stem = f"{group}[{at}]"
            yield MaTarget(f"weight[{at}]", stem, tuple(self.values.indices(self.node, f"{stem}.inputTargetItem")))

    def hidden(self, plug: str) -> bool:
        """Whether the target of the weight *plug* moves nothing, whatever that is: hidden by its
        ``targetVisibility`` and its ``targetParentVisibility``, either alone hiding none
        (measured in Maya 2025)."""
        at = plug[plug.index("[") :]
        return not any(self.values.number(self.node, f"target{of}Visibility{at}", 1.0) for of in ("", "Parent"))

    def scaled(self, plug: str) -> Tuple[float, List[str]]:
        """``(how much of the target of the weight *plug* it gives besides, each plug that plays
        how much)``: its envelope, and the weight of each group of targets that one is in, one in
        another; the root's is none's (measured in Maya 2025). Whether it works at all is its node
        state's to say, as any deformer's (``MaDeforms.OFF``)."""
        values, node, plugs = self.values, self.node, ["envelope"]
        group = int(values.number(node, f"parentDirectory{plug[plug.index('[') :]}", 0.0))
        while group and f"targetDirectory[{group}].directoryWeight" not in plugs:
            plugs.append(f"targetDirectory[{group}].directoryWeight")
            group = int(values.number(node, f"targetDirectory[{group}].parentIndex", 0.0))
        plays = [plug for plug in plugs if values.source(node, plug) is not None]
        return math.prod(self.gives(plug) for plug in plugs if plug not in plays), plays

    def gives(self, plug: str) -> float:
        """How much of a target *plug*, one that :meth:`scaled` names, gives now."""
        return self.values.number(self.node, plug, 1.0)

    def groups(self) -> List[Dict[str, Any]]:
        """Each group its targets are sorted into: what a person called it (``name``), which of these
        it is itself in (``within``, of none ``-1``), and the ``targets`` in it, by the plugs of their
        weights. How much each gives those is told in theirs (:meth:`scaled`)."""
        values, node, held = self.values, self.node, {}
        for at in values.indices(node, "parentDirectory"):
            held.setdefault(int(values.number(node, f"parentDirectory[{at}]", 0.0)), []).append(f"weight[{at}]")
        ids = [index for index in values.indices(node, "targetDirectory") if index]  # the first is what holds the rest
        return [
            {
                "name": str(values.get(node, f"targetDirectory[{index}].directoryName") or "Group"),
                "within": ids.index(within) if within in ids else -1,
                "targets": held.get(index, []),
            }
            for index in ids
            for within in [int(values.number(node, f"targetDirectory[{index}].parentIndex", 0.0))]
        ]

    @staticmethod
    def state_groups(ma: MaText, blend: MaNode, groups: Sequence[Mapping[str, Any]], targets: Sequence[str]) -> None:
        """Sort the *targets* of *blend*, each as *groups* (:meth:`groups`) calls it, in the order of their
        weights, into those; one that none of them names stays outside them all."""
        of = {name: at for at, group in enumerate(groups, 1) for name in group["targets"]}
        inside: Dict[int, List[int]] = {at: [] for at in range(len(groups) + 1)}
        for at, group in enumerate(groups, 1):
            inside[group["within"] + 1].append(-at)
        for index, name in enumerate(targets):
            inside[of.get(name, 0)].append(index)
            ma.put(blend, f"pndr[{index}]", of.get(name, 0))
        for at, held in inside.items():
            ma.say(blend, f'setAttr ".tgdt[{at}].cid" -type "Int32Array" {" ".join(map(str, (len(held), *held)))}')
            if at:
                ma.put(blend, f"tgdt[{at}].dtn", groups[at - 1]["name"], kind="string")
                ma.put(blend, f"tgdt[{at}].pnid", groups[at - 1]["within"] + 1)

    @staticmethod
    def along(fulls: Sequence[float], which: int, weights: Any) -> Any:
        """How much of step *which* each of *weights* shows, each step whole at its one of
        *fulls*: from one to the next, none at 0, and past either end as the last two go."""
        at, weights = np.array(sorted({0.0, *fulls})), np.asarray(weights, "f8")
        whole = (at == fulls[which]).astype("f8")
        span = np.clip(np.searchsorted(at, weights) - 1, 0, len(at) - 2)
        return whole[span] + (whole[span + 1] - whole[span]) * (weights - at[span]) / (at[span + 1] - at[span])

    def stated(self, step: str, named: Optional[Callable[[str], List[int]]] = None) -> Optional[Tuple[List[int], List[List[float]]]]:
        """``(the points, how far each is moved)`` as the file states the shape of *step*;
        *named*: what says which points a component names, of a shape whose points are counted
        along axes (``MaMesh.named``)."""
        points, parts = (self.values.stored(self.node, f"{step}{what}Target") for what in ("inputPoints", "inputComponents"))
        if not isinstance(points, tuple) or not isinstance(parts, tuple):
            return None
        numbers = [float(word) for word in points[1][1:]]
        which: List[int] = []
        for word in parts[1]:
            hit = re.match(r"(?:vtx|cv)\[(\d+)(?::(\d+))?\]$", str(word))
            if hit:
                which += range(int(hit.group(1)), int(hit.group(2) or hit.group(1)) + 1)
            elif named is not None:
                which += named(str(word))
        which = which[: len(numbers) // 4]
        return which, [numbers[i * 4 : i * 4 + 3] for i in range(len(which))]


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

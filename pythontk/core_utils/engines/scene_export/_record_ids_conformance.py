# !/usr/bin/python
# coding=utf-8
"""The golden cases every reader of a file's ids is held to: ``RecordIds.find``.

Every case is one file's objects, each the index of the one it is under (``None`` at
the root) and the id it carries (``""``: none), and what a reader asks of them: an id,
and the index of the entry's own object where the id is another's beside it (``None``:
the entry's own). ``expected`` holds the indexes each ask finds. The named cases, one
per clause of the rule, are written by hand, so the reference is held to them as a port
is; random ones the reference answers follow, so every earlier case keeps its place
(``Conformance.cases("record_ids")``).
"""

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pythontk.core_utils.engines.scene_export.record_ids import RecordIds

_Objects = Sequence[Tuple[Optional[int], str]]
_Asks = Sequence[Tuple[Any, Optional[int]]]


class RecordIdsConformance:
    """The golden cases of :meth:`RecordIds.find`."""

    #: Ids only: nothing to round, so no quantity has a bound.
    TOLERANCE: Dict[str, float] = {}

    #: ``name: (objects, asks, expected)``.
    NAMED: Dict[str, Tuple[_Objects, _Asks, List[List[int]]]] = {
        "one_object": ([(None, ""), (0, "aa.1"), (0, "aa.2")], [("aa.1", None), ("aa.2", 1)], [[1], [2]]),
        "no_object_carries_it": (
            [(None, "aa.1"), (None, "")],
            [("bb.1", None), ("", None), (None, 0), ("", 0)],
            [[], [], [], []],
        ),
        "the_whole_id": (
            [(None, "aa.1"), (None, "aa.10"), (None, "AA.1")],
            [("aa.1", None), ("aa.10", None), ("aa", None)],
            [[0], [1], []],
        ),
        "an_entrys_own_object_is_each_that_carries_its_id": ([(None, "aa.1")] * 2, [("aa.1", None)], [[0, 1]]),
        # Two rooms, each a crate and, under a fixture of its own, a lamp.
        "beside_it_the_nearest_in_the_tree": (
            [(None, ""), (0, "aa.1"), (0, ""), (2, "aa.2"), (None, ""), (4, "aa.1"), (4, ""), (6, "aa.2")],
            [("aa.2", 1), ("aa.2", 5), ("aa.2", None)],
            [[3], [7], [3, 7]],
        ),
        "one_under_its_own_object": (
            [(None, ""), (0, "aa.1"), (1, "aa.2"), (0, "aa.1"), (3, "aa.2")],
            [("aa.2", 1), ("aa.2", 3)],
            [[2], [4]],
        ),
        "one_above_its_own_object": (
            [(None, "aa.2"), (0, "aa.1"), (None, "aa.2"), (2, "aa.1")],
            [("aa.2", 1), ("aa.2", 3)],
            [[0], [2]],
        ),
        "none_where_several_are_as_near": (
            [(None, "aa.1"), (None, "aa.2"), (None, "aa.2"), (0, "aa.3"), (0, "aa.3")],
            [("aa.2", 0), ("aa.3", 0)],
            [[], []],
        ),
        "one_alone_however_far": ([(None, ""), (0, "aa.1"), (None, "aa.2")], [("aa.2", 1)], [[2]]),
    }

    @staticmethod
    def case(name: str, objects: _Objects, asks: _Asks, expected: Optional[List[List[int]]] = None) -> Dict[str, Any]:
        """One case; the reference's answers where none are *expected*."""
        if expected is None:
            ids = RecordIds(((id, ()) for _, id in objects), [parent for parent, _ in objects])
            expected = [ids.find(*ask) for ask in asks]
        given = {
            "objects": [{"parent": parent, "id": id} for parent, id in objects],
            "asks": [{"id": id, "beside": beside} for id, beside in asks],
        }
        return {"name": name, "input": given, "expected": expected}

    @classmethod
    def random_case(cls, rng: random.Random, index: int) -> Dict[str, Any]:
        """A random file of up to 10 objects, few ids among them, and 4 asks."""
        ids = ["", "aa.1", "aa.2", "bb.1"]
        objects = [
            (rng.randrange(at) if at and rng.random() < 0.7 else None, rng.choice(ids)) for at in range(rng.randint(1, 10))
        ]
        asks = [(rng.choice(ids), rng.choice([None, *range(len(objects))])) for _ in range(4)]
        return cls.case(f"random_{index}", objects, asks)

    @classmethod
    def cases(cls, seed: int = 0, count: int = 64) -> Dict[str, Any]:
        """The conformance document: ``{"tolerance", "cases"}``.

        Parameters:
            seed: The random stream's seed: the same seed, the same cases.
            count: Random cases after the named ones.
        """
        rng = random.Random(seed)
        cases = [cls.case(name, *row) for name, row in cls.NAMED.items()]
        return {"tolerance": dict(cls.TOLERANCE), "cases": cases + [cls.random_case(rng, i) for i in range(count)]}

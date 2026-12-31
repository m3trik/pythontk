#!/usr/bin/python
# coding=utf-8
"""``PlacedNodes``: where each node of a file stands, and where it stood when bound."""

import types
import unittest

import numpy as np

from pythontk.file_utils.placed_nodes import PlacedNodes


class _Chain(PlacedNodes):
    """A chain of *count* joints, each one unit along X from the one it hangs under, that
    counts each time it works a node's place out over its parent."""

    def __init__(self, count: int):
        super().__init__()
        self.worked = 0
        for uid in range(count):
            parent = uid - 1 if uid else None
            children = [uid + 1] if uid + 1 < count else []
            self.nodes[uid] = types.SimpleNamespace(uid=uid, parent=parent, children=children, is_joint=True, keeps_size=False)

    def setting(self, uid, name):
        if name == "translate":
            return np.array([0.0 if self.nodes[uid].parent is None else 1.0, 0.0, 0.0])
        return np.ones(3) if name == "scale" else np.zeros(3)

    def local(self, uid, moves=None):
        self.worked += 1
        return super().local(uid, moves)


class TestBound(unittest.TestCase):
    COUNT = 60

    def test_a_chain_is_bound_in_time_its_length_bounds(self):
        """Where each joint of a chain no bind is stated for stood is worked out once a
        joint, the joints under it read once for all of them: a chain of 400 such joints
        took five seconds to place, each joint walking every joint below it again."""
        for tip in (False, True):
            with self.subTest(bind_at_the_tip=tip):
                chain = _Chain(self.COUNT)
                if tip:
                    chain.binds[self.COUNT - 1] = np.eye(4)
                    chain.binds[self.COUNT - 1][0, 3] = self.COUNT - 1.0
                for uid in chain.nodes:
                    chain.bound(uid)
                self.assertLessEqual(chain.worked, 3 * self.COUNT)

    def test_a_chain_is_as_long_as_it_is(self):
        """More joints than Python nests calls: a rope, a tail or a crowd's file has them."""
        for tip in (False, True):
            with self.subTest(bind_at_the_tip=tip):
                chain = _Chain(3000)
                if tip:
                    chain.binds[2999] = np.eye(4)
                    chain.binds[2999][0, 3] = 2999.0
                self.assertAlmostEqual(chain.bound(2998)[0, 3], 2998.0)
                self.assertAlmostEqual(chain.bound(0)[0, 3], 0.0)
                self.assertAlmostEqual(chain.world(2999)[0, 3], 2999.0)

    def test_a_joint_stands_where_its_chain_puts_it(self):
        chain = _Chain(4)
        np.testing.assert_allclose([chain.bound(uid)[0, 3] for uid in chain.nodes], [0.0, 1.0, 2.0, 3.0])


class _Framed(_Chain):
    """A chain each joint but the first of which (and that one too where *first*) counts its own
    channels from a frame of its own, one unit up Y and turned a quarter about Z."""

    first = False

    FRAME = np.array([[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

    def within(self, uid, above):
        return above @ self.FRAME if uid or self.first else above


class TestWithin(unittest.TestCase):
    def test_a_node_counts_from_the_frame_it_holds(self):
        """The first counts from the scene. Each after it goes up one, turns, and goes one along
        the X that leaves it."""
        chain = _Framed(3)
        np.testing.assert_allclose([chain.world(uid)[:2, 3] for uid in chain.nodes], [(0.0, 0.0), (0.0, 2.0), (-2.0, 2.0)], atol=1e-12)

    def test_one_at_the_top_counts_from_the_frame_it_holds(self):
        """Bug, fixed 2026-12-27: the frame of a node with nothing over it was left out of where
        it stands and stood, and of what its channels counted from then."""
        chain = _Framed(2)
        chain.first = True
        for place in (chain.world, chain.bound, chain.zeroed, chain.unmoved, chain.frame_then):
            np.testing.assert_allclose(place(0), chain.FRAME, atol=1e-12)
        np.testing.assert_allclose(chain.world(1)[:2, 3], (-2.0, 1.0), atol=1e-12)

    def test_a_size_set_aside_is_not_the_frames(self):
        """What a joint sets aside is its parent's own size: the frame between is no part of it."""
        chain = _Framed(2)
        chain.nodes[1].keeps_size = True
        chain.setting = lambda uid, name: np.full(3, 2.0) if name == "scale" and uid == 0 else _Chain.setting(chain, uid, name)
        np.testing.assert_allclose(chain.world(1), [[0, -1, 0, 0], [1, 0, 0, 4], [0, 0, 1, 0], [0, 0, 0, 1]], atol=1e-12)


class _Half(PlacedNodes):
    """A group of a size, turned, over two joints one unit apart along X, the first *keeps* its
    group's size aside where it is a joint; with *bound*, where all three stood when bound."""

    def __init__(self, size, turn=(0.0, 0.0, 0.0), group_is_joint=False):
        super().__init__()
        self.held = {0: {"scale": size, "rotate": turn}, 1: {"translate": (1.0, 0.0, 0.0)}, 2: {"translate": (1.0, 0.0, 0.0)}}
        for uid in range(3):
            self.nodes[uid] = types.SimpleNamespace(
                uid=uid, parent=uid - 1 if uid else None, children=[uid + 1] if uid < 2 else [], is_joint=bool(uid) or group_is_joint, keeps_size=uid == 1 and group_is_joint
            )

    def setting(self, uid, name):
        return np.array(self.held[uid].get(name, (1.0,) * 3 if name == "scale" else (0.0,) * 3))

    def bind(self, **then):
        """State the binds of all three as they stood with the group at *then*."""
        held, self.held = self.held, {**self.held, 0: {**self.held[0], **then}}
        binds = {uid: self.world(uid) for uid in self.nodes}
        self.held, self.binds = held, binds
        self._rest.clear()
        return self


class TestMirrored(unittest.TestCase):
    """Along which of its axes a node's own size mirrored it when it was bound."""

    TURN = (20.0, -35.0, 50.0)
    WAYS = [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, 1), (1, -1, -1), (-1, -1, -1)]

    def test_a_group_says_the_axes_its_own_size_mirrors(self):
        """Bug, fixed 2026-12-23: a bind says a place is mirrored, never along which axes, and
        the size a group was bound at was told above zero alone."""
        for way in self.WAYS:
            for stated in (False, True):
                with self.subTest(way=way, binds_stated=stated):
                    half = _Half(np.multiply(way, (1.5, 2.0, 0.5)), self.TURN)
                    if stated:
                        half.bind()
                    np.testing.assert_allclose([half.mirrored(uid) for uid in half.nodes], [way, (1, 1, 1), (1, 1, 1)])
                    np.testing.assert_allclose(half._bound_size(0), np.multiply(way, (1.5, 2.0, 0.5)))

    def test_a_mirror_set_since_the_bind_is_none_of_its(self):
        for way in self.WAYS:
            with self.subTest(way=way):
                np.testing.assert_allclose(_Half(way, self.TURN).bind(scale=(1.0, 1.0, 1.0)).mirrored(0), (1, 1, 1))

    def test_a_bind_mirrored_where_the_size_now_is_not_turns_all_three_over(self):
        """As a mirrored matrix is parted, in the file's app and in the other alike."""
        np.testing.assert_allclose(_Half((1.0, 1.0, 1.0), self.TURN).bind(scale=(1.0, -1.0, 1.0)).mirrored(0), (-1, -1, -1))

    def test_a_joint_that_sets_its_parents_size_aside_is_not_mirrored_by_it(self):
        half = _Half((-1.0, 1.0, 1.0), self.TURN, group_is_joint=True).bind()
        self.assertGreater(np.linalg.det(half.bound(1)[:3, :3]), 0.0)
        np.testing.assert_allclose([half.mirrored(uid) for uid in half.nodes], [(-1, 1, 1), (1, 1, 1), (1, 1, 1)])

    def test_a_joint_no_bind_is_stated_of_was_mirrored_where_a_joint_under_it_sets_its_size_aside(self):
        """Its size is its pose's otherwise: one more bone channel, that what hangs under it follows."""
        for keeps, mirror in ((True, (-1, 1, 1)), (False, (1, 1, 1))):
            with self.subTest(a_child_keeps_its_size=keeps):
                half = _Half((-2.0, 1.0, 1.0), self.TURN, group_is_joint=True)
                half.nodes[1].keeps_size = keeps
                np.testing.assert_allclose([half.mirrored(uid) for uid in half.nodes], [mirror, (1, 1, 1), (1, 1, 1)])


if __name__ == "__main__":
    unittest.main()

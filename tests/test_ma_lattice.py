# !/usr/bin/python
# coding=utf-8
"""``MaLattice``: an ``ffd`` read off a ``.ma``, bending points as Maya does.

The fixture's truth (``ma_lattice.json``) is where Maya put each point of the three
deformed cubes, at frames 1 and 10: ``soft`` is the lattice tool's own defaults (local
mode, reaching 2 points each way) with its points moved and its lattice keyed apart from
its rest; ``lean`` is global mode, its points an even lattice leaned; ``puff`` is global
mode with its points moved (Bernstein's blend) and an envelope of 0.8; ``wave`` is local
mode reaching 3 points; ``spill`` (global) and ``spread`` (local) bend every point, their
cubes moved partly out of the rest; ``fade`` bends the points near it less the farther
they stand.
"""

import gzip
import json
import os
import tempfile
import unittest

import numpy as np
import pythontk as ptk
from pythontk.file_utils.ma_file.ma_lattice import MaLattice  # internal: what the reader reads an ffd with

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class MaLatticeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = ptk.MaText.load(os.path.join(HERE, "ma_lattice.ma"))
        with open(os.path.join(HERE, "ma_lattice.json"), encoding="utf-8") as handle:
            cls.truth = json.load(handle)

    def node(self, name):
        return next(node for node in self.scene.nodes.values() if node.name == name)

    def bent(self, name, frame):
        values = ptk.MaEval(self.scene)
        values.go(frame)
        held = MaLattice.of(values, self.node(f"{name}_ffd"))
        shape = self.node(f"{name}Shape")
        placed = values.world(self.scene.nodes[shape.parents[0]])
        points = ptk.MaMesh.of(values, self.node(f"{name}ShapeOrig")).points
        lattice, rest = (self.scene.nodes[node.parents[0]] for node in (held.lattice, held.base))
        return held, [held.deform(ptk.MaMatrix.point(p, placed), values.world(lattice), values.world(rest)) for p in points]

    def test_each_lattice_bends_each_point_where_maya_does(self):
        for name in ("soft", "lean", "puff", "wave", "spill", "spread", "fade"):
            for frame in (1, 10):
                with self.subTest(name=name, frame=frame):
                    _held, points = self.bent(name, frame)
                    for got, want in zip(points, self.truth[f"{name}@{frame}"]):
                        for a, b in zip(got, want):
                            self.assertAlmostEqual(a, b, places=4)

    def test_what_each_holds(self):
        soft, _ = self.bent("soft", 1)
        lean, _ = self.bent("lean", 1)
        puff, _ = self.bent("puff", 1)
        self.assertEqual((soft.divisions, soft.local, soft.reach, len(soft.points)), ((2, 5, 2), True, (2, 2, 2), 20))
        self.assertEqual((lean.divisions, lean.local), ((2, 3, 2), False))
        self.assertAlmostEqual(puff.envelope, 0.8, places=6)

    def test_which_bend_only_by_their_cells(self):
        """Local mode reaching 2 points, and an even lattice leaned, bend a point by its
        cell's 8 points alone; global mode with its points moved does not."""
        names = ("soft", "lean", "puff", "wave", "spread")
        self.assertEqual([self.bent(name, 1)[0].piecewise_linear for name in names], [True, True, False, False, False])  # spread reaches 3 along T

    def test_an_even_lattice_leaves_a_point_where_it_was(self):
        held = MaLattice(None, None, None, (3, 4, 2), MaLattice.even((3, 4, 2)))
        for local in (True, False):
            held.local = local
            for at in ((0.1, -0.3, 0.2), (-0.5, 0.5, 0.0)):
                for a, b in zip(held.bend(at), at):
                    self.assertAlmostEqual(a, b)
        self.assertIsNone(held.bend((0.7, 0.0, 0.0)))  # outside its rest: left where it was

    def test_a_lattice_of_one_division_along_an_axis_bends_alike_all_along_it(self):
        """Bug, fixed 2026-12-31: its one point stands in the middle of that axis, and its place was a
        division by none."""
        self.assertEqual(MaLattice.even((1, 1, 1)), [(0.0, 0.0, 0.0)])
        for kinds, count in ((["KEY_LINEAR"] * 3, (3, 2, 1)), (["KEY_BSPLINE"] * 3, (4, 1, 4))):
            with self.subTest(count=count):
                rest = np.array(MaLattice.even(count))
                self.assertTrue((rest[:, count.index(1)] == 0.0).all())
                keys = ptk.LatticeKeys(kinds, count, rest + np.random.default_rng(3).uniform(-0.2, 0.2, rest.shape))
                told = keys.told([0.5 if n > 1 else 1.4 for n in count])
                self.assertGreaterEqual(min(told.divisions), 2)  # Maya's have no fewer
                held = MaLattice(object(), None, None, told.divisions, told.points)
                held.local, held.reach, held.spread = True, told.reach, told.spread
                for at in np.random.default_rng(5).uniform(-0.5, 0.5, (30, 3)) * [1.0 if n > 1 else 2.8 for n in count]:
                    axes = [keys.weights(kind, n, np.array([(x + 0.5) * (n - 1)]))[0] for kind, n, x in zip(kinds, count, at)]
                    want = at + np.einsum("i,j,k,kjid->d", *axes, keys.moves.reshape(*reversed(count), 3))
                    np.testing.assert_allclose(held.bend(tuple(at / told.spread)), want, atol=max(told.off * 1.05, 1e-9))
                back = ptk.LatticeKeys.read(keys.said(told), held, told.spread)
                self.assertEqual((back.kinds, back.count), (keys.kinds, keys.count))
                np.testing.assert_allclose(back.points, keys.points, atol=1e-6)

    def changed(self, *said):
        """The lattice of ``lean`` with *said* more of its nodes."""
        scene = ptk.MaText.load(os.path.join(HERE, "ma_lattice.ma"))
        node = {held.name: held for held in scene.nodes.values()}
        for name, words in said:
            scene.say(node[name], words)
        return MaLattice.of(ptk.MaEval(scene), node["lean_ffd"])

    def test_one_that_bends_a_part_or_is_moved_is_not_read(self):
        """What the file does not state whole is the history's, never bent wrong."""
        self.assertIsNotNone(self.changed())
        self.assertIsNone(self.changed(("lean_ffd", 'setAttr ".wl[0].w[2]" 0.5')))
        self.assertIsNone(self.changed(("lean_ffd", 'setAttr ".bindToOriginalGeometry" yes')))
        self.assertIsNone(self.changed(("lean_ffd", 'setAttr ".ip[0].gtg" -type "string" "vtx[0:3]"')))

    def test_which_rests_stand_with_their_lattices(self):
        """A rest that always stands where its lattice does is part of it; one apart is a node."""
        values = ptk.MaEval(self.scene)
        nodes = ptk.MaNodes(values, [n for n in self.scene.nodes.values() if not n.parents and self.scene.is_a(n, "transform")])
        names = {node.name for node in nodes.nodes.values()}
        self.assertIn("soft_ffdBase", names)
        self.assertNotIn("lean_ffdBase", names)
        held = {step.node.name: step for step in nodes.lattices.values()}
        self.assertEqual((held["soft_ffd"].spread, held["lean_ffd"].spread), (None, (1.0, 1.0, 1.0)))
        self.assertTrue(nodes.encloses(held["lean_ffd"]))
        self.assertIs(nodes.encloses(held["spill_ffd"]), False)

    def test_a_keyed_lattice_is_told_by_its_keys_whatever_it_is_called(self):
        """Bug, fixed 2026-12-29: a keyed lattice duplicated or renamed in Maya, whose rest under it kept the
        name it had, was no keyed lattice."""
        path = os.path.join(HERE, "ma_twins_of_a_name.ma.gz")
        with gzip.open(path, "rt", encoding="utf-8") as handle, tempfile.TemporaryDirectory() as folder:
            with open(os.path.join(folder, "twins.ma"), "w", encoding="utf-8") as plain:
                plain.write(handle.read())
            scene = ptk.MaText.load(plain.name)
        values = ptk.MaEval(scene)
        nodes = ptk.MaNodes(values, [n for n in scene.nodes.values() if not n.parents and scene.is_a(n, "transform") and not n.default])
        held = {step.node.name: (step.spread, step.keys is not None) for step in nodes.lattices.values()}
        self.assertEqual(held, dict.fromkeys(("cage_m", "cage_m1"), ((3.0, 3.0, 3.0), True)))


if __name__ == "__main__":
    unittest.main()

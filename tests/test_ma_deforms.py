# !/usr/bin/python
# coding=utf-8
"""Where a deformed mesh's points stand (``MaDeforms``), held against real Maya: each scene of
``ma_deforms.json.gz`` is a small file and what Maya 2025 played of it at three frames, a mesh's
points in its own space, or a node's world."""

import gzip
import json
import os
import time
import unittest

import numpy as np

from pythontk.file_utils.ma_file.ma_blend_shape import MaBlendShape
from pythontk.file_utils.ma_file.ma_cluster import MaCluster
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_shapes import MaMesh
from pythontk.file_utils.ma_file.ma_surface import MaSurface
from pythontk.file_utils.ma_file.ma_text import MaText
from pythontk.file_utils.ma_file.ma_unread import MaUnread

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class _Case(unittest.TestCase):
    #: Whose law no one has written down, so each is unknown, never near: a delta mush held in or
    #: given a part of the mesh alone.
    MAYAS = {"dm_inward", "dm_part"}
    NEAR = 2e-5

    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(FIXTURES, "ma_deforms.json.gz"), "rt", encoding="utf-8") as fh:
            cls.scenes = json.load(fh)

    def load(self, name):
        held = self.scenes[name]
        return MaEval(MaText.parse(held["ma"].encode("utf-8"))), held["truth"]

    @staticmethod
    def shape(values, name="m"):
        node = values.scene.find(name)[0]
        return node if node.type == "mesh" else next(iter(MaMesh.under(values, node)))

    def off(self, name):
        """``{a node: how far the farthest of what is read of it is from Maya's}``, ``None``
        where it is unknown."""
        values, truth = self.load(name)
        out = {}
        for frame, rows in truth.items():
            values.go(float(frame))
            for node, want in rows.items():
                if len(want) == 16:
                    got = values.world(values.scene.find(node)[0])
                else:
                    got = MaDeforms.points(values, self.shape(values, node))
                out[node] = None if got is None or node in out and out[node] is None else max(out.get(node, 0.0), float(np.abs(np.ravel(got) - want).max()))
        return out


class TestLaws(_Case):
    def test_each_point_stands_as_in_maya(self):
        """Blend shapes (in-betweens, past their ends, painted, hidden, live, before the skin and
        after it, two nodes, two meshes), skins (each way to bend, their envelope, one over
        another), lattices and bends of a part, clusters, delta mushes, moved vertices, tags, files
        of before Maya 2022, stacks drawn by lot (``s013``...); and what rides such a mesh, or is
        laid on it."""
        for name in self.scenes:
            with self.subTest(name):
                off = self.off(name)
                if name in self.MAYAS:
                    self.assertIn(None, off.values(), off)
                else:
                    self.assertEqual({node: by for node, by in off.items() if by is None or by > self.NEAR}, {})

    def test_what_is_unknown_is_no_surface(self):
        """So what rides it is told of, not placed near."""
        values, _truth = self.load("rv_delta")
        shape = self.shape(values, "skin")
        self.assertIsNotNone(MaSurface.of(values, shape))
        (mush,) = [node for node in values.scene.nodes.values() if node.type == "deltaMush"]
        mush.values["inwardConstraint"] = "0.5"  # what no one has written the law of
        values = MaEval(values.scene)
        self.assertIsNone(MaSurface.of(values, shape))
        self.assertEqual({values.scene.nodes[uid].name for uid in MaUnread(values.scene, values).motion()}, {"r_fol", "r_pop"})

    def test_a_mesh_is_worked_out_once_a_frame(self):
        values, _truth = self.load("all_mixed")
        shape, worked = self.shape(values), []
        inner = MaDeforms._moved

        def counted(held):
            worked.append(values.frame)
            return inner(held)

        MaDeforms._moved = counted
        try:
            for frame in (6.0, 12.0):
                values.go(frame)
                for _rider in range(30):
                    MaDeforms.points(values, shape)
                    MaSurface.of(values, shape)
        finally:
            MaDeforms._moved = inner
        self.assertEqual(worked, [6.0, 12.0])


class TestTargets(_Case):
    def test_a_target_past_its_ends_goes_on_as_its_last_two_go(self):
        along = [float(MaBlendShape.along([0.5, 1.0], which, -1.0)) for which in range(2)]
        self.assertEqual([round(a, 9) for a in along], [-2.0, 0.0])

    def test_one_is_hidden_by_both_its_switches_alone(self):
        """Bug, fixed 2026-12-24: one hidden by its folder alone was taken off, which Maya plays."""
        self.assertLess(self.off("bs_hidden")["m"], self.NEAR)


class TestCarried(_Case):
    """What of a mesh's history the other app makes itself, and what is said of the rest."""

    def said(self, name):
        values, _truth = self.load(name)
        found = MaUnread(values.scene, values).shapes()
        return {values.scene.nodes[uid].parents and values.scene.nodes[values.scene.nodes[uid].parents[0]].name: kind for uid, (kind, _node, _plug) in found.items()}

    def test_a_cluster_that_carries_plainly_is(self):
        for name in ("cl_part", "cl_turns", "cl_parented", "cl_relative", "cl_scaled", "cl_two_meshes", "cl_wired_pre", "cl_weighted_node"):
            with self.subTest(name):
                self.assertEqual(self.said(name), {})

    def test_a_place_told_in_singles_is_the_one_a_person_typed(self):
        # An app of single precision has a size of 1.2 as 1.2000000477: what it bound a cluster at and
        # what its node says are one place, near the origin or far from it.
        def held(size, at, single, share):
            return MaEval(MaText.parse("\n".join([
                'requires maya "2025";', "currentUnit -l centimeter -a degree -t film;",
                'createNode transform -n "m";', f'\tsetAttr ".t" -type "double3" {at} 0 0 ;', f'\tsetAttr ".s" -type "double3" {size} {size} {size} ;',
                'createNode mesh -n "mShape" -p "m";', 'createNode mesh -n "mShapeOrig" -p "m";', '\tsetAttr ".io" yes;',
                '\tsetAttr -s 3 ".vt[0:2]" 0 0 0 1 0 0 0 1 0;', '\tsetAttr -s 3 ".ed[0:2]" 0 1 0 1 2 0 2 0 0;', '\tsetAttr -ch 3 ".fc[0]" -type "polyFaces" f 3 0 1 2;',
                'createNode transform -n "over";', f'\tsetAttr ".t" -type "double3" {at} 0 0 ;', f'\tsetAttr ".s" -type "double3" {size} {size} {size} ;',
                'createNode transform -n "grip" -p "over";', 'createNode clusterHandle -n "gripShape" -p "grip";',
                'createNode cluster -n "cl";', f'\tsetAttr -s 3 ".wl[0].w[0:2]" 0 {share} {share};',
                f'\tsetAttr ".gm[0]" -type "matrix" {single} 0 0 0 0 {single} 0 0 0 0 {single} 0 {at} 0 0 1;',
                f'\tsetAttr ".pm" -type "matrix" {1 / single!r} 0 0 0 0 {1 / single!r} 0 0 0 0 {1 / single!r} 0 {-at / single!r} 0 0 1;',
                *(f'connectAttr "{a}" "{b}";' for a, b in (("mShapeOrig.w", "cl.ip[0].ig"), ("mShapeOrig.o", "cl.orggeom[0]"), ("grip.wm", "cl.ma"), ("gripShape.x", "cl.x"), ("cl.og[0]", "mShape.i"))),
            ]).encode("utf-8")))  # fmt: skip

        for at in (0, 2400, 250000):
            for share in (1, 0.5):
                for size, single, alike in ((120, 120.00000476837158, True), (120, 120.01, False)):
                    values = held(size, at, single, share)
                    owner, cluster = values.scene.find("m")[0], MaCluster.of(values, values.scene.find("cl")[0])
                    with self.subTest(at=at, share=share, single=single):
                        self.assertEqual(cluster.bound_at(values, owner) is None, alike)
                        self.assertEqual(cluster.stays(values), alike)

    def test_one_that_does_not_is_said(self):
        for name in ("cl_all", "cl_size", "cl_angle", "cl_pivots"):  # a shear, a size below nothing, a way round, an axis of its own
            with self.subTest(name):
                self.assertEqual(self.said(name), {"m": "cluster"})

    def test_a_lattice_a_bend_or_a_mush_by_shares_is_too(self):
        """Bug, fixed 2026-12-24: a lattice or a bend of a part, or painted, was left out."""
        for name in ("ff_painted", "nl_painted", "ff_part", "nl_part", "dm_painted", "dm_keyed", "dm_odd"):
            with self.subTest(name):
                self.assertEqual(self.said(name), {})

    def test_what_bends_a_mesh_before_shapes_that_land_near_is_carried(self):
        """Bug, fixed 2026-12-24: it was told of as left out, and was there."""
        for name in ("s034", "s151", "s163"):
            with self.subTest(name):
                self.assertEqual(self.said(name), {})

    def test_a_mush_only_maya_works_out_is_said(self):
        for name in ("dm_inward", "dm_part", "dm_long"):  # held in, a part alone, by how far each neighbor is
            with self.subTest(name):
                self.assertEqual(self.said(name), {"m": "deltaMush"})

    def test_one_that_hangs_on_a_joint_is_left_to_maya(self):
        """A joint is no object in the other app, whose cluster goes by one."""
        values, _truth = self.load("cl_parented")
        shape = self.shape(values)
        over = MaDeforms(values, shape, MaMesh.of(values, shape))
        (step,) = [step for step in over.mesh.order if step.type == "cluster"]
        handle, above, *_bound = MaCluster.of(values, step).held_by(values)
        self.assertEqual((handle.type, above.type), ("transform", "transform"))
        self.assertIsNotNone(over.pulls(step))
        above.type = "joint"
        self.assertIsNone(over.pulls(step))

    def test_a_mesh_bent_near_to_how_maya_does_stays_live_and_is_told_of(self):
        """Bug, fixed 2026-12-24: a skin of two ways to bend at once, one by dual quaternions of
        joints that are sized, and one of an envelope arrived bent another way, unsaid. None of them
        waits on Maya (``shapes``), which would sample its points and take it off its rig."""
        why = {
            "bs_after_skin": None, "bs_live_after": None, "bs_dq_front": ["Dual Quaternion of joints that are sized"], "sk_linear_env": None, "sk_still": None, "sk_still_moved": None,
            "bs_painted": None, "sk_blended": ["Weight Blended"], "bs_plain": None, "bs_front_skin": None, "bs_between": None,
        }  # fmt: skip
        for name, held in why.items():
            with self.subTest(name):
                values, _truth = self.load(name)
                unread = MaUnread(values.scene, values)
                self.assertEqual(([kind for kind, _node, _plug in unread.shapes().values()], list(unread.near().values())), ([], [held] if held else []))
                said = [line for line in unread.sentences() if "near to how it does in Maya" in line]
                self.assertEqual(len(said), 1 if held else 0)


class TestTags(_Case):
    def test_an_expression_names_what_maya_takes_it_to(self):
        """From left to right, with no precedence; one said any other way names nothing."""
        values, _truth = self.load("cl_part")
        shape = self.shape(values)
        over = MaDeforms(values, shape, MaMesh.of(values, shape))
        step = over.mesh.order[-1]
        named = lambda said: set(np.flatnonzero(over._tagged(said, step, 54)).tolist())  # noqa: E731
        pull, left, back = named("pull"), named("left"), named("back")
        self.assertEqual(pull, set(range(10, 41)))
        self.assertEqual(named("*"), set(range(54)))
        self.assertEqual(named("p*"), pull)
        self.assertEqual((named("pull + left"), named("pull - left"), named("pull ^ left")), (pull | left, pull - left, pull & left))
        self.assertEqual(named("!pull"), set(range(54)) - pull)
        self.assertEqual(named("back + pull - pull"), (back | pull) - pull)
        self.assertEqual(named("back + (pull - pull)"), back)
        self.assertEqual([named(said) for said in ("", "pull left", "pull | left", "vtx[3]", "none")], [set()] * 5)


class TestCost(unittest.TestCase):
    def test_a_face_of_20000_points_is_cheap(self):
        """Thirty rivets on one, shapes and a skin and a cluster over it, at each of 20 frames: the
        mesh is worked out once a frame, by arrays."""
        side, steps = 142, 20
        count = side * side
        grid = [(x / 10.0, 0.0, z / 10.0) for z in range(side) for x in range(side)]
        words = lambda rows: " ".join(f"{v:.6g}" for row in rows for v in row)  # noqa: E731
        edges, ends, faces = [], {}, []

        def edge(a, b):
            key = min(a, b), max(a, b)
            if key not in ends:
                ends[key] = len(edges)
                edges.append((*key, 0))
            return ends[key] if key == (a, b) else -ends[key] - 1

        for z in range(side - 1):
            for x in range(side - 1):
                a = z * side + x
                loop = (a, a + side, a + side + 1, a + 1)
                faces.append(f"f 4 {' '.join(str(edge(p, q)) for p, q in zip(loop, loop[1:] + loop[:1]))} mu 0 4 {' '.join(map(str, loop))}")
        mesh = [
            'createNode transform -n "m";', 'createNode mesh -n "mShape" -p "m";', 'createNode mesh -n "mShapeOrig" -p "m";', '\tsetAttr ".io" yes;',
            '\tsetAttr ".uvst[0].uvsn" -type "string" "map1";', f'\tsetAttr -s {count} ".uvst[0].uvsp[0:{count - 1}]" -type "float2" {words((x / 14.2, z / 14.2) for x, _y, z in grid)} ;',
            '\tsetAttr ".cuvs" -type "string" "map1";', f'\tsetAttr -s {count} ".vt[0:{count - 1}]" {words(grid)} ;',
            f'\tsetAttr -s {len(edges)} ".ed[0:{len(edges) - 1}]" {words(edges)} ;', f'\tsetAttr -s {len(faces)} -ch {4 * len(faces)} ".fc[0:{len(faces) - 1}]" -type "polyFaces" {" ".join(faces)} ;',
        ]  # fmt: skip
        joints = ['createNode joint -n "a";', 'createNode joint -n "b" -p "a";', '\tsetAttr ".t" -type "double3" 7 0 0 ;']
        bent = [
            'createNode blendShape -n "shp";', '\tsetAttr ".w[0]" 0.5;', '\tsetAttr ".it[0].itg[0].iti[6000].ipt" -type "pointArray" ' + f"{count} " + " ".join("0 0.1 0 1" for _ in range(count)) + " ;",
            f'\tsetAttr ".it[0].itg[0].iti[6000].ict" -type "componentList" 1 "vtx[0:{count - 1}]";', 'createNode skinCluster -n "sk";',
            f'\tsetAttr -s {count} ".wl";', *(f'\tsetAttr -s 2 ".wl[{i}].w[0:1]" {1 - x / 14.2:.4f} {x / 14.2:.4f};' for i, (x, _y, _z) in enumerate(grid)),
            '\tsetAttr ".pm[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1;', '\tsetAttr ".pm[1]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 -7 0 0 1;',
            'createNode transform -n "grip";', 'createNode clusterHandle -n "gripShape" -p "grip";', 'createNode cluster -n "cl";', f'\tsetAttr -s {count} ".wl[0].w[0:{count - 1}]" {" ".join(f"{(i % 11) / 10:.1f}" for i in range(count))};',
            'createNode animCurveTA -n "turn";', '\tsetAttr -s 2 ".ktv[0:1]" 1 0 20 60;', 'createNode animCurveTL -n "lift";', '\tsetAttr -s 2 ".ktv[0:1]" 1 0 20 3;',
        ]  # fmt: skip
        wires = [
            ("mShapeOrig.w", "shp.ip[0].ig"), ("mShapeOrig.o", "shp.orggeom[0]"), ("shp.og[0]", "sk.ip[0].ig"), ("mShapeOrig.o", "sk.orggeom[0]"), ("a.wm", "sk.ma[0]"), ("b.wm", "sk.ma[1]"),
            ("sk.og[0]", "cl.ip[0].ig"), ("mShapeOrig.o", "cl.orggeom[0]"), ("grip.wm", "cl.ma"), ("gripShape.x", "cl.x"), ("cl.og[0]", "mShape.i"), ("turn.o", "b.rz"), ("lift.o", "grip.ty"),
        ]  # fmt: skip
        riders = []
        for i in range(30):
            riders += [f'createNode transform -n "r{i}";', f'createNode follicle -n "r{i}Shape" -p "r{i}";', f'\tsetAttr ".pu" {0.1 + i / 40:.3f};', f'\tsetAttr ".pv" {0.9 - i / 40:.3f};']
            wires += [("mShape.o", f"r{i}Shape.inm"), ("mShape.wm", f"r{i}Shape.iwm"), (f"r{i}Shape.ot", f"r{i}.t"), (f"r{i}Shape.or", f"r{i}.r")]
        text = "\n".join(['requires maya "2025";', "currentUnit -l centimeter -a degree -t film;", *mesh, *joints, *bent, *riders, *(f'connectAttr "{a}" "{b}";' for a, b in wires), ""])
        values = MaEval(MaText.parse(text.encode("utf-8")))
        nodes = [values.scene.find(f"r{i}")[0] for i in range(30)]
        values.go(1.0)
        first = [values.world(node) for node in nodes]  # what is read once
        start = time.perf_counter()
        for frame in range(1, steps + 1):
            values.go(float(frame))
            last = [values.world(node) for node in nodes]
        each = (time.perf_counter() - start) / steps
        self.assertGreater(max(abs(a - b) for p, q in zip(first, last) for a, b in zip(p, q)), 1.0)
        print(f"\n20164 points, 30 rivets: {1000.0 * each:.0f} ms a frame")
        self.assertLess(each, 3.0)  # it took 6 to 7 where 0.4 does now, on a machine that is busy


if __name__ == "__main__":
    unittest.main()

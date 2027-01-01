# !/usr/bin/python
# coding=utf-8
"""What the steps live in a mesh's history that keep its points and faces make of it
(``ma_mesh_steps``), beside what Maya 2025 gives for each."""

import gzip
import json
import os
import unittest
from collections import Counter

import pythontk as ptk

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class _Case(unittest.TestCase):
    """A scene of a mesh a step, each by unusual numbers; one no law covers is ``not_<...>``."""

    SCENE = ""

    @classmethod
    def setUpClass(cls):
        if not cls.SCENE:
            raise unittest.SkipTest("the base of the others")
        with gzip.open(os.path.join(FIXTURES, f"{cls.SCENE}.ma.gz"), "rb") as fh:
            cls.scene = ptk.MaText.parse(fh.read())
        with gzip.open(os.path.join(FIXTURES, f"{cls.SCENE}.json.gz"), "rt") as fh:
            cls.truth = json.load(fh)
        cls.values = ptk.MaEval(cls.scene)

    def mesh(self, name):
        return ptk.MaMesh.of(self.values, self.scene.find(f"{name}Shape")[0])


class TestMapSteps(_Case):
    SCENE = "ma_uv_laws"
    #: Those whose seam runs through faces: which number a UV on it has, no file says.
    SEAMED = ("cyl_", "sph_", "chain_round")

    def test_each_set_is_as_maya_lays_it(self):
        """Bug, fixed 2026-12-30: all but UVs moved by hand were passed over, so the mesh arrived with
        those from before the step."""
        for name, sets in self.truth["uvs"].items():
            if name.startswith("not_"):
                continue
            with self.subTest(name):
                mesh = self.mesh(name)
                held = {named: (points, loops) for named, points, loops in mesh.uv_sets}
                self.assertEqual((mesh.unlaid, mesh.behind), ([], []))
                self.assertEqual({named for named, (_points, loops) in held.items() if any(loops)}, {named for named, (_points, counts, _ids) in sets.items() if any(counts)})
                for named, (want, counts, ids) in sets.items():
                    points, loops = held.get(named, ([], [None] * len(counts)))
                    self.assertEqual([len(loop or ()) for loop in loops], counts)
                    ours = [i for loop in loops for i in loop or ()]
                    self.assertLess(max((abs(a - b) for i, j in zip(ours, ids) for a, b in zip(points[i], want[j])), default=0.0), 2e-6)
                    if not name.startswith(self.SEAMED):
                        self.assertEqual((len(points), ours), (len(want), ids))

    def test_an_edge_is_as_hard_as_the_step_makes_it(self):
        """Bug, fixed 2026-12-30: a ``polySoftEdge`` was passed over."""
        for name, want in self.truth["hard"].items():
            if name.startswith("soft_"):
                with self.subTest(name):
                    mesh = self.mesh(name)
                    self.assertEqual(([at for at, (_a, _b, hard) in enumerate(mesh.edges) if hard], mesh.unlaid), (want, []))

    def test_what_no_law_covers_is_named_and_the_set_kept(self):
        """One that sews and moves, one of Maya's own layouts, one that strews, one by the number of a
        UV that the file does not say, and one over a mesh something bends."""
        told = {name: self.mesh(name).unlaid for name in self.truth["uvs"] if name.startswith("not_")}
        self.assertEqual(told, {
            "not_sewmove": [("UVs", "polyMapSewMove", "map1")], "not_auto": [("UVs", "polyAutoProj", "map1")],
            "not_laid": [("UVs", "polyLayoutUV", "map1")], "not_spray": [("UVs", "polyMoveUV", "map1")],
            "not_round": [("UVs", "polyTweakUV", "map1")], "not_bent": [("UVs", "polyPlanarProj", "map1"), ("hard edges", "polySoftEdge", "")],
        })  # fmt: skip
        self.assertEqual([line.partition(" before steps still live in the history (")[2] for line in ptk.MaUnread(self.scene, self.values).sentences() if "still live in the history" in line], [
            "polyAutoProj, polyLayoutUV, polyMapSewMove, polyMoveUV, polyPlanarProj, polyTweakUV). Deleting the history in Maya and saving brings the result.",
            "polySoftEdge). Deleting the history in Maya and saving brings the result.",
        ])  # fmt: skip


class TestPointSteps(_Case):
    SCENE = "ma_point_steps"

    def test_each_point_goes_where_maya_takes_it(self):
        """Bug, fixed 2026-12-30: a step that moves points, edges or faces, or turns faces round, was
        passed over with all after it. About a pivot, in the world or not, along each part's own
        axes, to a border, on a part that faces along X or nearly; each on what the one before left, UVs and
        edges between faces turned against each other too."""
        for name, want in self.truth.items():
            if name.startswith("not_"):
                continue
            with self.subTest(name):
                mesh = self.mesh(name)
                self.assertEqual((mesh.behind, mesh.unlaid), ([], []))
                self.assertLess(max(abs(a - b) for ours, theirs in zip(mesh.points, want["points"]) for a, b in zip(ours, theirs)), 1e-5)
                self.assertEqual(mesh.faces, want["faces"])
                met = Counter(edge for edges in mesh.face_edges for edge in edges)
                self.assertEqual([at for at, edge in enumerate(mesh.edges) if edge[2] and met[at] > 1], [at for at in want["hard"] if met[at] > 1])
                ((_name, points, loops),), (ids, uvs) = mesh.uv_sets, want["uvs"]
                self.assertEqual([i for loop in loops for i in loop], ids)
                self.assertLess(max(abs(a - b) for ours, theirs in zip(points, uvs) for a, b in zip(ours, theirs)), 2e-6)

    def test_one_no_law_covers_is_named(self):
        """One that strews, one along a way of its own, one that draws a face in or pulls it, edges
        between faces that face apart, faces made to face alike, and one over a mesh something bends."""
        names = [name for name in self.truth if name.startswith("not_")]
        self.assertEqual({name: len(self.mesh(name).behind) for name in names}, dict.fromkeys(names, 1))
        self.assertEqual(len(names), 11)


class TestWhereALawTurns(_Case):
    """Bugs, fixed 2026-12-30: places that UVs laid anew leave free, taken up in another order; the tile of the mean
    taken for that of the least; two faces that run the same way held hard whatever came after; a step that is switched
    off done all the same; a size below the least a wire may give drawn as it says; a cube cut in depth laid evenly."""

    SCENE = "ma_step_laws"
    #: What Maya decides by how it rounds, or only its own layouts say, is named; each where the mesh is not as Maya has it.
    TOLD = {
        "tile_told_between": ("unlaid", [("UVs", "polyNormalizeUV", "map1")]),  # the mean of a face is where two tiles meet
        "seam_ball_plane": ("unlaid", [("UVs", "polySphProj", "map1")]),  # an edge through the axis, half a turn at a rounding
        "seam_ball_tipped": ("unlaid", [("UVs", "polySphProj", "map1")]),
        "seam_can_plane": ("unlaid", [("UVs", "polyCylProj", "map1")]),
        "seam_can_tipped": ("unlaid", [("UVs", "polyCylProj", "map1")]),
        "alike_flip": ("unlaid", [("UVs", "polyFlipUV", "map1")]),  # a set cut between faces that run the same way
        "alike_cut": ("unlaid", [("UVs", "polyMapCut", "map1")]),
        "told_nothing": ("behind", ["polyMoveVertex6"]),  # a step that gives no mesh on
        "told_copied": ("unlaid", [("UVs", "copyUVSet", "two")]),  # of one not known, the first of the two laid anew since
    }

    def test_each_is_as_maya_has_it(self):
        for name, want in self.truth.items():
            if name in self.TOLD:
                continue
            with self.subTest(name):
                mesh = self.mesh(name)
                self.assertEqual((mesh.behind, mesh.unlaid), ([], []))
                self.assertLess(max(abs(a - b) for ours, theirs in zip(mesh.points, want["points"]) for a, b in zip(ours, theirs)), 1e-5)
                self.assertEqual(mesh.faces, want["faces"])
                met = Counter(edge for edges in mesh.face_edges for edge in edges)
                self.assertEqual([at for at, edge in enumerate(mesh.edges) if edge[2] and met[at] > 1], [at for at in want["hard"] if met[at] > 1])
                (points, loops), (uvs, counts, ids) = {held: rows for held, *rows in mesh.uv_sets}["map1"], want["uvs"]["map1"]
                self.assertEqual([len(loop or ()) for loop in loops], counts)
                ours = [i for loop in loops for i in loop or ()]
                self.assertLess(max(abs(a - b) for i, j in zip(ours, ids) for a, b in zip(points[i], uvs[j])), 2e-6)
                if not name.startswith("seam_"):  # which number a UV on a seam has, no file says
                    self.assertEqual((len(points), ours), (len(uvs), ids))

    def test_what_is_not_is_named(self):
        self.assertEqual({name: getattr(self.mesh(name), self.TOLD[name][0]) for name in self.TOLD}, {name: said for name, (_where, said) in self.TOLD.items()})

    def test_a_point_moved_by_hand_goes_as_far_in_another_unit(self):
        """Bug, fixed 2026-12-30: taken a hundred times too far in a file saved in meters: Maya writes that in centimeters
        whatever the scene counts in."""
        for unit, wide in (("centimeter", 200), ("meter", 2)):
            text = f"""//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l {unit} -a degree -t film;
createNode transform -n "a";
createNode mesh -n "aShape" -p "a";
createNode polyPlane -n "p";
	setAttr ".w" {wide};
	setAttr ".h" {wide};
	setAttr ".sw" 2;
	setAttr ".sh" 2;
createNode polyTweak -n "t";
	setAttr -s 2 ".tk";
	setAttr ".tk[4]" -type "float3" 0 50 0;
connectAttr "p.out" "t.ip";
connectAttr "t.out" "aShape.i";
"""
            values = ptk.MaEval(ptk.MaText.parse(text.encode()))
            self.assertEqual([ptk.MaMesh.of(values, values.scene.find("aShape")[0]).points[at] for at in (0, 4)], [(-100, 0, 100), (0, 50, 0)])


if __name__ == "__main__":
    unittest.main()

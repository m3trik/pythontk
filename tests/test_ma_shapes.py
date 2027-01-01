# !/usr/bin/python
# coding=utf-8
"""What a ``.ma`` states of a shape, read as Maya shows it: the meshes and circles its
creation nodes make (``fixtures/ma_primitives``: each setting of each, with the points, the
faces, the UVs and the hard edges Maya gave it; ``fixtures/ma_primitive_numbers``: how it numbers
them), a mesh's moved points and a skin's weights."""

import gzip
import json
import os
import unittest

import numpy as np

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh, MaSkin

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'


def held(name):
    with gzip.open(os.path.join(FIXTURES, name), "rb") as packed:
        return packed.read()


def far(ours, theirs):
    """How far the farthest number of two like lists of rows is off."""
    if [len(row) for row in ours] != [len(row) for row in theirs]:
        return float("inf")
    return ptk.RigVerify.worst([0.0, *(abs(a - b) for x, y in zip(ours, theirs) for a, b in zip(x, y))])


class TestPrimitives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = ptk.MaText.parse(held("ma_primitives.ma.gz"))
        cls.values = ptk.MaEval(cls.scene)
        cls.truth = json.loads(held("ma_primitives.json.gz"))

    def shape(self, name):
        return self.scene.nodes[self.scene.find(name)[0].children[0]]

    def test_every_mesh_a_creation_node_makes_is_the_one_maya_makes(self):
        kinds = set()
        for name, said in self.truth.items():
            if said["kind"] == "makeNurbCircle":
                continue
            kinds.add(said["kind"])
            with self.subTest(kind=said["kind"], made=said["row"]):
                mesh = MaMesh.of(self.values, self.shape(name))
                self.assertIsNotNone(mesh)
                self.assertEqual(mesh.behind, [])
                self.assertEqual([list(face) for face in mesh.faces], said["faces"])
                self.assertLess(far(mesh.points, said["points"]), 2e-5)
                self.assertEqual(sorted(sorted(edge[:2]) for edge in mesh.edges if edge[2]), said["hard"])
                if not said["uv"]:
                    self.assertEqual(mesh.uv_sets, [])
                    continue
                [(_name, points, faces)] = mesh.uv_sets
                self.assertEqual(len(points), said["n"])
                for face, stated in zip(faces, said["uv"]):
                    self.assertLess(far([points[at] for at in face], stated), 1e-5)
        self.assertEqual(kinds, {f"poly{kind}" for kind in "Cube Plane Cylinder Cone Sphere Torus Pipe Prism Pyramid".split()})

    def test_every_point_edge_and_face_is_numbered_as_maya_numbers_it(self):
        """What a file says of a mesh its history makes (a weight, a moved point, a tag) it says by
        number: ``fixtures/ma_primitive_numbers`` cuts each kind along each of its ways."""
        scene, truth = ptk.MaText.parse(held("ma_primitive_numbers.ma.gz")), json.loads(held("ma_primitive_numbers.json.gz"))
        values = ptk.MaEval(scene)
        for name, said in truth.items():
            with self.subTest(made=name, by=said["kw"]):
                mesh = MaMesh.of(values, scene.nodes[scene.find(name)[0].children[0]])
                self.assertLess(far([point[:3] for point in mesh.points], said["p"]), 2e-5)
                self.assertEqual([list(edge[:2]) for edge in mesh.edges], said["e"])
                corners = iter(said["v"])
                self.assertEqual([list(face) for face in mesh.faces], [[next(corners) for _ in range(count)] for count in said["c"]])
                for face, edges in zip(mesh.faces, mesh.face_edges):
                    ends = [{a, b} for a, b in zip(face, [*face[1:], face[0]])]
                    self.assertEqual([{*mesh.edges[at][:2]} for at in edges], ends)

    def test_every_circle_and_arc_is_the_one_maya_makes(self):
        for name, said in self.truth.items():
            if said["kind"] != "makeNurbCircle":
                continue
            with self.subTest(made=said["row"]):
                curve = MaCurveShape.of(self.values, self.shape(name))
                self.assertEqual((curve.degree, curve.form), (said["degree"], said["form"]))
                self.assertLess(far([curve.knots], [said["knots"]]), 1e-5)
                self.assertLess(far([point[:3] for point in curve.points], said["points"]), 2e-5)


class TestMovedPoints(unittest.TestCase):
    """Points moved on the mesh that is drawn (``pnts``), whose shape its history makes."""

    MOVED = [(-0.5, -0.5, 0.5), (0.75, -0.5, 0.5), (-0.5, 0.5, 0.5), (0.5, 1.0, 0.5)]

    def test_over_what_makes_it(self):
        scene = ptk.MaText.parse(
            (
                HEAD
                + """createNode transform -n "live";
createNode mesh -n "liveShape" -p "live";
	setAttr -s 2 ".pt";
	setAttr ".pt[1]" -type "float3" 0.25 0 0 ;
	setAttr ".pt[3]" -type "float3" 0 0.5 0 ;
createNode polyCube -n "polyCube1";
connectAttr "polyCube1.out" "liveShape.i";
"""
            ).encode()
        )
        mesh = MaMesh.of(ptk.MaEval(scene), scene.find("liveShape")[0])
        self.assertLess(far(mesh.points[:4], self.MOVED), 1e-9)

    def test_once_where_the_mesh_states_its_points_itself(self):
        scene = ptk.MaText.parse(
            (
                HEAD
                + """createNode transform -n "own";
createNode mesh -n "ownShape" -p "own";
	setAttr ".pt[1]" -type "float3" 0 1 0 ;
	setAttr -s 3 ".vt[0:2]" 0 0 0 1 0 0 0 0 1;
	setAttr -s 3 ".ed[0:2]" 0 1 0 1 2 0 2 0 0;
	setAttr -s 1 ".fc[0]" -type "polyFaces" f 3 0 1 2;
"""
            ).encode()
        )
        mesh = MaMesh.of(ptk.MaEval(scene), scene.find("ownShape")[0])
        self.assertLess(far(mesh.points, [(0, 0, 0), (1, 1, 0), (0, 0, 1)]), 1e-9)


class TestColorSets(unittest.TestCase):
    """A color set states one number a point for an alpha alone, three for a color with none, four for both
    (``rprt``, left out for both). Each reads as Maya shows it: black under the alpha, or solid."""

    def test_each_kind_reads_as_maya_shows_it(self):
        scene = ptk.MaText.parse(
            (
                HEAD
                + """createNode transform -n "own";
createNode mesh -n "ownShape" -p "own";
	setAttr -s 3 ".clst";
	setAttr ".clst[0].clsn" -type "string" "shade";
	setAttr ".clst[0].rprt" 1;
	setAttr -s 3 ".clst[0].clsp[0:2]"  0.25 0.5 0.75;
	setAttr ".clst[1].clsn" -type "string" "tint";
	setAttr ".clst[1].rprt" 3;
	setAttr -s 2 ".clst[1].clsp[0:1]"  0.25 0.5 0.75 1 0 0.5;
	setAttr ".clst[2].clsn" -type "string" "both";
	setAttr -s 2 ".clst[2].clsp[0:1]"  0.25 0.5 0.75 0.125 1 0 0.5 0;
	setAttr -s 3 ".vt[0:2]" 0 0 0 1 0 0 0 0 1;
	setAttr -s 3 ".ed[0:2]" 0 1 0 1 2 0 2 0 0;
	setAttr -s 1 ".fc[0]" -type "polyFaces" f 3 0 1 2 mc 0 3 0 1 2 mc 1 3 0 1 1 mc 2 3 1 0 -1;
"""
            ).encode()
        )
        mesh = MaMesh.of(ptk.MaEval(scene), scene.find("ownShape")[0])
        self.assertEqual(
            mesh.color_sets,
            [
                ("shade", [(0.0, 0.0, 0.0, 0.25), (0.0, 0.0, 0.0, 0.5), (0.0, 0.0, 0.0, 0.75)], [[0, 1, 2]]),
                ("tint", [(0.25, 0.5, 0.75, 1.0), (1.0, 0.0, 0.5, 1.0)], [[0, 1, 1]]),
                ("both", [(0.25, 0.5, 0.75, 0.125), (1.0, 0.0, 0.5, 0.0)], [[1, 0, -1]]),
            ],
        )


class TestWeights(unittest.TestCase):
    def test_a_row_stated_alone(self):
        """Maya states 500 points at a time: the last of 501 stands alone."""
        scene = ptk.MaText.parse(
            (
                HEAD
                + """createNode skinCluster -n "skin";
	setAttr -s 3 ".wl";
	setAttr ".wl[0:1].w"
		1 0 1
		2 0 0.5 1 0.5;
	setAttr ".wl[2].w"
		2 0 0.25 1 0.75;
"""
            ).encode()
        )
        weights = MaSkin._weights(ptk.MaEval(scene), scene.find("skin")[0])
        self.assertEqual(weights, {0: {0: 1.0}, 1: {0: 0.5, 1: 0.5}, 2: {0: 0.25, 1: 0.75}})


class TestLooseWeights(unittest.TestCase):
    """2026-12-24: a point's weights that do not add up to 1 (automatic weights with *Deform*
    switched off on a bone after). What is missing was given to the point where it stands,
    where Maya gives it nothing and draws the point toward the origin, up to 7 m on a set of
    random scenes. Each place is Maya 2025's own."""

    POINTS = [(5, 2.5, 1.5), (7, 2.5, 1.5), (5, 3.5, 1.5), (7, 3.5, 1.5), (5, 3.5, 0.5), (7, 3.5, 0.5)]
    WEIGHTS = [(0.25, 0.25), (1.0, 0.6), (0, 0), (0.5, 0.5), (0, 0.5), (1.6, 0)]
    MAYA = {
        (0, 0): [(1.5163, 2.2251, 0.9903), (7.0602, 10.5739, 2.3612), (5.0, 3.5, 1.5), (3.4002, 6.7204, 1.6287), (0.5608, 1.1624, 0.25), (6.8451, 14.1134, 1.5097)],
        (0, 2): [(3.0327, 4.4502, 1.9806), (4.4126, 6.6087, 1.4757), (5.0, 3.5, 1.5), (3.4002, 6.7204, 1.6287), (1.1215, 2.3247, 0.5), (4.2782, 8.8209, 0.9436)],
        (1, 0): [(1.7952, 1.5361, 1.8982), (6.2347, 11.1325, 1.4705), (5.0, 3.5, 1.5), (3.115, 6.8639, 1.8801), (1.7399, -1.0929, 0.25), (6.2451, 12.9134, -0.2903)],
        (1, 2): [(2.6286, 4.5192, 2.2052), (4.2084, 6.739, 1.6605), (5.0, 3.5, 1.5), (3.115, 6.8639, 1.8801), (1.1215, 2.3247, 0.5), (4.2782, 8.8209, 0.9436)],
    }  # fmt: skip

    def bound(self, weights, volume=False, settings=None):
        """``(the scene, its evaluator, its skin)``: two joints, bound and then moved."""
        still = [[float(i == k) for k in range(4)] for i in range(4)]
        scene = ptk.MaText.new()
        shape = scene.make("mesh", "mShape", scene.make("transform", "m"))
        joints = [scene.make("joint", name) for name in "ab"]
        binds = [still, [*still[:3], [-4.0, 0.0, 0.0, 1.0]]]
        rows = [[word for k, weight in enumerate(row) if weight for word in (str(k), repr(weight))] for row in weights]
        parts = ptk.MaParts(scene)
        pose = parts.pose({joint.id: still for joint in joints}, lambda node: still)
        parts.skin(shape, (shape, "o"), "skin", list(zip(joints, binds)), rows, pose, volume=volume, settings=settings)
        for joint, place, turn, size in zip(joints, ((1, 2, 3), (4, 0, 0)), ((20, 30, 40), (0, 0, 70)), (1.0, 1.2)):
            scene.put(joint, "t", *place, kind="double3")
            scene.put(joint, "r", *turn, kind="double3")
            scene.put(joint, "s", size, 1.0, 1.0, kind="double3")
        return scene, ptk.MaEval(scene), scene.find("skin")[0]

    def test_a_point_is_drawn_where_maya_draws_it(self):
        for (method, mode), want in self.MAYA.items():
            with self.subTest(method=method, mode=mode):
                _scene, values, skin = self.bound(self.WEIGHTS, bool(method), {"normalizeWeights": mode})
                self.assertLess(far(MaSkin(values, skin).moved(self.POINTS), want), 2e-4)

    def test_a_writer_whose_weights_are_shares_says_so(self):
        """*Post* divides each by their sum as it draws, the painted numbers kept. A skin whose
        weights add up says what a bind does, and neither is a setting a person made."""
        for weights, mode in ((self.WEIGHTS, 2), ([(0.3, 0.7), (0, 0), (1.0, 0)], 1)):
            with self.subTest(mode=mode):
                _scene, values, skin = self.bound(weights)
                self.assertEqual(values.number(skin, "normalizeWeights"), mode)
                self.assertEqual(MaSkin.settings(values, skin), {})
        for weights, mode in ((self.WEIGHTS, 1), ([(0.3, 0.7)], 2)):  # one a person chose is kept
            _scene, values, skin = self.bound(weights, settings={"normalizeWeights": mode})
            self.assertEqual(MaSkin.settings(values, skin), {"normalizeWeights": mode})

    def test_a_skin_that_draws_loose_weights_is_named(self):
        """Another app takes them as shares, so such a point lands off: said, not silent."""
        for settings, named in ((None, False), ({"normalizeWeights": 1}, True)):
            scene, values, _skin = self.bound(self.WEIGHTS, settings=settings)
            said = [line for line in ptk.MaUnread(scene, values).sentences() if "do not add up to 1" in line]
            self.assertEqual(len(said), int(named), said)


class TestMovedSkins(unittest.TestCase):
    """2026-12-23, ``ma_moved_skins``: skins whose mesh stands elsewhere than they count from. A
    skin gives its mesh in the mesh's own space, taken there out of the place it counts from
    (*Relative Space*), so a mesh its transforms move since its bind moves twice."""

    @classmethod
    def setUpClass(cls):
        cls.scene = ptk.MaText.parse(held("ma_moved_skins.ma.gz"))
        cls.truth = json.loads(held("ma_moved_skins.json.gz"))

    def test_each_point_is_where_maya_draws_it(self):
        """A skin that counts from its mesh (Local) or from a node (Custom) gave what one that
        counts from the world does, up to 77 cm off."""
        values = ptk.MaEval(self.scene)
        for frame, said in self.truth.items():
            values.go(float(frame))
            for name in [name for name in said if name.endswith(".points")]:
                with self.subTest(mesh=name, frame=frame):
                    node = self.scene.find(name.partition(".")[0])[0]
                    mesh = MaMesh.of(values, next(iter(MaMesh.under(values, node))))
                    world = values.world(node)
                    drawn = [ptk.MaMatrix.point(point, world) for point in MaSkin(values, mesh.skin).moved(mesh.points)]
                    self.assertLess(far(drawn, [said[name][at : at + 3] for at in range(0, len(said[name]), 3)]), 2e-3)

    def test_what_its_transforms_move_too_is_told_with_what_its_skin_counts_from(self):
        values = ptk.MaEval(self.scene)
        roots = [node for node in self.scene.nodes.values() if self.scene.is_a(node, "transform") and not node.parents]
        nodes = ptk.MaNodes(values, roots, (1, 20))
        named = {uid: node.name for uid, node in nodes.nodes.items()}
        twice = {named[uid]: (named.get(space), [round(float(at), 6) for at in place[:3, 3]]) for uid, (space, place) in nodes.twice.items()}
        still = {"one": 10.0, "two": 15.0, "both": 20.0, "own": 25.0, "put": 30.0, "free": 35.0, "parted": 55.0}
        self.assertEqual(twice, {**{name: (None, [at, 0.0, 0.0]) for name, at in still.items()}, "other": (None, [41.0, 0.5, 0.0]), "spaced": ("custom", [0.0, 0.0, 0.0])})
        self.assertEqual(values.frame, values.saved_frame, "and the scene stands where it was saved")

    def test_a_mesh_moved_since_its_bind_does_not_ride(self):
        """One that takes nothing of what it hangs under stood as its skin alone places it."""
        roots = [node for node in self.scene.nodes.values() if self.scene.is_a(node, "transform") and not node.parents]
        nodes = ptk.MaNodes(ptk.MaEval(self.scene), roots, (1, 20))
        self.assertEqual({node.name: (node.rides, node.free) for node in nodes.nodes.values() if node.rides or node.free}, {"usual_geo": (True, False), "free": (False, True)})


class TestStandingSkins(unittest.TestCase):
    """2026-12-24: a skin that takes its mesh as that stands over a node at each frame, as an
    Armature modifier takes one its armature does not carry. The node and the mesh each move by
    themselves since the bind, and the joints under the node. Each place is Maya 2025's own."""

    POINTS = [(5, 2.5, 1.5), (7, 2.5, 1.5), (5, 3.5, 1.5), (7, 3.5, 1.5), (5, 3.5, 0.5), (7, 3.5, 0.5)]
    MAYA = {
        True: [(0.311, 5.8726, 0.3731), (1.1065, 6.2902, -1.456), (-0.7153, 4.1476, -0.5567), (-0.3805, 4.3645, -2.374), (0.3705, 1.7357, -2.35), (-0.3622, 5.6984, -2.3215)],
        False: [(2.5801, 7.2438, -1.4249), (1.7228, 7.7873, -1.9905), (-0.8883, 5.9934, 0.4683), (-2.5917, 6.3987, 0.2972), (-3.6442, 3.1992, 1.0737), (-0.8174, 7.4543, -1.6788)],
    }  # fmt: skip

    def standing(self, under=True, then=None):
        """``(the scene, its mesh, its skin)``: over an armature's node or the world, which stood
        at *then*, by default where it did."""
        scene = ptk.MaText.new()
        mesh = scene.make("transform", "m")
        whole, shape = scene.make("mesh", "mShapeOrig", mesh, 'setAttr ".io" yes'), scene.make("mesh", "mShape", mesh)
        rig = scene.make("transform", "rig") if under else None
        root = scene.make("joint", "a", rig)
        joints = [root, scene.make("joint", "b", root)]

        def put(node, *rows):
            for plug, row in zip("trs", rows):
                scene.put(node, plug, *row, kind="double3")

        put(joints[1], (3, 0, 0))
        put(mesh, (1, 0, 0), (0, 30, 0))
        if under:
            put(rig, (1, 2, 0), (10, 20, 30), (2, 2, 2))
        world = lambda node: np.array(ptk.MaEval(scene).world(node)).reshape(4, 4)  # noqa: E731
        rests, stood, parts = {joint.id: world(joint) for joint in joints}, world(rig) if under else None, ptk.MaParts(scene)
        ends, soft, sides = parts.edges(np.array([0, 1, 3, 2, 2, 3, 5, 4]), np.array([4, 4]))
        parts.mesh(whole, np.array(self.POINTS, "f8"), ends, soft, sides, [4, 4])
        rows = [["0", repr(1 - weight), "1", repr(weight)] for weight in (0.0, 0.25, 0.5, 0.75, 1.0, 0.4)]
        binds = [(joint, np.linalg.inv(rests[joint.id])) for joint in joints]
        settings = {"relativeSpaceMode": MaSkin.LOCAL}
        skin, _plug = parts.skin(whole, (whole, "w"), "skin", binds, rows, parts.pose(rests, world), world(mesh), settings=settings)
        scene.wire(skin, "og[0]", shape, "i")
        if under:
            over = scene.make("multMatrix", "over")
            scene.wire(mesh, "wm", over, "i[0]")
            scene.wire(rig, "wim", over, "i[1]")
            parts.matrix(over, "i[2]", stood if then is None else then)
            scene.wire(over, "o", skin, "gm")
            put(rig, (4, 1, 3), (40, -20, 10), (2, 1, 2))
        else:
            scene.wire(mesh, "wm", skin, "gm")
        put(root, (0, 1, 0), (0, 25, 0))
        put(joints[1], (3, 0, 0.5), (0, 0, 60))
        put(mesh, (2, 0, 1), (0, 30, 45), (1, 1.5, 1))
        return scene, mesh, skin

    def test_each_point_is_where_maya_draws_it(self):
        for under, want in self.MAYA.items():
            with self.subTest(under=under):
                scene, mesh, skin = self.standing(under)
                values = ptk.MaEval(scene)
                world = values.world(mesh)
                self.assertLess(far([ptk.MaMatrix.point(point, world) for point in MaSkin(values, skin).moved(self.POINTS)], want), 2e-4)

    def test_such_a_mesh_stands_as_any_node_does(self):
        """Its joints do not carry it, nor is it moved twice; one that counts from where the
        node did not stand as bound is no such mesh."""
        for under, then, over in ((True, None, {"m": "rig"}), (False, None, {"m": None}), (True, np.eye(4), {})):
            with self.subTest(under=under, then=then):
                scene, _mesh, _skin = self.standing(under, then)
                roots = [node for node in scene.nodes.values() if scene.is_a(node, "transform") and not node.parents]
                nodes = ptk.MaNodes(ptk.MaEval(scene), roots, (1, 2))
                named = {uid: node.name for uid, node in nodes.nodes.items()}
                self.assertEqual({named[uid]: named.get(at) for uid, at in nodes.over.items()}, over)
                self.assertEqual([named[uid] for uid in nodes.skins if nodes.posed(uid)], [] if over else ["m"])
                self.assertEqual(nodes.twice, {})


class TestStoredMatrix(unittest.TestCase):
    """A matrix a file states by its parts (``-type "matrix" "xform"``), as a bind pose holds
    each joint's: what Maya reads of each."""

    STATED = {
        "2 3 4 0 0 0 0 1 2 3 0.1 0.2 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1 1 1 1 yes": (
            [2, 0, 0, 0, 0.3, 3, 0, 0, 0.8, 1.2, 4, 0, 1, 2, 3, 1]
        ),
        "2 3 4 0.17453292519943295 0.3490658503988659 0.52359877559829882 2 1 2 3 0.1 0.2 0.3 0.1 0.2 0.4 0.01 0.02 0.03 0.5 0.6 0.7 "
        "0.05 0.06 0.07 {full} 0 0 0 1 1 1 1 yes": (
            [1.493399, 1.215153, -0.541443, 0, -1.215269, 2.503845, 1.159258, 0, 1.864559, 0.6992, 3.756932, 0, 0.66459, 1.275311, 1.803255, 1]
        ),
        "2 3 4 0.17453292519943295 0.3490658503988659 0.52359877559829882 4 1 2 3 0.1 0.2 0.3 0 0 0 0 0 0 0 0 0 0 0 0 {full} "
        "0.036267169010051822 0.20883068405702343 0.25997853843461416 0.94206453993432637 1 1 1 yes": (
            [0.129199, 1.708884, -1.031031, 0, -2.010655, 1.507904, 1.66538, 0, 2.173423, 2.42277, 2.736132, 0, 1, 2, 3, 1]
        ),
    }
    #: A joint 3 along one of size 2, whose size it sets aside: the last three numbers are one over that size.
    ASIDE = (
        "1 1 1 0 0 0 5 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 -0.01513443590133862 0.17298739392508944 0.085831651177431287 0.98106026219040687 0.5 1 1 yes",
        [0.462708, 0.163176, -0.34202, 0, -0.086824, 0.984808, 0, 0, 0.168412, 0.059391, 0.939693, 0, 3, 0, 0, 1],
    )
    AXIS = "0.040286368330710684 0.054847870293280421 0.058628245231158588 0.99595755356949267"

    def test_each_part_is_where_maya_puts_it(self):
        for words, matrix in self.STATED.items():
            with self.subTest(words=words):
                self.assertLess(far([ptk.MaEval._xform(words.format(full=self.AXIS).split())], [matrix]), 1e-5)

    def test_the_size_a_joint_sets_aside_is_stated_as_one_over_it(self):
        """Bug, fixed 2026-12-30: that size was divided by again, so such a joint was read at twice its place."""
        words, matrix = self.ASIDE
        self.assertLess(far([ptk.MaEval._xform(words.split())], [matrix]), 1e-5)


if __name__ == "__main__":
    unittest.main()

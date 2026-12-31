# !/usr/bin/python
# coding=utf-8
"""A node laid on a mesh or a curve (Maya's ``geometryConstraint``): it stands where Maya stands it,
over its own keys, and crosses as one ``surface`` record that is built back as it was. The places
are Maya 2025's own, which played :data:`SCENE` as it is written here."""

import gzip
import json
import math
import os
import tempfile
import unittest

import numpy as np

import pythontk as ptk
from pythontk import CurveKey, KeyCurve, MaEval, MaMatrix, MaNodes, MaRigBuilder, MaSurface, MaText, RigGraph
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rivets import MaRivet
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
#: The heights of the ground's nine points, a row from the front to the back: no face is flat.
GROUND = ((0, 2, 1), (3, 0, 2), (1, 4, 0))


def sheet(name, heights, size=10.0):
    """The text of the mesh *name*: a face of four corners between each four of its points."""
    count = len(heights)
    points = [((at - (count - 1) / 2) * size, height, ((count - 1) / 2 - row) * size) for row, line in enumerate(heights) for at, height in enumerate(line)]
    along = [(row * count + at, row * count + at + 1) for row in range(count) for at in range(count - 1)]
    back = [(row * count + at, (row + 1) * count + at) for row in range(count - 1) for at in range(count)]
    edges = {ends: i for i, ends in enumerate(along + back)}
    faces = []
    for row in range(count - 1):
        for at in range(count - 1):
            a, b, d, c = (row * count + at, row * count + at + 1, (row + 1) * count + at, (row + 1) * count + at + 1)
            faces.append(f"f 4 {edges[a, b]} {edges[b, c]} {-edges[d, c] - 1} {-edges[a, d] - 1}")
    said = lambda rows: " ".join(repr(v) for held in rows for v in held)  # noqa: E731
    return f'''createNode transform -n "{name}";
createNode mesh -n "{name}Shape" -p "{name}";
    setAttr ".vir" yes;
    setAttr ".vif" yes;
    setAttr -s {len(points)} ".vt[0:{len(points) - 1}]"  {said(points)};
    setAttr -s {len(edges)} ".ed[0:{len(edges) - 1}]"  {said((*ends, 1) for ends in edges)};
    setAttr -s {len(faces)} -ch {4 * len(faces)} ".fc[0{f":{len(faces) - 1}" if len(faces) > 1 else ""}]" -type "polyFaces" {" ".join(faces)};
'''


def keyed(plug, *pairs, kind="TL", steps=False):
    """Keys of *plug* (``"ball.tx"``), each ``(frame, value)``, that run straight or step."""
    name = plug.replace(".", "_")
    row, last = " ".join(f"{frame} {value}" for frame, value in pairs), len(pairs) - 1
    way = f'    setAttr -s {len(pairs)} ".kot[0:{last}]"  {" ".join(["5"] * len(pairs))};\n' if steps else ""
    return f'createNode animCurve{kind} -n "{name}";\n    setAttr ".tan" 2;\n    setAttr -s {len(pairs)} ".ktv[0:{last}]"  {row};\n{way}connectAttr "{name}.o" "{plug}";\n'


def moving(node):
    """The keys each laid node has of its own."""
    return keyed(f"{node}.tx", (1, -7), (12, 3), (24, 8)) + keyed(f"{node}.ty", (1, 6), (12, 2), (24, -4)) + keyed(f"{node}.tz", (1, 5), (12, -2), (24, 1))


def steps(*values, way="step"):
    """A weight keyed at frames 1, 9, 17 and on, as a graph says it."""
    return {"keys": KeyCurve([CurveKey(1.0 + 8.0 * i, float(value), interpolation=way) for i, value in enumerate(values)]).to_dict()}


def laid(node, *targets):
    """The text of *node*'s geometry constraint on *targets*, meshes."""
    held = f"{node}_geometryConstraint1"
    out = f'createNode geometryConstraint -n "{held}" -p "{node}";\n'
    for i, target in enumerate(targets):
        out += f'    addAttr -ci true -k true -sn "w{i}" -ln "{target}W{i}" -dv 1 -min 0 -at "double";\n'
    out += f'connectAttr "{held}.cgm" "{node}.g";\nconnectAttr "{node}.pim" "{held}.cpim";\n'
    for i, target in enumerate(targets):
        out += f'connectAttr "{target}Shape.w" "{held}.tg[{i}].tgm";\nconnectAttr "{held}.w{i}" "{held}.tg[{i}].tw";\n'
    return out


SCENE = (
    HEAD
    + sheet("ground", GROUND)
    + sheet("raft", ((0, 1), (2, 0)))
    + 'setAttr "raft.s" -type "double3" 2 1 1;\n'
    + keyed("raft.ty", (1, 0), (24, 6))
    + keyed("raft.ry", (1, 0), (24, 70), kind="TA")
    + 'createNode transform -n "above";\n    setAttr ".t" -type "double3" 1 2 0;\n    setAttr ".r" -type "double3" 20 30 0;\n    setAttr ".s" -type "double3" 1.5 1 0.5;\n'
    + "".join(f'createNode transform -n "{name}";\n' for name in ("ball", "switched", "weighed", "both", "let", "bound", "rider"))
    + 'createNode transform -n "hung" -p "above";\n    setAttr ".rp" -type "double3" 0 1 2;\n'
    + 'createNode joint -n "bone";\n'
    + 'setAttr "bound.mxtl" -type "double3" 2 0 0;\nsetAttr "bound.xtxe" yes;\n'
    + "".join(moving(name) for name in ("ball", "switched", "weighed", "both", "let", "bound", "hung", "bone"))
    + laid("ball", "ground")
    + laid("switched", "raft")
    + laid("weighed", "ground")
    + laid("both", "ground", "raft")
    + laid("let", "raft")
    + laid("bound", "raft")
    + laid("hung", "raft")
    + laid("bone", "raft")
    + keyed("switched_geometryConstraint1.nds", (1, 0), (8, 1), (16, 0), kind="TU", steps=True)
    + keyed("weighed_geometryConstraint1.w0", (1, 1), (8, 0), kind="TU", steps=True)
    + 'setAttr "both_geometryConstraint1.w1" 2;\nsetAttr "let_geometryConstraint1.w0" 0;\n'
    + '''createNode pointConstraint -n "rider_pointConstraint1" -p "rider";
    addAttr -ci true -k true -sn "w0" -ln "ballW0" -dv 1 -min 0 -at "double";
connectAttr "ball.t" "rider_pointConstraint1.tg[0].tt";
connectAttr "ball.rp" "rider_pointConstraint1.tg[0].trp";
connectAttr "ball.rpt" "rider_pointConstraint1.tg[0].trt";
connectAttr "ball.pm" "rider_pointConstraint1.tg[0].tpm";
connectAttr "rider_pointConstraint1.w0" "rider_pointConstraint1.tg[0].tw";
connectAttr "rider.pim" "rider_pointConstraint1.cpim";
connectAttr "rider_pointConstraint1.ctx" "rider.tx";
connectAttr "rider_pointConstraint1.cty" "rider.ty";
connectAttr "rider_pointConstraint1.ctz" "rider.tz";
'''
)
#: ``{a node: where Maya stands its origin at frames 1, 6, 12 and 24}``.
STANDS = {
    "ball": ((-8.3729, 1.4237, 3.6271), (-3.4692, 0.7997, 0.8035), (3.3333, 0.3333, -1.6667), (6.9259, 1.3704, -0.0741)),
    "switched": ((-5.8416, 0.2079, 5.0), (-3.5974, 1.5754, 1.5888), (3.0, 2.0, -2.0), (4.5957, 6.485, 1.9925)),
    "weighed": ((-8.3729, 1.4237, 3.6271), (-3.4692, 0.7997, 0.8035), (3.3333, 0.3333, -1.6667), (6.9259, 1.3704, -0.0741)),
    "both": ((-5.8416, 0.2079, 5.0), (-3.5974, 1.5754, 1.5888), (2.7718, 3.0279, -1.9723), (4.5957, 6.485, 1.9925)),
    "let": ((-7.0, 6.0, 5.0), (-2.4545, 4.1818, 1.8182), (3.0, 2.0, -2.0), (8.0, -4.0, 1.0)),
    "bound": ((-5.8416, 0.2079, 5.0), (-3.5974, 1.5754, 1.5888), (1.7929, 2.933, -1.9749), (0.3748, 6.0092, 2.5388)),
    "hung": ((-4.4781, -0.2895, 3.89), (-0.0953, 1.1669, 3.9233), (5.096, 2.7494, -2.511), (6.6724, 6.2846, -6.584)),
    "bone": ((-5.8416, 0.2079, 5.0), (-3.5974, 1.5754, 1.5888), (2.7718, 3.0279, -1.9723), (4.5957, 6.485, 1.9925)),
    "rider": ((-8.3729, 1.4237, 3.6271), (-3.4692, 0.7997, 0.8035), (3.3333, 0.3333, -1.6667), (6.9259, 1.3704, -0.0741)),
}


def pointed(node, target, axes="xyz", whole=False):
    """The text of *node*'s point constraint to *target*: it gives the channels *axes*, wired in
    that order, or all three by one wire (*whole*)."""
    held = f"{node}_pointConstraint1"
    out = f'''createNode pointConstraint -n "{held}" -p "{node}";
    addAttr -ci true -k true -sn "w0" -ln "{target}W0" -dv 1 -min 0 -at "double";
connectAttr "{target}.t" "{held}.tg[0].tt";
connectAttr "{target}.rp" "{held}.tg[0].trp";
connectAttr "{target}.rpt" "{held}.tg[0].trt";
connectAttr "{target}.pm" "{held}.tg[0].tpm";
connectAttr "{held}.w0" "{held}.tg[0].tw";
connectAttr "{node}.pim" "{held}.cpim";
connectAttr "{node}.rp" "{held}.crp";
connectAttr "{node}.rpt" "{held}.crt";
'''
    return out + "".join(f'connectAttr "{held}.ct{axis}" "{node}.t{axis}";\n' for axis in ([""] if whole else axes))


#: The nodes a point constraint takes along with the car and that lie on the ground, which stands
#: still, but for *carried*, on the raft: each of them with more, or wired another way.
CARRIED = ("plain", "turned", "ahead", "after", "whole", "keyed", "aimed", "hung", "carried")
LOOSE = (
    HEAD
    + sheet("ground", GROUND)
    + sheet("raft", ((0, 1), (2, 0)))
    + 'setAttr "raft.s" -type "double3" 2 1 1;\n'
    + 'createNode transform -n "above";\n    setAttr ".t" -type "double3" 1 0 0;\n    setAttr ".r" -type "double3" 20 30 0;\n'
    + 'createNode transform -n "car";\n'
    + "".join(f'createNode transform -n "{name}"{" -p above" if name == "hung" else ""};\n' for name in CARRIED)
    + keyed("ahead.rx", (1, 0), (24, 90), kind="TA")
    + moving("car")
    + keyed("after.rx", (1, 0), (24, 90), kind="TA")
    + keyed("keyed.ty", (1, 1), (12, 5), (24, 2))
    + keyed("above.ty", (1, 0), (24, 2))
    + keyed("raft.ty", (1, 0), (24, 6))
)
FOLLOWS = (
    LOOSE
    + "".join(pointed(name, "car") for name in ("plain", "ahead", "after", "aimed", "hung", "carried"))
    + pointed("turned", "car", "zyx")
    + pointed("whole", "car", whole=True)
    + pointed("keyed", "car", "xz")
    + "".join(laid(name, "raft" if name == "carried" else "ground") for name in CARRIED)
    + '''createNode aimConstraint -n "aimed_aimConstraint1" -p "aimed";
    addAttr -ci true -k true -sn "w0" -ln "carW0" -dv 1 -min 0 -at "double";
connectAttr "car.t" "aimed_aimConstraint1.tg[0].tt";
connectAttr "car.pm" "aimed_aimConstraint1.tg[0].tpm";
connectAttr "aimed_aimConstraint1.w0" "aimed_aimConstraint1.tg[0].tw";
connectAttr "aimed.t" "aimed_aimConstraint1.ct";
connectAttr "aimed.pim" "aimed_aimConstraint1.cpim";
connectAttr "aimed_aimConstraint1.crx" "aimed.rx";
connectAttr "aimed_aimConstraint1.cry" "aimed.ry";
connectAttr "aimed_aimConstraint1.crz" "aimed.rz";
'''
)
#: As :data:`STANDS`, of :data:`FOLLOWS` as Maya plays it from frame 24 on.
FOLLOWED = {
    "plain": ((-7.1047, 1.7994, 4.7031), (-2.5319, 1.0422, 1.6077), (3.0123, 0.3973, -1.9639), (7.9602, 1.1641, 0.8837)),
    "turned": ((-7.2969, 1.7994, 4.8953), (-2.674, 1.0773, 1.7408), (3.0361, 0.3973, -1.9877), (7.8837, 1.1641, 0.9602)),
    "keyed": ((-7.0209, 0.7127, 4.9729), (-2.5918, 0.9313, 1.6404), (3.0939, 0.8848, -1.8767), (8.0039, 1.8285, 1.0051)),
    "carried": ((-5.8416, 0.2079, 5.0), (-1.9019, 1.4187, 2.0945), (3.3591, 2.8977, -1.8205), (5.9412, 6.2941, -0.0294)),
}
FOLLOWED["after"] = FOLLOWED["plain"]
FOLLOWED.update(dict.fromkeys(("ahead", "whole", "aimed", "hung"), STANDS["ball"]))


def filed(text, folder):
    path = os.path.join(folder, "scene.ma")
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    return path


def loaded(text):
    with tempfile.TemporaryDirectory() as folder:
        return MaText.load(filed(text, folder))


class TestStands(unittest.TestCase):
    """Where the evaluator stands what is laid on a surface."""

    def test_each_stands_where_maya_stands_it(self):
        """The nearest point of the mesh's triangles, looked for in the mesh's own space. Its
        node state switches a constraint off; a weight that was above 0 never lets go, one
        that stays 0 never holds, and of several the heaviest target holds alone."""
        self.assertEqual(self.off(SCENE, STANDS), {})

    def off(self, text, stands):
        """``{(a node, a frame): how far it stands from there}`` of *stands* in *text*."""
        scene, off = loaded(text), {}
        values = MaEval(scene)
        for name, places in stands.items():
            for frame, place in zip((1, 6, 12, 24), places):
                values.go(float(frame))
                far = math.dist(values.world(scene.find(name)[0])[12:15], place)
                if not far <= 1e-3:
                    off[name, frame] = round(far, 4)
        return off

    def test_one_a_constraint_takes_along_is_laid_whole_or_axis_after_axis(self):
        """Bug, fixed 2026-12-23: each was laid axis after axis, those the constraint gives last."""
        self.assertEqual(self.off(FOLLOWS, FOLLOWED), {})
        scene = loaded(FOLLOWS)
        values, turns = MaEval(scene), {"plain": (0, 1, 2), "after": (0, 1, 2), "turned": (2, 1, 0), "keyed": (1, 0, 2)}
        self.assertEqual({name: values.by_axis(scene.find(name)[0]) for name in CARRIED}, {name: turns.get(name, ()) for name in CARRIED})

    def test_a_face_of_four_corners_is_parted_as_maya_parts_it(self):
        """Along its shorter diagonal, from its second corner to its last where the two are
        about as long; by the mesh's ``quadSplit``, always from one of the two."""
        square = [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)]
        rows = lambda points, *split: {frozenset(row) for row in MaSurface.triangles(points, [[0, 1, 2, 3]], *split).tolist()}  # noqa: E731
        first, second = {frozenset((0, 1, 2)), frozenset((0, 2, 3))}, {frozenset((0, 1, 3)), frozenset((1, 2, 3))}
        self.assertEqual(rows(square), second)
        near, short = [(0.0002, 0, 0), *square[1:]], [(0.1, 0, 0), *square[1:]]
        self.assertEqual([rows(near), rows(short)], [second, first])
        self.assertEqual([rows(short, 0), rows(square, 1)], [second, first])

    def test_its_split_counts_where_maya_works_the_mesh_out(self):
        """As Maya 2025 opens a file: where a point of it is moved, or something feeds it;
        one only read is given out parted by its shape, whatever it says."""
        said = '    setAttr ".qsp" 0;\n'
        fed = sheet("source", GROUND) + 'connectAttr "sourceShape.o" "groundShape.i";\n'
        for name, more, split in (
            ("read", said, 2),
            ("moved", said + '    setAttr ".pt[3]" -type "float3" 0.1 0 0;\n', 0),
            ("moved by nothing", said + '    setAttr ".pt[3]" -type "float3" 0 0 0;\n', 2),
            ("fed", said + fed, 0),
            ("unsaid", '    setAttr ".pt[3]" -type "float3" 0.1 0 0;\n', 2),
        ):
            scene = loaded(HEAD + sheet("ground", GROUND) + more)
            with self.subTest(name):
                self.assertEqual(MaSurface.split(MaEval(scene), scene.find("groundShape")[0]), split)

    def test_a_mesh_is_written_so_that_its_split_counts(self):
        """One point of it as moved by hand, stated where Maya takes it: before the faces."""
        for split in (0, 1, 2):
            scene = loaded(HEAD + sheet("ground", GROUND))
            shape = scene.find("groundShape")[0]
            was = MaSurface.of(MaEval(scene), shape)
            ptk.MaParts(scene).part(shape, split)
            with tempfile.TemporaryDirectory() as folder:
                again = MaText.load(scene.write(os.path.join(folder, "parted.ma")))
            for held in (scene, again):
                shape = held.find("groundShape")[0]
                values = MaEval(held)
                with self.subTest(split=split, read=held is not scene):
                    self.assertEqual(MaSurface.split(values, shape), split)
                    np.testing.assert_array_equal(MaSurface.of(values, shape).points, was.points)
                    said = "".join(shape.text)
                    self.assertEqual(said.count(".vt["), 1)
                    self.assertLess(said.index(".vt["), said.index(".fc["))

    def test_a_face_of_many_corners_is_cut_as_maya_cuts_it(self):
        """The triangles Maya 2025 had bent faces of five to sixteen corners in: drawn in, with
        corners in a row, regular ones, folded over, round a hole; and an L, a square with two notches and
        others with corners in line, flat and with one lifted; and ones where only blunt corners are left early, or
        two are all but as sharp. (Bugs, fixed 2026-12-29: each was cut by a rule of our own; a corner on the side of
        an ear was none it holds; and past the first blunt one, one beside it was taken before its turn.)"""
        cuts = self.held("ma_cuts.json.gz")
        rows = [*cuts["faces"], *cuts["sides"], *cuts["blunt"]]
        of = lambda cut: cut and sorted(tuple(sorted(row)) for row in cut)  # noqa: E731
        self.assertEqual([at for at, row in enumerate(rows) if of(MaSurface.cut(row["points"])) != of(row["triangles"])], [])

    def test_one_that_crosses_itself_only_maya_cuts(self):
        self.assertIsNone(MaSurface.cut([(0, 0, 0), (4, 0, 4), (4, 0, 0), (0, 0, 4), (2, 1, -3)]))
        self.assertIsNone(MaSurface.cut([(0, 0, 0)] * 5))

    def test_what_is_laid_on_one_and_faces_it_goes_by_that_cut(self):
        """Where Maya 2025 laid a node on such a mesh and turned another to face it there, sixty
        places of each. Bug, fixed 2026-12-29: laid up to 0.94 cm off, and which way it faces was not known."""
        scene = MaText.parse(self.held("ma_rivets_faces.ma.gz", False))
        values, shape = MaEval(scene), scene.find("sheetShape")[0]
        values.go(1.0)
        world, laid, rivet = values.world(scene.find("sheet")[0]), MaSurface.of(values, shape), MaRivet.of(values, shape)
        for spot, place, way in self.held("ma_cuts.json.gz")["laid"]:
            with self.subTest(spot):
                self.assertLess(np.abs(np.subtract(laid.beside(spot, world), place)).max(), 1e-4)
                faces = np.matmul(rivet.faces(MaMatrix.point(spot, MaMatrix.inverse(world))), np.reshape(world, (4, 4))[:3, :3])
                self.assertLess(np.abs(faces / np.linalg.norm(faces) - way).max(), 1e-4)

    @staticmethod
    def held(name, told=True):
        with gzip.open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", name), "rb") as fh:
            return json.loads(fh.read()) if told else fh.read()

    def test_a_surface_only_maya_works_out_is_none(self):
        """A mesh behind a modeling step, and one a deformer moves that is not its skin."""
        for node, plug in (("polySmoothFace", "out"), ("lattice", "og[0]")):
            text = HEAD + sheet("ground", GROUND) + f'createNode {"ffd" if node == "lattice" else node} -n "step";\nconnectAttr "step.{plug}" "groundShape.i";\n'
            scene = loaded(text)
            with self.subTest(node):
                self.assertIsNone(MaSurface.of(MaEval(scene), scene.find("groundShape")[0]))


    def test_one_laid_on_what_only_maya_works_out_is_told_of(self):
        text = HEAD + sheet("ground", GROUND) + 'createNode transform -n "hill";\ncreateNode nurbsSurface -n "hillShape" -p "hill";\ncreateNode transform -n "ball";\ncreateNode transform -n "rock";\n'
        scene = loaded(text + laid("ball", "hill").replace("hillShape.w", "hillShape.ws") + laid("rock", "ground"))
        self.assertEqual(ptk.MaUnread(scene, MaEval(scene)).motion(), {scene.find("ball")[0].id: ("geometryConstraint", ["translate"])})

    def test_one_a_weight_keyed_to_nothing_lets_go_of_is_told_of(self):
        """Added: 2026-12-24. Maya leaves it on the surface as that stood, away from where
        the surface goes on taking it here; on one that stands still the two are one."""
        text = HEAD + sheet("ground", GROUND) + sheet("raft", ((0, 1), (2, 0))) + keyed("raft.ty", (1, 0), (24, 6))
        for surface, last, told in (("raft", 0, True), ("raft", 0.5, False), ("ground", 0, False)):
            weight = keyed("ball_geometryConstraint1.w0", (1, 1), (12, last), kind="TU")
            scene = loaded(text + 'createNode transform -n "ball";\n' + moving("ball") + laid("ball", surface) + weight)
            with self.subTest(surface, last=last):
                said = [line for line in ptk.MaUnread(scene, MaEval(scene)).sentences() if "weight keyed to 0" in line]
                self.assertEqual([line.startswith("1 node (ball) lies on a surface that moves") for line in said], [True] * told)


class TestTurned(unittest.TestCase):
    """The faces of a surface start where an application that parts each from its first
    corner has the surface Maya has."""

    def meshes(self, text):
        scene = loaded(text)
        values = MaEval(scene)
        nodes = MaNodes(values, [node for node in scene.nodes.values() if not node.parents and scene.is_a(node, "transform")])
        (uid,) = [uid for uid, node in nodes.nodes.items() if node.name == "ground"]
        shape = scene.find("groundShape")[0]
        return ptk.MaMesh.of(values, shape), nodes.mesh(uid), values, shape

    def test_the_faces_maya_parts_the_other_way_start_a_corner_on(self):
        said, held, values, shape = self.meshes(SCENE)
        self.assertTrue(held.turned)
        apart = MaSurface.triangles(held.points, held.faces, 1)  # each from its first corner
        rows = lambda held: {frozenset(row) for row in np.asarray(held).tolist()}  # noqa: E731
        self.assertEqual(rows(apart), rows(MaSurface.of(values, shape).rows))
        for face, (was, now) in enumerate(zip(said.faces, held.faces)):
            self.assertEqual(now, [*was[1:], was[0]] if face in held.turned else was)
        self.assertEqual([sorted(edges) for edges in held.face_edges], [sorted(edges) for edges in said.face_edges])

    def test_a_flat_one_and_one_nothing_is_laid_on_stay(self):
        flat = HEAD + sheet("ground", ((0, 0), (0, 0))) + 'createNode transform -n "ball";\n' + laid("ball", "ground")
        for text in (flat, HEAD + sheet("ground", GROUND)):
            self.assertIsNone(self.meshes(text)[1].turned)

    def test_one_maya_parts_so_already_stays(self):
        self.assertIsNone(self.meshes(SCENE.replace(sheet("ground", GROUND), sheet("ground", GROUND) + '    setAttr ".qsp" 1;\n    setAttr ".pt[0]" -type "float3" 0.001 0 0;\n'))[1].turned)


class TestRead(unittest.TestCase):
    """What a graph says of a geometry constraint."""

    @classmethod
    def setUpClass(cls):
        graph = MaRigReading(MaTextScene(loaded(SCENE))).graph()
        cls.records = {(record["target"].get("id") or record["target"]["ids"][0]).split("/")[-1]: record for record in graph["records"]}

    def test_it_is_one_surface_beneath_which_its_own_channels_stay(self):
        record = self.records["ball"]
        self.assertEqual((record["shape"], record["op"], record["target"]["channels"], record["params"]), ("transform", "surface", ["translate"], {}))
        self.assertEqual([(source["role"], source["id"], source["weight"]) for source in record["sources"]], [("surface", "/ground", 1.0)])

    def test_its_weight_is_whether_it_works(self):
        self.assertEqual([self.records[name]["sources"][0]["weight"] for name in ("weighed", "let")], [1.0, 0.0])
        weight = self.records["switched"]["sources"][0]["weight"]
        self.assertEqual((weight["keys"]["times"], weight["keys"]["values"]), ([1.0, 8.0, 16.0], [1.0, 0.0, 1.0]))
        self.assertTrue(RigGraph.switches(weight))

    def test_one_of_several_surfaces_is_left_to_the_bake(self):
        self.assertEqual(self.records["both"]["shape"], "opaque")

    def test_one_with_a_channel_nothing_sets_over_what_plays_walks(self):
        """Maya counts such a channel from where the node last stood."""
        text = HEAD + sheet("raft", ((0, 1), (2, 0))) + keyed("raft.ty", (1, 0), (24, 6)) + 'createNode transform -n "ball";\n' + laid("ball", "raft")
        (record,) = MaRigReading(MaTextScene(loaded(text))).graph()["records"]
        self.assertEqual(record["params"], {"walks": True})

    def test_one_on_a_face_only_maya_knows_how_to_fill_is_told_of(self):
        """Added: 2026-12-28. A face of five corners, flat or not; what lies on a flat one lies there however it is cut."""
        for lifted, told in ((0.0, False), (1.0, True)):
            points = f"0 0 0 4 0 0 5 {lifted} -3 2 0 -5 -1 0 -3"
            text = HEAD + f"""createNode transform -n "lid";
createNode mesh -n "lidShape" -p "lid";
    setAttr -s 5 ".vt[0:4]"  {points};
    setAttr -s 5 ".ed[0:4]"  0 1 1 1 2 1 2 3 1 3 4 1 4 0 1;
    setAttr -ch 5 ".fc[0]" -type "polyFaces" f 5 0 1 2 3 4;
createNode transform -n "ball";
""" + moving("ball") + laid("ball", "lid")
            with self.subTest(lifted):
                reading = MaRigReading(MaTextScene(loaded(text)))
                self.assertEqual([record["op"] for record in reading.graph()["records"]], ["surface"])
                self.assertEqual([line.startswith("ball is laid on lid") for line in reading.notices], [True] * told)

    def test_a_channel_nothing_sets_rests_at_its_own(self):
        """Bug, fixed 2026-12-24: of its own it held where the surface laid it, so a car's
        wheels came home from other places each time and wandered from there."""
        text = LOOSE.replace('"plain";\n', '"plain";\n    setAttr ".ty" 9;\n', 1) + pointed("plain", "car", "xz") + 'setAttr "plain_pointConstraint1.erp" yes;\n' + laid("plain", "ground")
        scene = loaded(text)
        nodes = MaNodes(MaEval(scene), [scene.find("plain")[0]])
        ((uid, _held),) = nodes.nodes.items()
        self.assertEqual(float(nodes.rest(uid)["translate"][1]), 9.0)

    def test_with_no_rig_its_limits_do_not_hold_where_it_is_laid(self):
        """Bug, fixed 2026-12-24: read with its rig baked, a node with limits, on a surface that
        leaves it past them, was held to them again (0.37 cm off in Blender)."""
        text = LOOSE.replace('"plain";\n', '"plain";\n    setAttr ".mntl" -type "double3" -1 -1 -1;\n    setAttr ".mxtl" -type "double3" 1 1 1;\n    setAttr ".mtxe" yes;\n    setAttr ".xtxe" yes;\n', 1)
        scene = loaded(text + pointed("plain", "car") + laid("plain", "ground"))
        nodes = MaNodes(MaEval(scene), [scene.find("plain")[0]])
        ((uid, _held),) = nodes.nodes.items()
        self.assertEqual(nodes.limits(uid), {"translate": {0: (-1.0, 1.0)}})  # its constraints are built over them
        nodes.alone = True
        self.assertEqual(nodes.limits(uid), {})

    def test_one_wire_and_three_land_their_node_alike(self):
        """Bug, fixed 2026-12-24: a node whose place one wire gives was told to land where that
        has it, off the surface it lies on, so its rig was taken back for a bake."""
        scene = MaTextScene(loaded(FOLLOWS))
        for frame in (1, 24):
            scene.go(frame)
            for name in ("plain", "whole"):
                (node,) = scene.scene.find(name)
                with self.subTest(name, frame=frame):
                    np.testing.assert_allclose(scene.landed([node])[0][12:15], scene.world(node)[12:15], atol=1e-6)

    def test_all_or_nothing(self):
        for value, said in ((1, True), (0.0, True), (0.5, False), (steps(1.0, 0.0), True), (steps(1.0, 0.5), False), (steps(1.0, 0.0, way="linear"), False), ({"plug": "a.b"}, False)):
            with self.subTest(value):
                self.assertEqual(RigGraph.switches(value), said)


class TestBuilt(unittest.TestCase):
    """A ``surface`` record in the text of a file."""

    #: What the graphs here were read in.
    SOURCE = {"host": "maya", "up_axis": "y", "angular_unit": "rad", "linear_unit": "m", "fps": 24}

    def made(self, text, weight=1.0, on=None, **params):
        self.scene = loaded(HEAD + sheet("raft", ((0, 1), (2, 0))) + 'createNode transform -n "ball";\n    setAttr ".t" -type "double3" 1 5 2;\n' + text)
        record = {"id": "r", "shape": "transform", "op": "surface", "target": {"id": "/ball", "channels": ["translate"]}, "sources": [{**(on or {"id": "/raft", "role": "surface"}), "weight": weight}], "params": params, "name": "Stick"}
        graph = {"version": 1, "source": self.SOURCE, "nodes": [{"id": "/raft"}, {"id": "/ball"}, *([on] if on else [])], "records": [record]}
        said = MaRigBuilder(self.scene).build(graph, [node for node in self.scene.nodes.values() if self.scene.is_a(node, "transform")])
        with tempfile.TemporaryDirectory() as folder:
            self.scene = MaText.load(self.scene.write(os.path.join(folder, "again.ma")))
        return said

    def held(self):
        """``{channel: whether its one key holds it}`` of the laid node's keyed ones."""
        values, ball = MaEval(self.scene), self.scene.find("ball")[0]
        curves = {axis: values.source(ball, f"translate{axis}") for axis in "XYZ"}
        return {axis: bool(values.stored(found[0], MaEval.HOLDS)) for axis, found in curves.items() if found}

    def state(self, frame):
        """The node state of the constraint made, at *frame*."""
        values = MaEval(self.scene)
        values.go(frame)
        return values.number(self.scene.find("Stick")[0], "nodeState")

    def record(self):
        (record,) = MaRigReading(MaTextScene(self.scene)).graph()["records"]
        return record

    def test_it_is_a_geometry_constraint_and_is_read_as_it_was(self):
        self.assertEqual(self.made(moving("ball"))["built"], ["r"])
        self.assertEqual([node.name for node in self.scene.nodes.values() if node.type == "geometryConstraint"], ["Stick"])
        record = self.record()
        self.assertEqual((record["op"], record["sources"][0]["id"], record["sources"][0]["weight"], self.held()), ("surface", "/raft", 1.0, {"X": False, "Y": False, "Z": False}))

    def test_it_is_switched_by_its_node_state(self):
        self.assertEqual(self.made(moving("ball"), 0.0)["built"], ["r"])
        self.assertEqual((self.record()["sources"][0]["weight"], self.state(1.0)), (0.0, 1))
        self.assertEqual(self.made(moving("ball"), steps(1, 0, 1))["built"], ["r"])
        self.assertEqual(self.record()["sources"][0]["weight"]["keys"]["values"], [1.0, 0.0, 1.0])
        self.assertEqual([self.state(frame) for frame in (1.0, 9.0, 20.0)], [0, 1, 0])

    def test_on_a_curve_it_comes_back_on_the_curve(self):
        """Added: 2026-12-27. By the role of its source, and its plug that tells a curve."""
        wire = 'createNode transform -n "wire";\ncreateNode nurbsCurve -n "wireShape" -p "wire";\n    setAttr -k off ".v";\n    setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3\n        2 0 1\n        2\n        0 0 0\n        9 0 0\n        ;\n'
        self.assertEqual(self.made(moving("ball") + wire, on={"id": "/wire", "role": "curve"})["built"], ["r"])
        self.assertEqual([(source["id"], source["role"]) for source in self.record()["sources"]], [("/wire", "curve")])
        ((shape, plug),) = [fed for node in self.scene.nodes.values() if node.type == "geometryConstraint" for into, fed in node.sources.items() if into.endswith("targetGeometry")]
        self.assertEqual((self.scene.nodes[shape].name, plug.partition("[")[0]), ("wireShape", "worldSpace"))
        self.assertEqual(self.made(moving("ball"), on={"id": "/raft", "role": "curve"})["built"], [])

    def test_one_in_part_is_refused(self):
        self.assertEqual(self.made(moving("ball"), 0.5)["built"], [])

    def test_a_channel_nothing_sets_is_held_where_something_plays(self):
        """Maya counts one from where the node last stood, so it would wander: one key holds
        it, and says so of itself. One its source had wander does."""
        plays, wide = keyed("raft.ty", (1, 0), (24, 6)), keyed("ball.tx", (1, 0), (24, 3))
        for text, params, held in (("", {}, {}), (plays, {}, {"X": True, "Y": True, "Z": True}), (wide, {}, {"X": False, "Y": True, "Z": True}), (plays, {"walks": True}, {})):
            with self.subTest(text=text[:40], **params):
                self.assertEqual((self.made(text, **params)["built"], self.held()), (["r"], held))


class TestTakenAlong(unittest.TestCase):
    """What a constraint takes along and a surface lays, there and back."""

    def graph(self, scene):
        return MaRigReading(MaTextScene(scene)).graph()

    def built(self, graph):
        """:data:`FOLLOWS` with what holds its nodes made anew of *graph*, as its file says it."""
        scene = loaded(LOOSE)
        said = MaRigBuilder(scene).build(graph, [node for node in scene.nodes.values() if scene.is_a(node, "transform")])
        self.assertEqual((said["baked"], [entry for entry in said["report"] if entry["severity"] == "error"]), ([], []))
        with tempfile.TemporaryDirectory() as folder:
            return MaText.load(scene.write(os.path.join(folder, "again.ma")))

    def laid(self, scene):
        """``{node: (the axes it is laid along in turn, where it stands at each frame)}``."""
        values, out = MaEval(scene), {}
        for frame in (1, 6, 12, 24):
            values.go(float(frame))
            for name in CARRIED:
                node = scene.find(name)[0]
                out.setdefault(name, (values.by_axis(node), []))[1].append(tuple(round(v, 4) for v in values.world(node)[12:15]))
        return out

    def test_each_comes_back_laid_as_it_was(self):
        source = loaded(FOLLOWS)
        graph = self.graph(source)
        turns = {record["target"]["id"].split("/")[-1]: record["params"] for record in graph["records"] if record["op"] == "surface"}
        self.assertEqual(turns, {name: {"by_axis": list(way)} if (way := {"plain": "xyz", "after": "xyz", "turned": "zyx", "keyed": "yxz"}.get(name)) else {} for name in CARRIED})
        again = self.built(graph)
        self.assertEqual(self.laid(again), self.laid(source))
        self.assertEqual(self.laid(self.built(self.graph(again))), self.laid(source))

    def test_what_another_app_lays_whole_maya_lays_whole(self):
        """By one wire into the three channels: of the constraint, or of a ``pairBlend`` where
        the node holds one of them itself."""
        graph = self.graph(loaded(FOLLOWS))
        for record in graph["records"]:
            record["params"].pop("by_axis", None)
        scene = self.built(graph)
        values = MaEval(scene)
        self.assertEqual({values.by_axis(scene.find(name)[0]) for name in CARRIED}, {()})
        self.assertEqual([node.name for node in scene.nodes.values() if node.type == "pairBlend"], ["pairBlend1"])
        self.assertEqual({name: tuple(places) for name, (_way, places) in self.laid(scene).items() if name in ("plain", "turned", "ahead", "after", "whole")}, dict.fromkeys(("plain", "turned", "ahead", "after", "whole"), STANDS["ball"]))
        again = self.graph(scene)
        self.assertEqual([record["params"] for record in again["records"]], [record["params"] for record in graph["records"]])


if __name__ == "__main__":
    unittest.main()

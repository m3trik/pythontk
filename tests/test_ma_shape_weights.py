# !/usr/bin/python
# coding=utf-8
"""A driven blend shape in the text of a ``.ma``: what a target's in-betweens are as shapes that
add (``MaShapeWeights``), the record of what sets a weight, a number of the node that draws the
mesh, and each kind of record built onto one. That Maya and Blender move the same file the same
way is held by that host's own scene trip, ``ma_driven_shapes``."""

import os
import random
import tempfile
import unittest

import numpy as np

from pythontk import MaBlendShape, MaShapeWeights, MaEval, MaReading, MaRigBuilder, MaText, RigExpr
from pythontk.file_utils.ma_file.ma_deforms import MaDeforms
from pythontk.file_utils.ma_file.ma_rigging import PureMaChannels
from pythontk.file_utils.ma_file.ma_shapes import MaMesh

HEAD = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
"""
CONTROL = """createNode transform -n "ctl";
    addAttr -ci true -k true -sn "smile" -ln "smile" -at "double";
    addAttr -ci true -k true -sn "all" -ln "all" -at "double";
    setAttr -k on ".smile" 0.4;
    setAttr -k on ".all" 0.5;
"""
SQUARE = """createNode transform -n "{name}";
createNode mesh -n "{name}Shape" -p "{name}";
createNode mesh -n "{name}ShapeOrig" -p "{name}";
    setAttr ".io" yes;
    setAttr -s 4 ".vt[0:3]"  0 0 0 1 0 0 1 0 1 0 0 1;
    setAttr -s 4 ".ed[0:3]"  0 1 0 1 2 0 2 3 0 3 0 0;
    setAttr -s 1 -ch 4 ".fc[0]" -type "polyFaces" f 4 0 1 2 3;
"""


def face(name, targets=("smile", "frown"), steps=()):
    """A square and its blend shape ``<name>_bs``, each of *targets* lifting a point of its own
    by 1; the first whole at each of *steps* too, where it lifts the point beside it."""
    said = [SQUARE.format(name=name), f'createNode blendShape -n "{name}_bs";', '    addAttr -ci true -h true -sn "aal" -ln "attributeAliasList" -dt "attributeAlias";']
    for at, _word in enumerate(targets):
        for item, point in [(5000 + round(1000 * step), 3) for step in steps if at == 0] + [(6000, at)]:
            stem = f".it[0].itg[{at}].iti[{item}]"
            said += [f'    setAttr "{stem}.ipt" -type "pointArray" 1 0 1 0 1 ;', f'    setAttr "{stem}.ict" -type "componentList" 1 "vtx[{point}]";']
    aliases = " ".join(f'"{word}" "weight[{at}]"' for at, word in enumerate(targets))
    said.append(f'    setAttr ".aal" -type "attributeAlias" {2 * len(targets)} {aliases} ;')
    said += [f'connectAttr "{a}" "{b}";' for a, b in ((f"{name}ShapeOrig.w", f"{name}_bs.ip[0].ig"), (f"{name}ShapeOrig.o", f"{name}_bs.orggeom[0]"), (f"{name}_bs.og[0]", f"{name}Shape.i"))]
    return "\n".join(said) + "\n"


def wire(*pairs):
    return "".join(f'connectAttr "{a}" "{b}";\n' for a, b in pairs)


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "scene.ma")

    def text(self, body):
        with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + body)
        return MaText.load(self.path)

    def read(self, body):
        self.text(body)
        return MaReading(self.path)

    @staticmethod
    def said(reading):
        """``{the plug, or the ids, a record sets: (its op, [the plug of each source], its params)}``."""
        out = {}
        for record in reading.graph()["records"]:
            target = record["target"]
            sources = [source.get("plug", source.get("kind")) for source in record["sources"]]
            out[target if isinstance(target, str) else tuple(target.get("ids", ()))] = record["op"], sources, record["params"]
        return out

    @staticmethod
    def told(record, **values):
        """What an ``expr`` or a ``linear`` *record* (:meth:`said`) gives of its sources' *values*, by name."""
        op, sources, params = record
        text = params["expr"] if op == "expr" else f"a * {params.get('scale', 1.0)} + {params.get('offset', 0.0)}"
        return RigExpr.value(text, dict(zip("abcdefgh", (values[plug.rpartition(".")[2]] for plug in sources))))


class TestAlongAWeight(unittest.TestCase):
    """A target's in-betweens, as shapes that add."""

    @staticmethod
    def maya(steps, weight):
        """How far Maya moves a point at *weight* (measured in Maya 2025): straight from one of
        *steps* to the next, and on past both ends."""
        rows = sorted([(0.0, 0.0), *steps])
        at = min(max(sum(place < weight for place, _far in rows) - 1, 0), len(rows) - 2)
        (a, near), (b, far) = rows[at : at + 2]
        return near + (far - near) * (weight - a) / (b - a)

    def test_the_shapes_apart_add_to_what_maya_draws(self):
        some = random.Random(5)
        for fulls in ((1.0,), (0.5, 1.0), (0.25, 0.6, 1.0), (-0.5, 0.5, 1.0), (0.5, 1.0, 1.5), (0.5, 0.8), (1.0, 2.0)):
            steps = [(full, {0: (some.uniform(-2, 2), 0.0, 0.0), some.randrange(1, 3): (0.0, 1.0, 0.0)}) for full in fulls]
            own, beside = MaShapeWeights.apart(steps)
            for weight in np.linspace(-1.3, 2.3, 37):
                has = own.get(0, (0.0,))[0] * weight + sum(adds.get(0, (0.0,))[0] * MaShapeWeights.shown(fulls, full, weight) for full, adds in beside)
                self.assertAlmostEqual(has, self.maya([(full, moves[0][0]) for full, moves in steps], weight), 9, (fulls, weight))

    def test_and_are_put_together_again(self):
        steps = [(0.25, {0: (1.0, 0, 0)}), (0.6, {0: (3.0, 1, 0), 1: (0, 1.0, 0)}), (1.0, {1: (0, 2.0, 0)})]
        rows = lambda moves: [moves.get(point, (0.0, 0.0, 0.0)) for point in range(2)]  # noqa: E731
        own, beside = MaShapeWeights.apart(steps)
        again = MaShapeWeights.together(1.0, rows(own), [(full, rows(adds)) for full, adds in beside])
        self.assertEqual([full for full, _moves in again], [0.25, 0.6, 1.0])
        for (_full, was), (_same, now) in zip(steps, again):
            np.testing.assert_allclose(now, rows(was), atol=1e-12)

    def plays(self, fulls, **turned):
        """Each in-between of a target whole at *fulls* as another app plays it."""
        last = MaShapeWeights.whole(fulls)
        rows = {f"s{full}": MaShapeWeights.hat(fulls, full) for full in fulls if full != last}
        rows.update(turned)
        return {name: ((lambda at, row=row: float(np.interp(at, *zip(*row)))), [place for place, _much in row]) for name, row in rows.items()}

    def test_in_betweens_are_known_by_what_plays_them(self):
        for fulls in ((0.5, 1.0), (0.25, 0.6, 1.0), (0.4, 0.75, 1.0)):
            told = MaShapeWeights.steps_of(self.plays(fulls), (0.0, 1.0))
            self.assertEqual(told, (1.0, {f"s{full}": full for full in fulls[:-1]}))

    def test_a_shape_that_plays_otherwise_is_none(self):
        """A tent that is no in-between's (it comes back before the weight is whole), two whole at
        one place, one that never is: each is a shape of its own, driven."""
        narrow = [(0.0, 0.0), (0.3, 1.0), (0.6, 0.0)]
        for plays in (dict(b=narrow, a=[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]), dict(a=[(0.0, 0.0), (0.5, 0.8), (1.0, 0.0)])):
            self.assertIsNone(MaShapeWeights.steps_of(self.plays((1.0,), **plays), (0.0, 1.0)), plays)
        self.assertIsNone(MaShapeWeights.steps_of(self.plays((0.5, 1.0)), (0.0, 1.5)), "it holds past 1, where Maya's goes on")


class TestPoints(_Case):
    def test_how_much_of_a_shape_never_says_which(self):
        """The envelope and the weight of a target's group are of what its steps give: which of
        them shows is the weight's alone (measured in Maya 2025). Bug, fixed 2026-12-24: one that
        plays, keyed or driven, moved the in-between's points in place of the whole one's."""
        group = 'setAttr "f_bs.tgdt[1].dwgh" 0.5;\nsetAttr "f_bs.pndr[0]" 1;\n'
        keyed = 'createNode animCurveTU -n "by";\n    setAttr -s 2 ".ktv[0:1]"  0 0.5 10 0.5;\nconnectAttr "by.o" "f_bs.{}";\n'
        driven = CONTROL + wire(("ctl.all", "f_bs.en"))
        for name, half in (("still", 'setAttr "f_bs.en" 0.5;\n'), ("keyed", keyed.format("en")), ("driven", driven), ("a group's", group), ("a group's, keyed", group + keyed.format("tgdt[1].dwgh"))):
            for weight, stands in ((1.0, (0.5, 0.0)), (0.5, (0.0, 0.5)), (0.75, (0.25, 0.25))):
                with self.subTest(name, weight=weight):
                    values = MaEval(self.text(face("f", ("smile",), (0.5,)) + f'setAttr "f_bs.w[0]" {weight};\n' + half))
                    (shape,) = values.scene.find("fShape")
                    points = MaDeforms.points(values, shape, MaMesh.of(values, shape))
                    self.assertEqual([round(float(points[at][1]), 6) for at in (0, 3)], list(stands))


class TestRead(_Case):
    """What sets a weight, stated of the transform that draws the mesh."""

    SMILE, FROWN = "/face.stated.blendShapeWeights:smile", "/face.stated.blendShapeWeights:frown"

    def test_every_kind_of_driver_is_a_record_of_the_weight(self):
        """Bug, fixed 2026-12-24: a weight something drives was told of as keys, a key a frame."""
        curve = """createNode animCurveUU -n "sdk";
            setAttr -s 2 ".ktv[0:1]"  0 0 1 0.5;
            setAttr -s 2 ".kit[0:1]"  2 2;
            setAttr -s 2 ".kot[0:1]"  2 2;
        """
        half = 'createNode multDoubleLinear -n "half";\n    setAttr ".i2" 0.5;\n'
        words = 'createNode expression -n "says";\n    setAttr -k on ".nds";\n    setAttr ".ixp" -type "string" ".O[0] = max(0, .I[0] - 0.2) * .I[1];";\n'
        both = 'createNode combinationShape -n "both";\n    setAttr ".cm" {};\n'
        for name, body, op, gives in (
            ("a wire", wire(("ctl.smile", "face_bs.w[0]")), "linear", 0.4),
            ("math", half + wire(("ctl.smile", "half.i1"), ("half.o", "face_bs.w[0]")), "linear", 0.2),
            ("an expression", words + wire(("ctl.smile", "says.in[0]"), ("ctl.all", "says.in[1]"), ("says.out[0]", "face_bs.w[0]")), "expr", 0.1),
            ("a product", both.format(0) + wire(("ctl.smile", "both.iw[0]"), ("ctl.all", "both.iw[1]"), ("both.ow", "face_bs.w[0]")), "expr", 0.2),
            ("the lowest", both.format(1) + wire(("ctl.smile", "both.iw[0]"), ("ctl.all", "both.iw[1]"), ("both.ow", "face_bs.w[0]")), "expr", 0.4),
        ):
            with self.subTest(name):
                said = self.said(self.read(CONTROL + face("face") + body))
                self.assertEqual(list(said), [self.SMILE])
                self.assertEqual(said[self.SMILE][0], op)
                self.assertAlmostEqual(self.told(said[self.SMILE], smile=0.4, all=0.5), gives)
        said = self.said(self.read(CONTROL + face("face") + curve + wire(("ctl.smile", "sdk.i"), ("sdk.o", "face_bs.w[0]"))))
        self.assertEqual((said[self.SMILE][0], [point[:2] for point in said[self.SMILE][2]["points"]]), ("curve", [[0.0, 0.0], [1.0, 0.5]]))

    def test_a_weight_is_read_as_it_is_set(self):
        """One that keys play and a weight of another mesh reads, and a transform: by the mesh's plug."""
        keys = 'createNode animCurveTU -n "played";\n    setAttr -s 2 ".ktv[0:1]"  1 0 11 1;\ncreateNode transform -n "reader";\n'
        said = self.said(self.read(face("face") + face("other", ("echo",)) + keys + wire(("played.o", "face_bs.w[1]"), ("face_bs.w[1]", "other_bs.w[0]"), ("face_bs.w[1]", "reader.ty"))))
        self.assertEqual({target: sources for target, (_op, sources, _params) in said.items()}, {"/other.stated.blendShapeWeights:echo": [self.FROWN], "/reader.translate.y": [self.FROWN]})

    def test_the_envelope_and_a_group_that_play_are_factors_of_each_weight(self):
        """Bug, fixed 2026-12-24: how much a blend shape gives in all (its envelope, the weight
        of the group a target is in) was left out, so the mesh moved by the whole of each."""
        group = 'setAttr "face_bs.tgdt[1].dwgh" 1;\nsetAttr "face_bs.tgdt[1].pnid" 0;\nsetAttr "face_bs.pndr[0]" 1;\n'
        for body, frown in ((wire(("ctl.all", "face_bs.en")), True), (group + wire(("ctl.all", "face_bs.tgdt[1].dwgh")), False)):
            with self.subTest(body):
                scene = CONTROL + face("face") + 'setAttr "face_bs.w[1]" 0.6;\n' + wire(("ctl.smile", "face_bs.w[0]")) + body
                reading = self.read(scene)
                said = self.said(reading)
                self.assertAlmostEqual(self.told(said[self.SMILE], smile=0.4, all=0.5), 0.2)
                self.assertEqual(self.FROWN in said, frown)
                if frown:  # one that stands still plays as the envelope does
                    self.assertAlmostEqual(self.told(said[self.FROWN], all=0.5), 0.3)
                self.assertEqual([round(weight, 6) for _at, _name, weight, _steps in reading.nodes.shapes(self.uid(reading))], [0.2, 0.3 if frown else 0.6])

    def test_the_groups_of_its_targets_are_told_and_stated(self):
        """Bug, fixed 2026-12-30: what a person sorted the targets of a blend shape into was gone, unsaid."""
        ma = self.text(CONTROL + face("face"))
        blend = ma.find("face_bs")[0]
        self.assertEqual(MaBlendShape(MaEval(ma), blend).groups(), [])
        groups = [
            {"name": "lips", "within": 1, "targets": ["weight[0]"]},
            {"name": "mouth", "within": -1, "targets": []},
        ]
        MaBlendShape.state_groups(ma, blend, groups, ["weight[0]", "weight[1]"])
        self.assertEqual(MaBlendShape(MaEval(ma), blend).groups(), groups)
        self.assertEqual(MaEval(ma).number(blend, "parentDirectory[1]"), 0.0)  # in none

    @staticmethod
    def uid(reading, name="face"):
        return next(uid for uid, node in reading.nodes.nodes.items() if node.name == name)

    def test_one_that_stands_still_is_part_of_the_shape(self):
        """Half an envelope, half a group's in half another's: the weight stays the number its
        driver gives it, and what it moves is as much less."""
        groups = "".join(f'setAttr "face_bs.tgdt[{at}].dwgh" 0.5;\nsetAttr "face_bs.tgdt[{at}].pnid" {up};\n' for at, up in ((0, 0), (1, 0), (2, 1)))
        for body, by in (('setAttr "face_bs.en" 0.5;\n', 0.5), (groups + 'setAttr "face_bs.pndr[0]" 2;\n', 0.25)):
            with self.subTest(body):
                reading = self.read(CONTROL + face("face") + body + wire(("ctl.smile", "face_bs.w[0]")))
                (_at, name, weight, steps), *_rest = reading.nodes.shapes(self.uid(reading))
                self.assertEqual((name, weight, [(full, moved[0]) for full, moved in steps]), ("smile", 0.4, [(1.0, (0.0, by, 0.0))]))
                self.assertEqual(self.said(reading)[self.SMILE][0], "linear")

    def test_an_envelope_of_nothing_leaves_the_shape_whole_and_muted(self):
        nodes = self.read(face("face") + 'setAttr "face_bs.en" 0;\n').nodes
        uid = next(uid for uid, node in nodes.nodes.items() if node.name == "face")
        (at, _name, _weight, steps), *_rest = nodes.shapes(uid)
        self.assertEqual((nodes.shape_muted(at), steps[0][1][0]), (True, (0.0, 1.0, 0.0)))

    def test_a_curve_under_an_envelope_that_plays_is_no_one_record(self):
        """No op of a graph is a curve times a number, so the weight goes as keys, and is said."""
        curve = 'createNode animCurveUU -n "sdk";\n    setAttr -s 2 ".ktv[0:1]"  0 0 1 1;\n'
        said = self.said(self.read(CONTROL + face("face") + curve + wire(("ctl.smile", "sdk.i"), ("sdk.o", "face_bs.w[0]"), ("ctl.all", "face_bs.en"))))
        self.assertEqual(said[self.SMILE][0], "opaque")

    def test_two_meshes_by_one_control_and_a_mesh_placed_twice(self):
        body = CONTROL + face("face") + face("twin", ("smile",)) + 'createNode transform -n "again";\nparent -s -nc -r -add "|face|faceShape" "again";\n'
        said = self.said(self.read(body + wire(("ctl.smile", "face_bs.w[0]"), ("ctl.smile", "twin_bs.w[0]"))))
        self.assertEqual(sorted(said), [self.SMILE, "/twin.stated.blendShapeWeights:smile"])

    def test_what_only_maya_works_out_is_said(self):
        """Bug, fixed 2026-12-24: a pose interpolator's weight stood at 0, and only a plug-in
        that draws was said."""
        posed = 'createNode poseInterpolator -n "posesShape" -p "ctl";\n' + wire(("ctl.m", "posesShape.driver[0].driverMatrix"), ("posesShape.out[1]", "face_bs.w[0]"))
        reading = self.read(CONTROL + face("face") + posed)
        self.assertTrue([line for line in reading.unread() if "face" in line and "poseInterpolator" in line], reading.unread())

    def test_steps_under_an_envelope_that_plays_are_said(self):
        reading = self.read(CONTROL + face("face", steps=(0.5,)) + wire(("ctl.smile", "face_bs.w[0]"), ("ctl.all", "face_bs.en")))
        reading.graph()
        self.assertTrue([line for line in reading.unread() if "face_bs" in line and "in-between" in line], reading.unread())


class TestBuild(_Case):
    """A record of each op set onto a weight, by the code that sets one onto any channel."""

    TARGET = "/face.stated.blendShapeWeights:smile"

    def built(self, *records, body="", channels=None):
        scene = self.text(CONTROL + face("face") + body)
        nodes = [node for node in scene.nodes.values() if scene.is_a(node, "transform")]
        graph = {"version": 1, "source": {"host": "blender", "up_axis": "y", "angular_unit": "rad", "linear_unit": "m", "fps": 24}, "nodes": [{"id": f"/{node.name}"} for node in nodes], "records": list(records)}
        said = MaRigBuilder(scene, channels=channels).build(graph, nodes)
        self.assertEqual(said["built"], [record["id"] for record in records], said["report"])
        return MaText.load(scene.write(self.path))

    def record(self, op, sources, target=TARGET, name="rec", **params):
        return {"id": name, "shape": "channel", "op": op, "target": target, "sources": sources, "params": params}

    def sources(self, *words):
        return [{"role": role, "plug": f"/ctl.{word}"} for role, word in zip("ab", words)]

    def test_each_op_lands_on_a_weight(self):
        for op, words, params, gives in (
            ("linear", ("smile",), {}, 0.4),
            ("linear", ("smile",), {"scale": 0.5, "offset": 0.1}, 0.3),
            ("expr", ("smile", "all"), {"expr": "clamp(a * b * 4.0, 0.0, 0.7)"}, 0.7),
            ("curve", ("smile",), {"points": [[0.0, 0.0], [0.8, 1.0]], "interp": "linear"}, 0.5),
        ):
            with self.subTest(op=op, params=params):
                scene = self.built(self.record(op, self.sources(*words), **params))
                (blend,) = scene.find("face_bs")
                self.assertAlmostEqual(MaEval(scene).number(blend, "weight[0]"), gives, 5)
                self.assertNotIn("weight", " ".join(blend.added), "it is Maya's own, never added")
                self.assertEqual([node.name for node in scene.nodes.values() if "[" in node.name or "]" in node.name], [], "Maya reads no more of a file from such a name on")
                said = self.said(MaReading(self.path))
                self.assertEqual(list(said), [self.TARGET], "and is read as what was built")

    def test_two_weights_by_one_network(self):
        expr = {"expr": "clamp(a * 2.0, 0.0, 1.0)"}
        scene = self.built(self.record("expr", self.sources("smile"), **expr), self.record("expr", self.sources("smile"), "/face.stated.blendShapeWeights:frown", "again", **expr))
        (blend,), values = scene.find("face_bs"), MaEval(scene)
        self.assertEqual([round(values.number(blend, f"weight[{at}]"), 5) for at in (0, 1)], [0.8, 0.8])

    def test_a_shape_worn_twice_has_one_record_for_both_blend_shapes(self):
        """Bug, fixed 2026-12-24: of a shape that two meshes wear, each its blend shape's in Maya,
        one alone was driven."""

        class Worn(PureMaChannels):
            def weight_plugs(self, node, weight):
                return [(blend, "weight[0]") for blend in self.scene.nodes.values() if blend.type == "blendShape"]

        channels = Worn()
        scene = self.text(CONTROL + face("face") + face("twin", ("smile",)))
        channels.scene = scene
        nodes = [node for node in scene.nodes.values() if scene.is_a(node, "transform")]
        graph = {"version": 1, "source": {"host": "blender", "up_axis": "y", "angular_unit": "rad", "linear_unit": "m", "fps": 24}, "nodes": [{"id": f"/{node.name}"} for node in nodes], "records": [self.record("linear", self.sources("smile"), scale=0.5)]}
        self.assertEqual(MaRigBuilder(scene, channels=channels).build(graph, nodes)["built"], ["rec"])
        values = MaEval(scene)
        self.assertEqual([round(values.number(scene.find(name)[0], "weight[0]"), 5) for name in ("face_bs", "twin_bs")], [0.2, 0.2])

    def test_a_weight_the_mesh_has_not_is_refused_by_name(self):
        scene = self.text(CONTROL + face("face"))
        nodes = [node for node in scene.nodes.values() if scene.is_a(node, "transform")]
        graph = {"version": 1, "source": {"host": "blender", "up_axis": "y", "fps": 24}, "nodes": [{"id": f"/{node.name}"} for node in nodes], "records": [self.record("linear", self.sources("smile"), "/face.stated.blendShapeWeights:gone")]}
        said = MaRigBuilder(scene).build(graph, nodes)
        self.assertEqual(said["built"], [])
        self.assertIn("no blend shape of face has a target of that name", str(said["report"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

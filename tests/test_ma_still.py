# !/usr/bin/python
# coding=utf-8
"""What the math of a ``.ma`` gives that nothing moves (``MaStill``): a file with a node of still
numbers wired into any plug lands as the one with the number set there."""

import gzip
import json
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from pythontk import MaEval, MaMaterials, MaReading, MaStill
from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_nodes import MaNodes
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaText

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
RANGE = 'createNode script -n "sceneConfigurationScriptNode";\n\tsetAttr ".b" -type "string" "playbackOptions -min 1 -max 11 -ast 1 -aet 11 ";\n\tsetAttr ".st" 6;\n'
KEYS = 'createNode animCurveTL -n "{0}";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 11 5;\n'
CUBE = 'createNode transform -n "{0}";\ncreateNode locator -n "{0}Shape" -p "{0}";\n'


def feeds(number, plug, angle=False):
    """A node of still numbers that gives *plug* the number *number*, by way of the conversion
    Maya puts on a wire into an *angle*."""
    made = f'createNode multiplyDivide -n "fed";\n\tsetAttr ".i1x" {number * 2.0!r};\n\tsetAttr ".i2x" 0.5;\n'
    turns = f'createNode unitConversion -n "turns";\n\tsetAttr ".cf" {math.pi / 180.0!r};\nconnectAttr "fed.ox" "turns.i";\n'
    return f'{made}{turns}connectAttr "turns.o" "{plug}";\n' if angle else f'{made}connectAttr "fed.ox" "{plug}";\n'


class _Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def read(self, body, name="scene.ma"):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + RANGE + body)
        return MaReading(path)

    def told(self, reading):
        """All that a landing is told of *reading*'s nodes and rig, by name: a key's time to a millionth of a
        frame, for a file is written with single precision."""
        rig, machinery = reading.apparatus("rig")
        records = [{key: value for key, value in record.items() if key not in ("provenance", "id")} for record in rig["graph"]["records"]] if rig else []
        nodes, curves = reading.nodes, reading.nodes.curves()
        out = {
            held.path: {
                "shown": nodes.shown(uid), "undrawn": nodes.undrawn(uid), "hides": nodes.hides(uid), "limits": nodes.limits(uid), "place": np.round(nodes.world(uid), 9).tolist(),
                "keys": {name: {axis: [np.round(channel.times, 6).tolist(), np.round(channel.values, 9).tolist()] for axis, channel in of.items()} for name, of in curves.get(uid, {}).items()},
                "props": nodes.look(uid),
            }
            for uid, held in nodes.nodes.items()
        }  # fmt: skip
        return {"nodes": out, "layers": nodes.layers(), "records": records, "machinery": machinery, "play": rig.get("verify_samples") if rig else None}

    def fixture(self, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            return MaText.parse(fh.read())


class TestStill(_Case):
    maxDiff = None
    #: What reads a number some other way than as a channel: ``{the plug: (the scene, a number)}``.
    READ = {
        "a.visibility": (CUBE.format("a"), 0.0),
        "aShape.visibility": (CUBE.format("a"), 0.0),
        "a.lodVisibility": (CUBE.format("a"), 0.0),
        "a.overrideVisibility": (CUBE.format("a") + 'setAttr "a.ove" yes;\n', 0.0),
        "top.visibility": ('createNode transform -n "top";\n' + 'createNode transform -n "a" -p "top";\n', 0.0),
        "off.visibility": (CUBE.format("a") + 'createNode displayLayer -n "off";\nconnectAttr "off.di" "a.do";\n', 0.0),
        "a.inheritsTransform": ('createNode transform -n "top";\n\tsetAttr ".tx" 4;\ncreateNode transform -n "a" -p "top";\n', 0.0),
        "a.rotateOrder": (CUBE.format("a") + 'setAttr "a.r" -type "double3" 10 20 30;\n', 3.0),
        "a.rotateAxisY": (CUBE.format("a"), 35.0),
        "a.rotatePivotX": (CUBE.format("a") + 'setAttr "a.ry" 40;\n', 1.5),
        "a.maxTransXLimit": (CUBE.format("a") + 'setAttr "a.maxTransXLimitEnable" yes;\nsetAttr "a.tx" 2;\n', 2.5),
        "a.translateX": (CUBE.format("a"), 2.5),
        "a.translate.translateY": (CUBE.format("a"), -1.25),
        "a.rotateZ": (CUBE.format("a"), 40.0),
        "j.segmentScaleCompensate": ('createNode joint -n "top";\n\tsetAttr ".s" -type "double3" 2 1 1;\ncreateNode joint -n "j" -p "top";\n\tsetAttr ".tx" 3;\nconnectAttr "top.s" "j.is";\n', 0.0),
        "j.jointOrientX": ('createNode joint -n "j";\n\tsetAttr ".ry" 20;\n', 50.0),
        "con.w0": (
            CUBE.format("a") + CUBE.format("b") + 'setAttr "b.ty" 8;\n' + CUBE.format("c") + KEYS.format("k") + 'connectAttr "k.o" "a.ty";\n'
            'createNode pointConstraint -n "con" -p "c";\n\taddAttr -ci true -k true -sn "w0" -ln "aW0" -dv 1 -min 0 -at "double";\n\taddAttr -ci true -k true -sn "w1" -ln "bW1" -dv 1 -min 0 -at "double";\n'
            + "".join(f'connectAttr "{n}.t" "con.tg[{k}].tt";\nconnectAttr "{n}.rp" "con.tg[{k}].trp";\nconnectAttr "{n}.rpt" "con.tg[{k}].trt";\nconnectAttr "{n}.pm" "con.tg[{k}].tpm";\nconnectAttr "con.w{k}" "con.tg[{k}].tw";\n' for k, n in enumerate("ab"))
            + 'connectAttr "c.pim" "con.cpim";\nconnectAttr "c.rp" "con.crp";\nconnectAttr "c.rpt" "con.crt";\nconnectAttr "con.ctx" "c.tx";\nconnectAttr "con.cty" "c.ty";\nconnectAttr "con.ctz" "c.tz";\n',
            0.25,
        ),
        "path.uValue": (
            'createNode transform -n "way";\ncreateNode nurbsCurve -n "wayShape" -p "way";\n\tsetAttr ".cc" -type "nurbsCurve" 1 1 0 no 3\n2 0 1\n2\n0 0 0\n10 0 0;\n' + CUBE.format("a") + KEYS.format("k") + 'connectAttr "k.o" "way.ty";\n'
            'createNode motionPath -n "path";\n\tsetAttr ".fm" yes;\nconnectAttr "wayShape.ws" "path.gp";\nconnectAttr "path.xc" "a.tx";\nconnectAttr "path.yc" "a.ty";\nconnectAttr "path.zc" "a.tz";\n',
            0.7,
        ),
    }  # fmt: skip

    def test_a_still_number_wired_in_lands_as_the_number(self):
        """Regressions, fixed 2026-12-29: a number nothing moves had no record, whatever read it: a
        constraint lost the weight it reads and was taken back, a path its place, and a switch it
        turned off came back on, unsaid."""
        for plug, (body, number) in self.READ.items():
            with self.subTest(plug):
                node, _dot, attr = plug.partition(".")
                plain = self.told(self.read(f'{body}setAttr "{node}.{attr}" {number!r};\n', "plain.ma"))
                self.assertNotEqual(plain, self.told(self.read(body, "none.ma")), "it says nothing")
                reading = self.read(body + feeds(number, plug, attr.startswith(("rotateAxis", "rotateZ", "jointOrient"))), "fed.ma")
                self.assertEqual(self.told(reading), plain)
                self.assertEqual(reading.notices, [])

    def test_what_the_file_says_anyway_is_no_setting_of_it(self):
        """A node a default is wired into was given no setting: nothing rides to the other app."""
        body = 'createNode joint -n "a";\ncreateNode joint -n "b" -p "a";\n\tsetAttr ".tx" 3;\ncreateNode ikEffector -n "e" -p "a";\nconnectAttr "b.tx" "e.tx";\ncreateNode ikHandle -n "h";\nconnectAttr "a.msg" "h.hsj";\nconnectAttr "e.hp" "h.hee";\n'
        notes = lambda reading: {held.path: reading.nodes.notes(uid) for uid, held in reading.nodes.nodes.items()}  # noqa: E731
        plain = notes(self.read(body))
        for plug, number in (("h.priority", 1.0), ("h.dTwistRampMult", 90.0), ("h.snapEnable", 1.0)):
            with self.subTest(plug):
                self.assertEqual(notes(self.read(body + feeds(number, plug))), plain)
                self.assertNotEqual(notes(self.read(body + feeds(0.0, plug))), plain)

    def test_a_matrix_of_still_numbers_is_the_matrix(self):
        body = CUBE.format("a")
        plain = self.told(self.read(body + 'setAttr "a.opm" -type "matrix" 0 2 0 0 -1 0 0 0 0 0 1 0 3 4 5 1;\n'))
        made = 'createNode composeMatrix -n "c";\n\tsetAttr ".it" -type "double3" 3 4 5;\n\tsetAttr ".irz" 90;\n\tsetAttr ".isx" 2;\nconnectAttr "c.omat" "a.opm";\n'
        self.assertEqual(self.told(self.read(body + made)), plain)

    def test_of_a_vector_wired_whole_what_moves_keeps_its_wire(self):
        """Bug, fixed 2026-12-28: the parts of a node's output that read nothing, wired with one that
        does, were records of their own: a driver of a number each, and an ``expression`` node on the
        way home; and of a vector a person gave, once none, a key a frame."""
        scene = MaTextScene(self.fixture("ma_still_parts"))
        with gzip.open(os.path.join(FIXTURES, "ma_still_parts.json.gz"), "rt") as fh:
            truth = json.load(fh)
        held = {(node.name, plug) for node, plug in MaStill(scene).fold()}
        self.assertLessEqual({("mul", "translateY"), ("mul", "translateZ"), ("sum", "translateY"), ("sum", "translateZ")}, held)
        for frame, rows in truth.items():
            scene.values.go(float(frame))
            for name, want in rows.items():
                np.testing.assert_allclose(scene.values.world(scene.named(name)[0]), want[:16], atol=1e-6, err_msg=f"{name} at {frame}")
        graph = RigGraph.from_dict(MaRigReading(scene).graph())
        self.assertEqual(sorted(record.target for record in graph.records), ["/mul.translate.x", "/own.partY", "/reads.translate.x", "/rev.translate.x", "/sum.translate.x"])
        self.assertEqual((graph.coverage()["unaccounted"], graph.source["inert"]), (0, {"multiplyDivide": ["stays_md"], "reverse": ["stays_r"]}))
        nodes = MaNodes(scene.values, [node for node in scene.scene.nodes.values() if not node.parents and scene.is_a(node, "transform")], span=(1.0, 24.0))
        told = {nodes.nodes[uid].name: {name: sorted(moves) for name, moves in of.items()} for uid, of in nodes.curves().items()}
        self.assertEqual({name: of for name, of in told.items() if name in ("own", "mul", "sum")}, {"own": {"part": [1]}, "mul": {"translate": [0]}, "sum": {"translate": [0]}})

    def test_what_may_move_is_no_number(self):
        """A control at rest is still a hand's to move, the clock runs, a key is a person's, and an
        expression that gives a number is one the other app has a word for."""
        body = 'createNode transform -n "a";\ncreateNode transform -n "ctl";\n\taddAttr -ci true -sn "how" -ln "how" -at "long" -dv 1;\ncreateNode multiplyDivide -n "md";\nconnectAttr "md.ox" "a.tx";\n'
        for name, fed in {
            "a control": 'connectAttr "ctl.tx" "md.i1x";\n',
            "a control, by what sets how the node works": 'connectAttr "ctl.how" "md.op";\n',
            "the clock": 'connectAttr ":time1.o" "md.i1x";\n',
            "keys": KEYS.format("k") + 'connectAttr "k.o" "md.i1x";\n',
            "a loop": 'createNode multiplyDivide -n "back";\nconnectAttr "md.ox" "back.i1x";\nconnectAttr "back.ox" "md.i1x";\n',
            "a control, read off the math it goes into": 'createNode multiplyDivide -n "goes";\nconnectAttr "ctl.tx" "goes.i1x";\nconnectAttr "goes.i1x" "md.i1x";\n',
            "what a plug-in works out, wired whole": self.PLUGGED,
        }.items():
            with self.subTest(name):
                self.assertEqual(MaStill(MaTextScene(MaText.parse((HEAD + body + fed).encode()))).fold(), [])
        words = 'createNode expression -n "says";\n\tsetAttr -s 1 ".out";\n\tsetAttr ".ixp" -type "string" ".O[0]=2.5";\nconnectAttr "says.out[0]" "a.ty";\n'
        self.assertEqual([record.op for record in RigGraph.from_dict(self.read(CUBE.format("a") + words).apparatus("rig")[0]["graph"]).records], ["expr"])

    #: A node with an attribute of a person's own, which nothing drives; and one no table knows.
    DIAL = 'createNode {0} -n "sets";\n\taddAttr -ci true -k true -sn "stretch" -ln "stretch" -at "double";\n\tsetAttr -k on ".stretch" {1!r};\n'
    PLUGGED = 'createNode aPlugInsNode -n "plugged";\nconnectAttr "plugged.output" "md.i1";\n'

    def test_what_may_move_past_math_is_told(self):
        """Regression, fixed 2026-12-29: a plug-in's vector was no number at all, unsaid, where a
        scalar of its was told."""
        for wire in ('connectAttr "md.ox" "a.tx";\n', 'connectAttr "md.o" "a.t";\n'):
            with self.subTest(wire=wire):
                reading = self.read(CUBE.format("a") + 'createNode multiplyDivide -n "md";\n\tsetAttr ".i2" -type "float3" 2 2 2;\n' + wire + self.PLUGGED)
                records = RigGraph.from_dict(reading.apparatus("rig")[0]["graph"]).records
                self.assertIn(("opaque", "md"), [(record.op, record.params.get("origin", {}).get("node")) for record in records])

    def test_a_dial_no_other_app_has_a_node_for_stands_at_its_number_and_is_told(self):
        """Bug, fixed 2026-12-29: what a person can turn on a node of math, or on a ``network`` node, was
        left to a bake that keys motion alone: an object it hid was shown, a material's number was the
        default, and a rig one more control moved was keyed. A dial on a node that arrives still drives."""
        for plug, (body, number) in self.READ.items():
            node, _dot, attr = plug.partition(".")
            if attr.startswith(("rotateAxis", "rotateZ", "jointOrient")):
                continue
            plain = self.told(self.read(f'{body}setAttr "{node}.{attr}" {number!r};\n', "plain.ma"))
            for kind in ("multiplyDivide", "network"):
                for by in ("", 'createNode multDoubleLinear -n "md";\n\tsetAttr ".i2" 1;\nconnectAttr "sets.stretch" "md.i1";\n'):
                    with self.subTest(plug, kind=kind, by=bool(by)):
                        reading = self.read(f'{body}{self.DIAL.format(kind, number)}{by}connectAttr "{"md.o" if by else "sets.stretch"}" "{plug}";\n', "fed.ma")
                        self.assertEqual(self.told(reading), plain)
                        self.assertEqual([line for line in reading.unread() if "sets.stretch" in line], [f"1 setting (sets.stretch) stays at its number: the node it is on is Maya's alone ({kind})."])
        moved = CUBE.format("a") + CUBE.format("ctl") + 'createNode multDoubleLinear -n "md";\nconnectAttr "sets.stretch" "md.i1";\nconnectAttr "ctl.tx" "md.i2";\nconnectAttr "md.o" "a.tx";\n'
        for kind, sources in (("network", ["/ctl"]), ("transform", ["/sets", "/ctl"])):
            with self.subTest("one of two numbers", kind=kind):
                fed = self.read(self.DIAL.format(kind, 3.0) + moved)
                records = RigGraph.from_dict(fed.apparatus("rig")[0]["graph"]).records
                self.assertEqual([record.source_ids() for record in records], [sources])
        kept = '\taddAttr -ci true -sn "constraintStack" -ln "constraintStack" -dt "string";\n\tsetAttr ".constraintStack" -type "string" "[]";\n'
        self.assertEqual(self.wires(self.DIAL.format("network", 3.0) + kept + CUBE.format("a") + 'connectAttr "sets.stretch" "a.tx";\n'), [])

    #: What feeds a setting on a node no other app has, and the plug it is fed by.
    FED = {"a control": ('createNode transform -n "ctl";\n\tsetAttr ".tx" 0.5;\n', "ctl.tx"), "keys": (KEYS.format("fed_k").replace("TL", "TU"), "fed_k.o")}
    PASS = 'createNode network -n "{0}";\n\taddAttr -ci true -k true -sn "by" -ln "by" -min 0 -max 1 -at "{1}";\n'

    def test_a_setting_that_passes_on_what_feeds_it_lands_as_the_wire_it_passes_on(self):
        """Bug, fixed 2026-12-29: a control's channel, or keys, sent by way of an attribute of a
        ``network`` node was no driver any reader knew, and all it moved was keyed frame by frame."""
        for plug, (body, _number) in self.READ.items():
            node, _dot, attr = plug.partition(".")
            if attr.startswith(("rotateAxis", "rotateZ", "jointOrient")):
                continue
            for kind, (feeds_it, end) in self.FED.items():
                straight = self.told(self.read(f'{body}{feeds_it}connectAttr "{end}" "{plug}";\n', "straight.ma"))
                for hops in (1, 3):
                    with self.subTest(plug, fed=kind, hops=hops):
                        nodes = "".join(self.PASS.format(f"sets{k}", "double") for k in range(hops))
                        wires = "".join(f'connectAttr "sets{k}.by" "sets{k + 1}.by";\n' for k in range(hops - 1))
                        reading = self.read(f'{body}{feeds_it}{nodes}connectAttr "{end}" "sets0.by";\n{wires}connectAttr "sets{hops - 1}.by" "{plug}";\n', "passed.ma")
                        self.assertEqual(self.told(reading), straight)
                        named = ", ".join(f"sets{k}.by" for k in range(hops))
                        self.assertEqual(len([line for line in reading.unread() if all(f"sets{k}.by" in line for k in range(hops)) and "Maya's alone" in line]), 1, (named, reading.unread()))

    #: Keys of each kind of tangent, going on past their ends.
    CURVE = (
        'createNode animCurve{1} -n "{0}";\n\tsetAttr ".tan" 18;\n\tsetAttr ".wgt" {5};\n\tsetAttr -s 4 ".ktv[0:3]"  1 0 4 30 7 -10 11 {2};\n\tsetAttr -s 4 ".kit[0:3]"  18 1 2 3;\n\tsetAttr -s 4 ".kot[0:3]"  18 1 5 2;\n'
        '\tsetAttr -s 4 ".kix[1:3]"  {3};\n\tsetAttr -s 4 ".kiy[1:3]"  {4};\n\tsetAttr -s 4 ".kox[1:3]"  {3};\n\tsetAttr -s 4 ".koy[1:3]"  {4};\n\tsetAttr ".pre" 3;\n\tsetAttr ".pst" 1;\n'
    )

    def curved(self, kind, unit, weighted):
        """Such keys, the hand-set tangent rising two (one of which is *unit*, as Maya holds it) in a tenth of a second."""
        return self.CURVE.format("k", kind, 40, "0.1 1 1", f"{2.0 * unit!r} 0 0", weighted)

    def test_keys_wired_through_a_conversion_are_keys_of_the_other_unit(self):
        """Bug, fixed 2026-12-30: keys of a plain number wired into an angle, by way of the conversion
        Maya puts there, landed as a key a frame, with a settings node between or none."""
        turn = math.pi / 180.0
        by = 'createNode unitConversion -n "{0}";\n\tsetAttr ".cf" {1!r};\n'.format
        a, wire = CUBE.format("a"), 'connectAttr "{0}" "{1}";\n'.format
        meters = "currentUnit -l meter -a radian -t film;\n"
        for weighted in ("no", "yes"):
            slope = lambda kind, unit, weighted=weighted: self.curved(kind, unit, weighted)  # noqa: E731
            plain = a + slope("TA", turn) + wire("k.o", "a.ry")
            cases = {
                "into an angle": (a + slope("TU", 1.0) + by("c", turn) + wire("k.o", "c.i") + wire("c.o", "a.ry"), plain),
                "by way of settings": (a + slope("TU", 1.0) + self.PASS.format("sets", "double") + by("c", turn) + wire("k.o", "sets.by") + wire("sets.by", "c.i") + wire("c.o", "a.ry"), plain),
                "through two": (a + slope("TU", 1.0) + by("c", 2.0 * turn) + by("d", 0.5) + wire("k.o", "c.i") + wire("c.o", "d.i") + wire("d.o", "a.ry"), plain),
                "an angle into a plain number": (a + slope("TA", turn) + by("c", 1.0 / turn) + wire("k.o", "c.i") + wire("c.o", "a.sy"), a + slope("TU", 1.0) + wire("k.o", "a.sy")),
                "in meters": (meters + a + slope("TU", 1.0) + by("c", 100.0) + wire("k.o", "c.i") + wire("c.o", "a.ty"), meters + a + slope("TL", 100.0) + wire("k.o", "a.ty")),
            }
            for name, bodies in cases.items():
                with self.subTest(name, weighted=weighted):
                    made, straight = (self.read(body, f"{at}.ma") for at, body in enumerate(bodies))
                    self.assertEqual(self.told(made), self.told(straight))
                    ours, theirs = [channel.key_curve(24.0, 0.0) for reading in (made, straight) for of in reading.nodes.curves().values() for axes in of.values() for channel in axes.values()]
                    self.assertEqual([[(key.time, key.interpolation, key.broken) for key in curve.keys if not key.generated] for curve in (ours, theirs)], [[(1, "bezier", False), (4, "bezier", False), (7, "step", False), (11, "bezier", False)]] * 2)
                    off = float(np.spacing(np.float32(11.0)))  # a key's time once written, in single precision: along a steep curve, some of its value
                    for frame in np.arange(-20.0, 30.0, 0.25):
                        near = [theirs.evaluate(frame + by) for by in (-off, 0.0, off)]
                        self.assertTrue(min(near) - 1e-9 <= ours.evaluate(frame) <= max(near) + 1e-9, (frame, ours.evaluate(frame), near))

    def test_each_end_of_a_long_chain_is_found_in_one_walk(self):
        """Bug, fixed 2026-12-30: what feeds a chain of settings was walked again for each wire of it, 16
        seconds for one of 1200."""
        long = 300
        body = CUBE.format("ctl") + "".join(CUBE.format(f"t{k}") + self.PASS.format(f"m{k}", "double") for k in range(long))
        body += 'connectAttr "ctl.tx" "m0.by";\n' + "".join(f'connectAttr "m{k}.by" "m{k + 1}.by";\n' for k in range(long - 1)) + "".join(f'connectAttr "m{k}.by" "t{k}.tx";\n' for k in range(long))
        scene = MaTextScene(MaText.parse((HEAD + body).encode()))
        still, asked = MaStill(scene), []
        passes = still._passes
        still._passes = lambda *ends: asked.append(ends) or passes(*ends)
        still.fold()
        self.assertEqual({(end[0].name, end[1]) for k in range(long) for end in [scene.source(scene.named(f"t{k}")[0], "translateX")]}, {("ctl", "translateX")})
        self.assertLess(len(asked), 8 * long)

    def test_a_rig_routed_through_a_settings_node_is_driven_by_its_control(self):
        """The scene is one Maya made (``fixtures/ma_passed``, held to what it plays by the scene trip): a
        node of settings between a control and a constraint's weights, a switch, a place, a turn, a
        choice, a vector and a matrix, a light's level and a shader's roughness; and keys on the node."""
        scene = MaTextScene(self.fixture("ma_passed"))
        still = MaStill(scene)
        self.assertEqual(still.fold(), [])
        self.assertEqual(sorted(still.passed), ["more.follow", *(f"settings.{name}" for name in ("beat", "bend", "far", "follow", "on", "shown", "space", "spot", "stands"))])
        feeds = lambda name, plug: (lambda end: (end[0].type, end[1]))(scene.source(scene.named(name)[0], plug))  # noqa: E731
        self.assertEqual([feeds("less", "inputX"), feeds("gloss", "specularRoughness"), feeds("lampShape", "intensity"), feeds("near", "visibility"), feeds("mate", "translate"), feeds("held", "offsetParentMatrix")], [("transform", "follow"), ("transform", "follow"), ("transform", "follow"), ("transform", "shown"), ("transform", "translate"), ("transform", "worldMatrix")])
        self.assertEqual([feeds("paint", "specularRoughness")[0], feeds("lift", "translateY")[0], feeds("far", "visibility")[0]], ["animCurveTU"] * 3)
        self.assertNotIn("opaque", [record.op for record in RigGraph.from_dict(MaRigReading(scene).graph()).records])

    def test_what_passes_a_number_on_as_another_stays(self):
        """Maya rounds what is wired into a whole number, and an on/off is on from a half; no limit of
        the attribute's own holds it (measured in Maya 2025)."""
        body = CUBE.format("a") + 'createNode transform -n "ctl";\n\taddAttr -ci true -sn "how" -ln "how" -at "{0}";\n' + self.PASS.format("sets", "{1}") + 'createNode condition -n "is";\nconnectAttr "ctl.how" "sets.by";\nconnectAttr "sets.by" "{2}";\n'
        for given, passed, into, goes in (
            ("double", "long", "a.ty", False),
            ("double", "bool", "a.ty", False),
            ("long", "bool", "is.ft", False),
            ("double", "bool", "a.v", True),  # an on/off again, which rounds as it did
            ("double", "long", "a.v", True),
            ("double", "long", "a.ro", True),
            ("bool", "long", "a.ty", True),
            ("long", "enum", "is.ft", True),
            ("bool", "bool", "a.ty", True),
            ("double", "double", "a.ty", True),
        ):
            with self.subTest(given=given, passed=passed, into=into):
                scene = MaTextScene(MaText.parse((HEAD + body.format(given, passed, into)).encode()))
                still, (node, attr) = MaStill(scene), into.split(".")
                self.assertEqual(still.fold(), [])
                end = scene.named(node)[0]
                fed = scene.source(end, scene.scene.long(end, attr))
                self.assertEqual((fed[0].name, still.passed), ("ctl", {"sets.by": "network"}) if goes else ("sets", {}))

    def test_an_on_off_gives_one_whatever_it_is_given(self):
        """Bug, fixed 2026-12-29: one wired from a 2 gave 2 on (measured in Maya 2025: 1)."""
        body = CUBE.format("a") + 'createNode transform -n "ctl";\n' + self.PASS.format("sets", "{0}") + 'connectAttr "ctl.tx" "sets.by";\nconnectAttr "sets.by" "a.ty";\n'
        for kind, wanted in (("bool", (0.0, 1.0, 1.0, 1.0)), ("long", (0.0, 1.0, 2.0, -3.0)), ("double", (0.25, 0.5, 2.0, -2.5))):
            for given, want in zip((0.25, 0.5, 2.0, -2.5), wanted):
                with self.subTest(kind=kind, given=given):
                    scene = MaTextScene(MaText.parse((HEAD + body.format(kind) + f'setAttr "ctl.tx" {given!r};\n').encode()))
                    self.assertEqual(scene.get(scene.named("a")[0], "translateY"), want)

    def test_a_vector_is_passed_on_whole_or_part_by_part(self):
        body = CUBE.format("a") + CUBE.format("ctl") + KEYS.format("k") + 'createNode network -n "sets";\n\taddAttr -ci true -sn "by" -ln "by" -at "double3" -nc 3;\n' + "".join(f'\taddAttr -ci true -sn "by{x}" -ln "by{x}" -at "double" -p "by";\n' for x in "XYZ") + 'connectAttr "sets.by" "a.t";\n'
        for wires, straight in (
            ('connectAttr "ctl.t" "sets.by";\n', 'connectAttr "ctl.t" "a.t";\n'),
            ('connectAttr "k.o" "sets.byX";\nconnectAttr "ctl.ty" "sets.byZ";\n', 'connectAttr "k.o" "a.tx";\nconnectAttr "ctl.ty" "a.tz";\n'),
        ):
            with self.subTest(wires):
                self.assertEqual(self.told(self.read(body + wires)), self.told(self.read(CUBE.format("a") + CUBE.format("ctl") + KEYS.format("k") + straight, "straight.ma")))
        # Three angles, by the conversions Maya puts on both wires.
        turns = "".join(f'createNode unitConversion -n "{name}";\n\tsetAttr ".cf" {by!r};\n' for name, by in (("said", 180.0 / math.pi), ("turns", math.pi / 180.0)))
        turned = self.read(turns + body.replace('"a.t"', '"turns.i"') + 'connectAttr "ctl.r" "said.i";\nconnectAttr "said.o" "sets.by";\nconnectAttr "turns.o" "a.r";\n')
        records = RigGraph.from_dict(turned.apparatus("rig")[0]["graph"]).records
        self.assertEqual(sorted((record.op, record.target, *(source["plug"] for source in record.sources)) for record in records), [("linear", f"/a.rotate.{x}", f"/ctl.rotate.{x}") for x in "xyz"])

    def test_what_a_scenes_records_and_a_loop_pass_on_stays(self):
        kept = '\taddAttr -ci true -sn "constraintStack" -ln "constraintStack" -dt "string";\n\tsetAttr ".constraintStack" -type "string" "[]";\n'
        for name, extra, wires in (
            ("another app's constraints", kept, 'connectAttr "ctl.tx" "sets.by";\n'),
            ("a loop", self.PASS.format("back", "double"), 'connectAttr "sets.by" "back.by";\nconnectAttr "back.by" "sets.by";\n'),
        ):
            with self.subTest(name):
                scene = MaTextScene(MaText.parse((HEAD + CUBE.format("a") + CUBE.format("ctl") + self.PASS.format("sets", "double") + extra + wires + 'connectAttr "sets.by" "a.tx";\n').encode()))
                still = MaStill(scene)
                self.assertEqual(still.fold(), [])
                self.assertEqual(still.passed, {})

    def test_a_number_a_record_names_by_its_own_plug_is_read_there(self):
        """How far along a curve a point is (``MaEval.DIALS``): what reads it off that node reads the
        plug, not the keys that set it, of which there would be two once home."""
        body = CUBE.format("a") + KEYS.format("k") + 'createNode pointOnCurveInfo -n "at";\ncreateNode multDoubleLinear -n "md";\n\tsetAttr ".i2" 0.5;\n'
        scene = MaTextScene(MaText.parse((HEAD + body + 'connectAttr "k.o" "at.pr";\nconnectAttr "at.pr" "md.i1";\nconnectAttr "md.o" "a.tx";\n').encode()))
        still = MaStill(scene)
        self.assertEqual(still.fold(), [])
        fed = scene.source(scene.named("md")[0], "input1")
        self.assertEqual((fed[0].name, fed[1], still.passed), ("at", "parameter", {}))

    def wires(self, body):
        return MaStill(MaTextScene(MaText.parse((HEAD + body).encode()))).fold()

    def test_a_number_set_on_math_follows_its_own_wire_alone(self):
        """One read off a node of math is the one set there, whatever else moves on that node."""
        body = CUBE.format("a") + CUBE.format("b") + 'createNode transform -n "ctl";\ncreateNode multiplyDivide -n "md";\n\tsetAttr ".i1x" 5;\nconnectAttr "ctl.tx" "md.i2x";\nconnectAttr "md.ox" "a.tx";\nconnectAttr "md.i1x" "b.ty";\n'
        scene = MaTextScene(MaText.parse((HEAD + body).encode()))
        self.assertEqual([(node.name, plug) for node, plug in MaStill(scene).fold()], [("b", "translateY")])
        self.assertEqual(scene.get(scene.named("b")[0], "translateY"), 5.0)

    def test_what_a_person_wires_onto_math_is_nothing_it_reads(self):
        """Bug, fixed 2026-12-29: a matrix of still numbers a rig's own node pointed at, by a message
        or by a note, was a rig till it had been to the other app and back."""
        made = 'createNode composeMatrix -n "c";\n\taddAttr -ci true -sn "owner" -ln "owner" -at "message";\n\taddAttr -ci true -sn "how" -ln "how" -at "double";\n\tsetAttr ".itx" 3;\nconnectAttr "c.omat" "a.opm";\n'
        wires = 'createNode transform -n "ctl";\nconnectAttr "ctl.msg" "c.owner";\nconnectAttr "ctl.tx" "c.how";\n'
        scene = MaTextScene(MaText.parse((HEAD + CUBE.format("a") + made + wires).encode()))
        self.assertEqual([(node.name, plug) for node, plug in MaStill(scene).fold()], [("a", "offsetParentMatrix")])

    def test_a_number_past_all_bounds_stays_wired(self):
        """Regression, fixed 2026-12-29: one a switch cannot hold failed the whole file."""
        body = CUBE.format("a") + CUBE.format("b") + 'createNode multDoubleLinear -n "md";\n\tsetAttr ".i1" 1e200;\n\tsetAttr ".i2" 1e200;\n'
        reading = self.read(body + 'connectAttr "md.o" "a.ro";\nconnectAttr "md.o" "a.tx";\n' + feeds(2.0, "b.tx"))
        a, b = (reading.text.find(name)[0] for name in "ab")
        self.assertEqual((sorted(a.sources), sorted(b.sources)), (["rotateOrder", "translateX"], []))

    def test_under_layers_it_is_the_number_they_play_over(self):
        body = CUBE.format("a") + KEYS.format("k") + 'createNode animLayer -s -n "BaseAnimation";\n\tsetAttr ".ovrd" yes;\ncreateNode animLayer -n "over" -p "BaseAnimation";\n'
        body = body.replace(' -p "BaseAnimation"', "").replace("createNode animLayer -s", "createNode animLayer")
        body += 'createNode animBlendNodeAdditiveDL -n "mix";\nconnectAttr "BaseAnimation.csol" "over.sslo";\nconnectAttr "BaseAnimation.fgwt" "over.pwt";\nconnectAttr "a.tx" "over.dsm" -na;\nconnectAttr "over.bgwt" "mix.wa";\nconnectAttr "over.fgwt" "mix.wb";\nconnectAttr "k.o" "mix.ib";\nconnectAttr "mix.o" "a.tx";\n'
        plain = self.told(self.read(body + 'setAttr "mix.ia" 2.5;\n'))
        self.assertEqual(self.told(self.read(body + feeds(2.5, "mix.ia"))), plain)

    def test_a_network_however_deep_is_read(self):
        deep = 5000
        body = CUBE.format("a") + "".join(f'createNode addDoubleLinear -n "n{k}";\n\tsetAttr ".i2" 1;\n' for k in range(deep))
        body += "".join(f'connectAttr "n{k}.o" "n{k + 1}.i1";\n' for k in range(deep - 1)) + f'connectAttr "n{deep - 1}.o" "a.tx";\n'
        scene = MaTextScene(MaText.parse((HEAD + body).encode()))
        MaStill(scene).fold()
        self.assertEqual((scene.source(scene.named("a")[0], "translateX"), scene.get(scene.named("a")[0], "translateX")), (None, float(deep)))


class TestConversionsThatFeedThemselves(_Case):
    """Two conversions wired in a ring give nothing. Bug: each walk past the conversions on a wire went round for ever.
    Fixed: 2026-12-31"""

    RING = (
        'createNode transform -n "a";\ncreateNode unitConversion -n "one";\ncreateNode unitConversion -n "two";\n'
        'connectAttr "one.o" "two.i";\nconnectAttr "two.o" "one.i";\nconnectAttr "one.o" "a.tx";\n'
    )

    def setUp(self):
        super().setUp()
        asked, source = [], MaEval.source

        def once(values, node, plug):
            asked.append(plug)
            if len(asked) > 5000:
                raise AssertionError("it goes round for ever")
            return source(values, node, plug)

        held = mock.patch.object(MaEval, "source", once)
        held.start()
        self.addCleanup(held.stop)

    def test_the_file_is_read(self):
        reading = self.read(self.RING)
        a = reading.text.find("a")[0]
        self.assertEqual((reading.values.driver(a, "translateX"), reading.values.number(a, "translateX")), (None, 0.0))
        self.assertEqual((list(reading.nodes.curves().values()), reading.unread()), ([], []))

    def test_what_gives_a_wire_is_told_past_them(self):
        text = MaText.parse((HEAD + self.RING + 'createNode transform -n "b";\ncreateNode unitConversion -n "three";\n\tsetAttr ".cf" 3;\ncreateNode unitConversion -n "four";\n\tsetAttr ".cf" 5;\nconnectAttr "a.ty" "three.i";\nconnectAttr "three.o" "four.i";\nconnectAttr "four.o" "b.tx";\n').encode())
        values, (a, b, one, three, four) = MaEval(text), (text.find(name)[0] for name in ("a", "b", "one", "three", "four"))
        self.assertEqual(values.driver(b, "translateX"), (a, "translateY", 15.0))
        passed = []
        self.assertEqual((values.given_by((four, "output"), passed=passed), passed), ((a, "translateY"), [four, three]))
        self.assertEqual((values.given_by((one, "output")), values.given_by((a, "translateY")), values.given_by(None)), (None, (a, "translateY"), None))
        self.assertFalse(values.layers._is_given((one, "output")))
        self.assertTrue(values.layers._is_given((four, "output")))
        self.assertEqual(MaTextScene(text, values).pairs(one, "output", text.find("two")[0], "input"), [("output", "input")])

    def test_a_material_s_link_says_the_nearest(self):
        text = MaText.parse((HEAD + self.RING + 'createNode lambert -n "mat";\nconnectAttr "one.o" "mat.dc";\n').encode())
        (link,) = MaMaterials(MaTextScene(text), "")._links(text.find("mat")[0])
        self.assertEqual((link["source"], link["input"]), ("one", "diffuse"))


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""What each of several curves of one node holds of its own (``ma_several_curves``): on the first of them for
an application with one object for them all, and each its own again. The fixture is a scene Maya 2025 wrote."""

import gzip
import json
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_eval import MaEval

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class SeveralCurvesTest(unittest.TestCase):
    #: The curves of each node, the first drawn first.
    CURVES = {"hand": ["handShape", "handBoxShape", "handCrossShape"], "calm": ["calmShape", "calmShape1"], "arm": ["armRingShape", "armLineShape"]}

    def load(self, name="ma_several_curves"):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            return ptk.MaText.parse(fh.read())

    def told(self, scene, curves=CURVES):
        """``{a curve: what the file says of it but its points, what sets it, and what it sets}``."""
        names = {uid: node.name for uid, node in scene.nodes.items()}
        out = {}
        for shape in (scene.find(name)[0] for name in sum(curves.values(), [])):
            said = {plug: value for plug, value in shape.values.items() if plug != "cached" and not (plug == "visibility" and value is True)}
            ends = sorted((plug, names[uid], into) for plug, held in shape.outs.items() for uid, into in held)
            out[shape.name] = ({attr: (row[1], row[4], *row[5:]) for attr, row in shape.added.items()}, said, sorted((plug, names[uid], end) for plug, (uid, end) in shape.sources.items()), ends)
        return out

    def test_what_each_holds_rides_the_first_and_is_its_own_again(self):
        """Bug, fixed 2026-12-30: whatever a person gave the second curve of a control was lost, and what
        read it was baked; which of them shows was too, and so was the color of each but the first."""
        scene = self.load()
        was = self.told(scene)
        several = ptk.MaSeveralCurves(scene, MaEval(scene))
        several.fold()
        first = scene.find("handShape")[0]
        given = {"visibility", *(f"handBoxShape_{name}" for name in ("reach", "grip", "leads", "mode", "tint", "says", "overrideColor", "visibility")), "handCrossShape_visibility", "handShape_visibility", "curveNames"}
        self.assertLessEqual(given - {"visibility"}, set(first.added))
        self.assertNotIn("handCrossShape_overrideColor", first.added)  # as the first has it
        self.assertEqual(scene.find("calmShape")[0].added, {})
        self.assertEqual(several.switched, {"hand": ["handShape.visibility", "handBoxShape.visibility", "handCrossShape.visibility"], "arm": ["armLineShape.visibility"]})
        for name in ("handShape1", "handShape2", "calmShape1"):  # as each comes home: a number of the first, and none of what is the first's
            at = {"handShape1": "handBoxShape", "handShape2": "handCrossShape"}.get(name, name)
            scene.rename(scene.find(at)[0], name)
        ptk.MaSeveralCurves(scene, MaEval(scene)).part()
        self.assertEqual({name: said for name, said in self.told(scene).items()}, was)

    def test_a_reading_plays_each_and_tells_what_is_shown_apart(self):
        with gzip.open(os.path.join(FIXTURES, "ma_several_curves.json.gz"), "rt") as fh:
            truth = json.load(fh)
        with tempfile.TemporaryDirectory() as home:
            path = self.load().write(os.path.join(home, "s.ma"))
            reading = ptk.MaReading(path)
        said = [line for line in reading.unread() if "curves" in line]
        self.assertEqual(said, [
            "2 objects (hand, arm) show all their curves at all times: what shows each alone is a property of theirs here, and plays in Maya "
            "(armLineShape.visibility, handBoxShape.visibility, handCrossShape.visibility, handShape.visibility).",
        ])  # fmt: skip
        truth.pop("moved")
        for frame, rows in truth.items():
            reading.values.go(float(frame))
            for name in (name for name in rows if name.startswith("sees_")):
                self.assertAlmostEqual(reading.values.world(reading.text.find(name)[0])[13], rows[name][13], 5, f"{name} at {frame}")
        graph = reading.rig()["graph"]
        self.assertEqual([record for record in graph["records"] if record["op"] == "opaque"], [])

    def test_a_name_another_attribute_has_is_never_taken(self):
        """Bug, fixed 2026-12-30: what a second curve held took the place of an attribute of the first where the two
        names spell alike (``main.ik_visibility`` that shows the curve ``ik``: wired to itself, its keys gone), or of
        another curve's; the names Maya itself gives came back in another order, a person's nice name was lost."""
        curves = {"fk": ["main", "ik"], "hand": ["handShape", "handBox", "handBox_b"], "swap": ["swapShape", "swapShape2", "swapShape1"], "nice": ["niceShape", "niceBox"], "deep": ["deepShape", "deepBox"]}
        scene = self.load("ma_curve_names")
        was = self.told(scene, curves)
        with gzip.open(os.path.join(FIXTURES, "ma_curve_names.json.gz"), "rt") as fh:
            truth = json.load(fh)
        ptk.MaSeveralCurves(scene, MaEval(scene)).fold()
        values = MaEval(scene)
        for frame, rows in truth.items():
            values.go(float(frame))
            for name in (name for name in rows if name.startswith("see")):
                self.assertAlmostEqual(values.world(scene.find(name)[0])[13], rows[name][13], 5, f"{name} at {frame}")
        home = {scene.find(name)[0]: f"{above}Shape{at}" for above, names in curves.items() for at, name in enumerate(names) if at}
        for shape in home:
            scene.rename(shape, f"{shape.name}_")
        for shape, name in home.items():  # each as an application without them names what it sends home
            scene.rename(shape, name)
        ptk.MaSeveralCurves(scene, MaEval(scene)).part()
        self.assertEqual(self.told(scene, curves), was)

    def test_one_that_several_nodes_draw_is_one_again_where_it_is_as_it_was(self):
        """Bug, fixed 2026-12-30: a curve several controls draw beside their own (a rig's settings) was three
        without what it was given. One a hand bent since is its control's own."""
        for bent in (False, True):
            scene = self.load("ma_shared_settings")
            several = ptk.MaSeveralCurves(scene, MaEval(scene))
            several.fold()
            controls = [scene.find(name)[0] for name in ("cA", "cB", "cC")]
            firsts = [scene.nodes[node.children[0]] for node in controls]
            self.assertEqual([MaEval(scene).get(first, "curveNames") for first in firsts], ["cAShape settings", "cBShape cA|settings", "cCShape cA|settings"])
            self.assertEqual(["settings_ikfk" in first.added for first in firsts], [True, False, False])
            self.assertEqual(["settings_overrideColor" in first.added for first in firsts], [True, True, True])
            scene.drop(scene.find("cA|settings")[0].id)
            for node in controls:  # as each comes home: a curve of its own
                line = [(0, 1, 0), (1, 1, 2.0 if bent and node.name == "cC" else 0.0)]
                scene.put(scene.make("nurbsCurve", f"{node.name}Shape1", node), "cc", *ptk.MaCurveShape.even(1, line).words(), kind="nurbsCurve")
            ptk.MaSeveralCurves(scene, MaEval(scene)).part()
            drawn = [[scene.nodes[uid].name for uid in node.children] for node in controls]
            self.assertEqual(drawn, [["cAShape", "settings"], ["cBShape", "settings"], ["cCShape", "settings"]])
            settings = scene.find("cA|settings")[0]
            self.assertEqual([scene.nodes[uid].name for uid in settings.parents], ["cA", "cB"] if bent else ["cA", "cB", "cC"])
            self.assertEqual((set(settings.added), settings.values["overrideColor"]), ({"ikfk"}, 13.0))
            values = MaEval(scene)
            values.go(10.0)
            self.assertAlmostEqual(values.world(scene.find("see")[0])[13], 5.0, 5)

    def test_more_curves_or_fewer_than_were_there(self):
        """A curve drawn since comes last, set as the first is; what was said of one taken out stays."""
        scene = self.load()
        ptk.MaSeveralCurves(scene, MaEval(scene)).fold()
        hand = scene.find("hand")[0]
        late = scene.make("nurbsCurve", "lateShape", hand)
        scene.put(late, "cc", *ptk.MaCurveShape.even(1, [(0, 0, 0), (1, 0, 0)]).words(), kind="nurbsCurve")
        ptk.MaSeveralCurves(scene, MaEval(scene)).part()
        self.assertEqual((late.name, late.added, late.values["overrideColor"]), ("lateShape", {}, 17.0))
        self.assertIn("reach", scene.find("handBoxShape")[0].added)
        scene = self.load()
        ptk.MaSeveralCurves(scene, MaEval(scene)).fold()
        scene.drop(scene.find("handBoxShape")[0].id)
        ptk.MaSeveralCurves(scene, MaEval(scene)).part()
        first = scene.find("handShape")[0]
        self.assertIn("handBoxShape_reach", first.added)
        self.assertNotIn("curveNames", first.added)


if __name__ == "__main__":
    unittest.main()

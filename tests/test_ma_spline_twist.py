# coding=utf-8
"""How a spline IK's handle turns its joints along their chain, read, played and built.

The fixture is a scene Maya wrote (``fixtures/ma_spline_twist.ma.gz``) and where Maya put each
joint and handle at seven frames (``.json.gz``): a roll and a Total twist that are keyed, a
Start/End that stands still, is keyed or is set by a dial, and a Ramp of each interpolation, its
multiplier too. One ramp (``rtypeu``) runs along U, which is not worked out."""

import gzip
import json
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_spline_twist")


class SplineTwistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(FIXTURE + ".ma.gz", "rb") as held:
            cls.text = ptk.MaText.parse(held.read())
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as held:
            cls.truth = {float(frame): nodes for frame, nodes in json.load(held).items()}
        graph = MaRigReading(ptk.MaTextScene(cls.text)).graph()
        cls.twists = {r["target"]["chain"][0].split("/")[1]: r["params"]["twist"] for r in graph["records"] if r["op"] == "spline_ik"}

    def test_each_joint_and_handle_is_turned_as_maya_turns_it(self):
        values, off = ptk.MaEval(self.text), {}
        for frame, nodes in self.truth.items():
            values.go(frame)
            for name, matrix in nodes.items():
                far = ptk.RigVerify.worst(abs(a - b) for a, b in zip(values.world(self.text.find(name)[0]), matrix))
                off[name] = max(off.get(name, 0.0), far)
        self.assertGreater(len(off), 80)
        self.assertEqual({name.split("_")[0] for name, far in off.items() if far > 1e-5}, {"rtypeu"})
        self.assertEqual(ptk.MaUnread(self.text, values).rolled(), {"rtypeu_ik": "a ramp"}, "and it is named")

    def test_a_handle_that_goes_with_its_rig_is_not_worked_out(self):
        """Bug/Fixed 2026-12-27: where a spline's handle stands was sampled on every frame, its
        whole chain with it, for a handle the landing then removed: its solve is a constraint."""
        with tempfile.TemporaryDirectory(prefix="spline_twist_") as folder, gzip.open(FIXTURE + ".ma.gz", "rb") as held:
            path = os.path.join(folder, "chains.ma")
            with open(path, "wb") as out:
                out.write(held.read())
            reading, raw = ptk.MaReading(path), ptk.MaReading(path)
        _rig, machinery = reading.apparatus("rig")
        (uid,) = [uid for uid, held in reading.nodes.nodes.items() if held.node.name == "ends_ik"]
        self.assertIn(reading.nodes.nodes[uid].path, machinery)
        self.assertFalse(reading.nodes.curves().get(uid, {}).get("translate"))
        raw.apparatus("raw")  # which keeps it, keyed
        (uid,) = [uid for uid, held in raw.nodes.nodes.items() if held.node.name == "ends_ik"]
        self.assertTrue(raw.nodes.curves()[uid]["translate"])

    def test_a_twist_says_what_sets_it(self):
        """2026-12-22: a keyed one was read as the number it had when the file was saved."""
        plug = lambda name: {"plug": name}  # noqa: E731
        want = {
            "rolled": {"distribution": "linear", "roll": plug("/rolled/rolled_ik.roll"), "end": plug("/rolled/rolled_ik.twist")},
            "total": {"distribution": "linear", "end": plug("/total/total_ik.twist")},
            "ended": {"distribution": "linear", "start": 0.0, "end": 75.0},
            "ends": {"distribution": "start_end", "start": 20.0, "end": 90.0},
            "endk": {"distribution": "start_end", "start": plug("/endk/endk_ik.dTwistStart"), "end": plug("/endk/endk_ik.dTwistEnd")},
            "endd": {"distribution": "start_end", "start": plug("/dial.a"), "end": plug("/dial.b")},
            "ramped": {"distribution": "ramp", "scale": 80.0},
            "rampk": {"distribution": "ramp", "scale": plug("/rampk/rampk_ik.dTwistRampMult")},
            "rampd": {"distribution": "ramp", "scale": plug("/dial.b")},
            "rtypeu": {"distribution": "texture"},
        }
        said = {name: {key: self.twists[name].get(key) for key in params} for name, params in want.items()}
        self.assertEqual(said, want)
        self.assertEqual(self.twists["ramped"]["turns"][0], 0.0, "the first joint takes none")

    def test_a_pairs_parts_keep_their_own_keys(self):
        nodes = ptk.MaNodes(ptk.MaEval(self.text), [self.text.nodes[uid] for uid in self.text.roots], span=(1.0, 24.0))
        (uid,) = [uid for uid, held in nodes.nodes.items() if held.node.name == "endk_ik"]
        self.assertEqual(set(nodes.curves()[uid]) & {"dTwistStart", "dTwistEnd"}, {"dTwistStart", "dTwistEnd"})


class RampTest(unittest.TestCase):
    STOPS = [(0.2, 0.0), (0.8, 1.0)]

    def test_it_holds_its_ends_and_eases_between(self):
        for ease, middle in {0: 0.0, 1: 0.5, 2: 0.25, 3: 0.75, 4: 0.5}.items():
            ramp = ptk.MaRamp(self.STOPS, ease)
            self.assertEqual([round(ramp.at(at), 6) for at in (0.0, 0.5, 1.0)], [0.0, middle, 1.0], ease)
        self.assertGreater(ptk.MaRamp(self.STOPS, 5).at(0.5), 0.7)
        self.assertLess(ptk.MaRamp(self.STOPS, 6).at(0.5), 0.3)

    def test_each_joint_but_the_first_takes_its_share(self):
        self.assertEqual([round(v, 6) for v in ptk.MaRamp([(0.0, 0.0), (1.0, 1.0)]).turns(3)], [0.0, 0.5, 1.0])
        self.assertEqual([round(v, 6) for v in ptk.MaRamp([(0.0, 0.0), (1.0, 1.0)], inverted=True).turns(3)], [0.0, 0.5, 0.0])
        self.assertEqual(ptk.MaRamp([(0.0, 1.0)]).turns(1), [0.0])

    def test_one_that_is_disturbed_or_set_is_not_worked_out(self):
        text = ptk.MaText.new()
        plain, wavy = (text.make("ramp", name, None, 'setAttr ".cel[0].ep" 0', 'setAttr ".cel[0].ec" -type "float3" 1 1 1') for name in ("plain", "wavy"))
        text.put(wavy, "vWave", 0.2)
        values = ptk.MaEval(text)
        self.assertAlmostEqual(ptk.MaRamp.of(values, plain).at(0.5), 1.0)
        self.assertIsNone(ptk.MaRamp.of(values, wavy))


if __name__ == "__main__":
    unittest.main()

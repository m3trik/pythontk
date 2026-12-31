# !/usr/bin/python
# coding=utf-8
"""Turns keyed as quaternions (``MaTurns``, ``TurnFit``): Maya's own quaternion curves played as
Maya plays them, and a turn another app keys by a quaternion's four numbers, or by an axis and an
angle, keyed in a ``.ma`` at a person's keys. The scene is one Maya 2025 wrote, with what it plays
(``fixtures/ma_quaternion_curves.ma.gz`` and ``.json.gz``: each node's angles and its axes)."""

import gzip
import json
import math
import unittest
from pathlib import Path

import numpy as np
from pythontk import KeyCurve, MaEval, MaLanding, MaNodes, MaText, TurnFit
from pythontk.math_utils.key_curve import CurveKey

HERE = Path(__file__).parent / "fixtures"
QUARTERS = np.arange(1.0, 24.01, 0.25)


def turn(axis, angle):
    """A quaternion (x, y, z, w)."""
    axis = np.asarray(axis, "f8") / np.linalg.norm(axis)
    return (*(axis * math.sin(angle / 2.0)), math.cos(angle / 2.0))


#: A turn of a person's: five keys, each about an axis of its own.
KEYS = {1.0: (0.0, 0.0, 0.0, 1.0), 7.0: turn((0.3, 1, 0.5), 0.6), 13.0: turn((0, 0, 1), -0.6), 19.0: turn((1, 0, 0), 0.9), 24.0: turn((0, 1, 0), -0.8)}


def keyed(rows, kind="bezier"):
    """A curve a number of *rows* (``{frame: numbers}``), eased as Blender eases one."""
    times, out = list(rows), []
    for values in zip(*rows.values()):
        slopes = [0.0] * len(times)
        for i in range(1, len(times) - 1):
            back, ahead = ((values[b] - values[a]) / (times[b] - times[a]) for a, b in ((i - 1, i), (i, i + 1)))
            slopes[i] = (back + ahead) / 2.0 if back * ahead > 0.0 else 0.0
        out.append(KeyCurve([CurveKey(t, v, (-1.0, -s), (1.0, s), kind) for t, v, s in zip(times, values, slopes)], weighted=False))
    return out


def quaternion(rows=None, kind="bezier"):
    """W, X, Y and Z of *rows*."""
    return keyed({time: (w, x, y, z) for time, (x, y, z, w) in (rows or KEYS).items()}, kind)


def apart(a, b):
    return round(float(TurnFit.apart(a, b).max()), 4)


def of_angles(curves, at, order=0):
    return TurnFit.of_angles(np.radians(np.stack([curve.values_at(at) for curve in curves], -1)), order)


def theirs(curve):
    """The frames of the keys a person set."""
    return [round(key.time, 6) for key in curve.keys if not key.generated]


def angles_of(values, name):
    """The curves of the node called *name*, in degrees on frames."""
    return [values.key_curve(values.scene.find(f"{name}_rotate{axis}")[0], 24.0).with_values_mapped(math.degrees(1.0)) for axis in "XYZ"]


class TestReading(unittest.TestCase):
    """Bug, fixed 2026-12-24: a curve's ``rotationInterpolation`` was read nowhere: each angle
    played by itself, up to 46 degrees off."""

    @classmethod
    def setUpClass(cls):
        cls.text = MaText.parse(gzip.decompress((HERE / "ma_quaternion_curves.ma.gz").read_bytes()))
        cls.truth = json.loads(gzip.decompress((HERE / "ma_quaternion_curves.json.gz").read_bytes()))
        cls.values = MaEval(cls.text)

    def test_each_node_turns_as_maya_turns_it(self):
        """Slerp, squad, tangent dependent, each past its ends, on a node of another order, on a
        joint, under a constraint, and where the three were not keyed alike."""
        off = {}
        for frame, said in self.truth.items():
            self.values.go(float(frame))
            for name, (angles, axes) in said.items():
                node = self.text.find(name)[0]
                has = [self.values.number(node, f"rotate{axis}") / self.values.unit(node, f"rotate{axis}") for axis in "XYZ"]
                world = np.reshape(self.values.world(node), (4, 4))[:3, :3].ravel()
                by = max(float(np.abs(np.subtract(has, angles)).max()), math.degrees(float(np.abs(world - axes).max())))
                if by > 1e-3:
                    off[name] = max(off.get(name, 0.0), round(by, 4))
        self.assertEqual(off, {})

    def test_one_lands_as_a_quaternion_where_its_angles_say_nothing(self):
        """Not on a node of another order, whose keys Maya reads as XYZ all the same, nor where a
        rig reads one angle alone, nor where the three are not of one mode."""
        self.values.stands_at = 1.0
        self.values.go(1.0)
        nodes = MaNodes(self.values, [node for node in self.text.nodes.values() if not node.parents and self.text.is_a(node, "transform")], (1, 48))
        lands = {held.node.name for uid, held in nodes.nodes.items() if nodes.turn_mode(uid) == MaNodes.QUATERNION}
        self.assertEqual(lands, {"slerp", "squad", "tangent", "cycled", "swung", "uneven", "hip", "held"})
        self.assertEqual({nodes.turn_mode(uid) for uid in nodes.nodes} - {MaNodes.QUATERNION}, {None})

    def test_a_curve_with_no_keys_plays_nothing_beside_the_others_turn(self):
        """Measured in Maya 2025: the two others play as if it stood at 0. Bug, fixed 2026-12-25: it
        took a part of the turn, and stopped the import where the turn goes by Z's tangents."""
        for how, blank, at_4, at_14 in ((3, "Z", (21.84, 15.39, 0.0), (70.63, 51.95, 0.0)), (4, "Z", (22.93, 16.45, 0.0), (58.72, 45.26, 0.0)), (5, "X", (0.0, 16.76, 9.53), (0.0, 51.51, 33.5))):
            said = ["//Maya ASCII 2025 scene", "currentUnit -l centimeter -a degree -t film;", 'createNode transform -n "t";']
            for axis, end in (("X", 90), ("Y", 60), ("Z", 40)):
                said += [f'createNode animCurveTA -n "c{axis}";', '\tsetAttr ".tan" 18;', f'\tsetAttr ".roti" {how};']
                said += [] if axis == blank else [f'\tsetAttr -s 3 ".ktv[0:2]"  1 0 11 {end} 21 10;']
            values = MaEval(MaText.parse(("\n".join([*said, *(f'connectAttr "c{axis}.o" "t.r{axis.lower()}";' for axis in "XYZ")]) + "\n").encode()))
            node = values.scene.find("t")[0]
            for frame, wanted in ((4.0, at_4), (14.0, at_14)):
                values.go(frame)
                has = [math.degrees(values.number(node, f"rotate{axis}")) for axis in "XYZ"]
                self.assertLess(max(abs(a - b) for a, b in zip(has, wanted)), 0.01, (how, blank, frame, has))
            self.assertFalse(values.plays_quaternion(node))

    def test_an_angle_read_alone_is_a_curve_with_the_persons_keys(self):
        curve = angles_of(self.values, "read")[0]
        self.assertEqual(theirs(curve), [1.0, 5.0, 20.0, 26.0, 48.0])
        frames = [float(frame) for frame in self.truth if 1.0 <= float(frame) <= 48.0]
        said = [self.truth[f"{frame:g}"]["read"][0][0] for frame in frames]
        self.assertLess(float(np.abs(curve.values_at(frames) - said).max()), 0.02)


class TestFit(unittest.TestCase):
    def test_angles_play_four_numbers_at_the_persons_keys(self):
        for order in range(6):
            for kind in ("bezier", "linear", "step"):
                turns = TurnFit.reads(quaternion(kind=kind))
                made = TurnFit(turns, TurnFit.keys_of(quaternion(kind=kind)), order=order).angles()
                self.assertLessEqual(apart(of_angles(made, QUARTERS, order), turns(QUARTERS)), 0.0101, (order, kind))
                self.assertEqual({tuple(theirs(curve)) for curve in made}, {tuple(KEYS)}, (order, kind))

    def test_four_numbers_come_back_on_the_same_keys(self):
        """There and back, twice: as many keys each time, none a tool's."""
        now = quaternion()
        turns = TurnFit.reads(now)
        for lap in range(2):
            told = TurnFit(TurnFit.reads(now), TurnFit.keys_of(now)).angles()
            self.assertGreater(len(told[0].keys), len(KEYS))
            now = TurnFit(lambda at, told=told: of_angles(told, at), TurnFit.keys_of(told), 2 * TurnFit.NEAR).quaternion()
            self.assertEqual([[key.time for key in curve.keys] for curve in now], [list(KEYS)] * 4, lap)
            self.assertLess(apart(TurnFit.reads(now)(QUARTERS), turns(QUARTERS)), 0.01, lap)

    def test_an_axis_and_an_angle_come_back_on_the_same_keys(self):
        """The turn passes through none, where any axis is as good."""
        rows = {1.0: (-0.4, 0.6, 0.0, 0.8), 12.0: (1.5, 0.0, 0.6, 0.8), 24.0: (1.0, 0.8, 0.6, 0.0)}
        turns = TurnFit.reads(keyed(rows), axis_angle=True)
        told = TurnFit(turns, TurnFit.keys_of(keyed(rows))).angles()
        now = TurnFit(lambda at: of_angles(told, at), TurnFit.keys_of(told), 2 * TurnFit.NEAR).axis_angle()
        self.assertEqual([theirs(curve) for curve in now], [list(rows)] * 4)
        self.assertLess(apart(TurnFit.reads(now, axis_angle=True)(QUARTERS), turns(QUARTERS)), 0.03)

    def test_mayas_own_curves_only_where_they_play_it(self):
        """Blender's straight line between two quaternions is not Maya's sweep: alike within a
        hundredth of a degree up to about twenty degrees a key, and seven apart at 170."""
        small = {time: TurnFit.one_long([(x * 0.2, y * 0.2, z * 0.2, w)])[0] for time, (x, y, z, w) in KEYS.items()}
        for rows, kind, way in ((small, "linear", 4), (KEYS, "step", 3), (KEYS, "linear", None), (KEYS, "bezier", None)):
            curves = quaternion(rows, kind)
            own = TurnFit(TurnFit.reads(curves), TurnFit.keys_of(curves)).own()
            self.assertEqual(own and own[0], way, kind)

    def test_told_angles_are_mayas_own_curves_again(self):
        """Three angles that take a tool's keys between a person's, as another app holds them,
        are the three curves they were; three a person keyed are left as they are."""
        values = MaEval(MaText.parse(gzip.decompress((HERE / "ma_quaternion_curves.ma.gz").read_bytes())))
        for name, way in (("slerp_order", 4), ("squad_order", 5), ("read", 4)):
            curves = angles_of(values, name)
            self.assertTrue(any(key.generated for key in curves[0].keys), name)
            own = TurnFit.told(curves, alone=True)
            self.assertEqual(own and (own[0], [theirs(curve) for curve in own[1]]), (way, [[1.0, 5.0, 20.0, 26.0, 48.0]] * 3), name)
        self.assertIsNone(TurnFit.told(angles_of(values, "plain")))
        self.assertIsNone(TurnFit.told(TurnFit(TurnFit.reads(quaternion()), TurnFit.keys_of(quaternion())).angles()))


class TestWriting(unittest.TestCase):
    """Bug, fixed 2026-12-24: a turn keyed by a quaternion was keyed in a ``.ma`` at frames of the
    writer's own, up to half a degree off between them; one by an axis and an angle, at each."""

    def landed(self, family, curves, kind="transform", said=""):
        """``(what the scene read again plays, its node)``, *curves* stated of a node the file
        plays them on a frame at a time, as a writer has it: no angle that stays."""
        scene = MaText.new()
        node = scene.make(kind, "ball", None, *said)
        turns, frames = TurnFit.reads(curves, axis_angle=family == "axisAngle"), np.arange(1.0, 25.0)
        rows = np.degrees(np.unwrap([TurnFit(turns, [(1.0, "linear")])._spelled(turns(frames))], axis=1, period=360.0)[0] * math.radians(1.0))
        for at, axis in enumerate("XYZ"):
            if np.ptp(rows[:, at]) < 1e-3:
                continue
            curve = scene.make("animCurveTA", f"ball_rotate{axis}")
            scene.run(curve, "ktv[]", [str(v) for pair in zip(frames, rows[:, at]) for v in pair], 2)
            scene.wire(curve, "o", node, f"rotate{axis}")
        MaLanding(scene, {"ball": [node]}).land(keys={"ball": {f"{family}{x}": curve.to_dict() for x, curve in zip("WXYZ", curves)}})
        values = MaEval(MaText.parse("".join(scene.stated()).encode()))
        return values, values.scene.find("ball")[0]

    def test_a_person_finds_their_own_keys(self):
        """And a tool's marked, a breakdown whose tick is drawn apart: a reader leaves it out."""
        for family, curves in (("quaternion", quaternion()), ("axisAngle", keyed({1.0: (0.2, 0.6, 0.0, 0.8), 12.0: (1.5, 0.0, 0.6, 0.8), 24.0: (1.0, 0.8, 0.6, 0.0)}))):
            values, _node = self.landed(family, curves)
            made, turns = angles_of(values, "ball"), TurnFit.reads(curves, axis_angle=family == "axisAngle")
            for curve in made:
                self.assertEqual(theirs(curve), curves[0].times(), family)
                self.assertLess(len(curve.keys), 14, family)  # and as few more as that takes
            self.assertLess(apart(of_angles(made, QUARTERS), turns(QUARTERS)), 0.02, family)
            said = values.scene.find("ball_rotateX")[0].text
            self.assertEqual({plug for plug in ("keyBreakdown", "keyTickDrawSpecial") if values.run(values.scene.find("ball_rotateX")[0], plug, 1)}, {"keyBreakdown", "keyTickDrawSpecial"}, said)

    def test_a_hold_and_a_small_turn_are_mayas_own(self):
        small = {time: TurnFit.one_long([(x * 0.2, y * 0.2, z * 0.2, w)])[0] for time, (x, y, z, w) in KEYS.items()}
        for curves, way in ((quaternion(small, "linear"), 4), (quaternion(kind="step"), 3), (quaternion(), 0)):
            values, node = self.landed("quaternion", curves)
            said = {values.scene.find(f"ball_rotate{axis}")[0].values.get("rotationInterpolation", 0) for axis in "XYZ"}
            self.assertEqual(said, {way})
            self.assertEqual(values.plays_quaternion(node), bool(way))

    def test_an_angle_the_four_numbers_leave_alone_takes_no_curve(self):
        """Bug, fixed 2026-12-31: a turn about one axis, keyed as a quaternion of which two numbers stay, came home as
        a flat curve on each of the other two angles too, off zero by what single precision leaves."""
        rows = {at: (1e-7, -1e-8, math.sin(turn / 2.0), math.cos(turn / 2.0)) for at, turn in ((1.0, 0.0), (12.0, 0.4), (24.0, 0.9))}
        for kind in ("bezier", "linear", "step"):  # Maya's own curves play the last two, and take all three angles
            w, x, y, z = quaternion(rows, kind)
            values, node = self.landed("quaternion", (w, *(KeyCurve(curve.keys[:1]) for curve in (x, y)), z))
            self.assertEqual([axis for axis in "XYZ" if values.source(node, f"rotate{axis}")], ["Z"], kind)
            self.assertFalse(values.plays_quaternion(node), kind)
            made = values.key_curve(values.keyed(node, "rotateZ"), 24.0).with_values_mapped(math.degrees(1.0))
            self.assertEqual(theirs(made), [1.0, 12.0, 24.0], kind)
            still = KeyCurve([CurveKey(1.0, 0.0)])
            self.assertLess(apart(of_angles((still, still, made), QUARTERS), TurnFit.reads(quaternion(rows, kind))(QUARTERS)), 0.02, kind)
        values, node = self.landed("quaternion", quaternion(rows, "step"))  # each keyed on all four: as Maya had it
        self.assertTrue(values.plays_quaternion(node))
        self.assertTrue(all(values.source(node, f"rotate{axis}") for axis in "XYZ"))

    def test_a_limited_angle_keeps_a_curve_of_its_own(self):
        """A limit holds one angle back: no curve that plays the three together says it."""
        small = {time: TurnFit.one_long([(x * 0.2, y * 0.2, z * 0.2, w)])[0] for time, (x, y, z, w) in KEYS.items()}
        values, node = self.landed("quaternion", quaternion(small, "linear"), said=('setAttr ".mnrl" -type "double3" -45 -45 -3', 'setAttr ".mxrl" -type "double3" 45 45 3', 'setAttr ".mrze" yes', 'setAttr ".xrze" yes'))
        self.assertFalse(values.plays_quaternion(node))


if __name__ == "__main__":
    unittest.main()

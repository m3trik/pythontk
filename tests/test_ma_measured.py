# coding=utf-8
"""The math of Maya's nodes, as the evaluator works it out and the rig reader states it, held
to what Maya 2025 itself gave (``fixtures/ma_measured.json.gz``)."""

import functools
import gzip
import itertools
import json
import math
import os
import random
import unittest
from pathlib import Path
from types import SimpleNamespace

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_functions import MaFunctions
from pythontk.file_utils.ma_file.ma_math import MaCurve, MaMatrix
from pythontk.file_utils.ma_file.ma_quaternions import MaQuaternions
from pythontk.file_utils.ma_file.ma_text import MaNode
from pythontk.file_utils.ma_file.ma_turns import MaTurns

NEAR = 1e-6


def apart(a, b):
    return ptk.RigVerify.worst(abs(x - y) for x, y in zip(a, b))


class _Said(MaEval):
    """The evaluator over one node's plugs, said."""

    #: One to keep what is picked by.
    PARTS = MaNode(1, "parts", "decomposeMatrix")

    def __init__(self, plugs):
        self.plugs, self.picks = plugs, {}

    def get(self, node, plug):
        whole = [self.plugs.get(f"{plug}{axis}") for axis in "XYZ"]
        return tuple(whole) if None not in whole else self.plugs.get(plug)

    def indices(self, node, plug):
        return sorted({int(name[len(plug) + 1 :].split("]")[0]) for name in self.plugs if name.startswith(f"{plug}[")})


class TestMeasured(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(Path(__file__).parent / "fixtures" / "ma_measured.json.gz", "rt", encoding="utf-8") as held:
            cls.measured = json.load(held)

    def test_each_quaternion_node_gives_what_maya_s_does(self):
        """Every output, of quaternions of any length, in every order; two angles held still
        say the third in one term."""
        for row in self.measured["quaternions"]:
            kind, given, still = row["kind"], [v for one in row["of"] for v in one], ""
            if kind == "eulerToQuat":
                given = [math.radians(v) for v in given]
            if kind == "quatToEuler" and sum(v == 0 for v in given[:3]) == 2:
                still = "".join(axis for axis, v in zip("XYZ", given) if v == 0)
            values = dict(zip(MaQuaternions.reads(kind), given + ([row["at"]] if "at" in row else [])))
            for attr, gives in zip(MaQuaternions.outputs(kind), row["gives"]):
                with self.subTest(kind=kind, attr=attr, of=row["of"]):
                    got = ptk.RigExpr.value(MaQuaternions.given(kind, attr, row.get("order", 0), row.get("way", 0), still), values)
                    self.assertAlmostEqual(math.degrees(got) if kind == "quatToEuler" else got, gives, delta=1e-4)

    @staticmethod
    def given(kind, plugs):
        """What the evaluator gives of a node of type *kind* that holds *plugs*."""
        held = _Said(plugs)
        return getattr(held, f"_of_{kind}", held._of_function)(SimpleNamespace(type=kind))

    def test_each_math_node_gives_what_maya_s_does(self):
        """Past the limits Maya's own fields hold a number to (an arc's from -1 to 1), of a
        range turned over, a mirrored matrix, every order and setting."""
        kinds = set()
        for table in self.measured["functions"]:
            kinds.add(table["kind"])
            for given, gives in table["rows"]:
                plugs = {name: math.radians(v) if angle else v for name, v, angle in zip(table["in"], given, table["angles"])}
                got = self.given(table["kind"], plugs)
                for attr, want, angle in zip(table["out"], gives, table["told"]):
                    value = math.degrees(got[attr]) if angle else got[attr]
                    self.assertAlmostEqual(value, want, delta=2e-5 * max(1.0, abs(want)), msg=f"{table['kind']}.{attr} of {plugs}")
        self.assertGreaterEqual(kinds | {row[0] for row in self.measured["edges"]} | {"blendColors", "condition", "reverse", "addDoubleLinear", "multDoubleLinear", "floatMath", "blendWeighted"}, set(MaFunctions.KINDS))

    def test_each_matrix_node_gives_what_maya_s_does(self):
        """Bug: a ``blendMatrix``'s own spaces, its envelope past 1 and its switch were not read,
        and a ``parentMatrix`` was nothing at all. Fixed: 2026-12-23. Of a matrix with no size along an axis
        the turn was none, with an axis of nothing. Fixed: 2026-12-29"""
        for kind, plugs, gives in self.measured["matrices"]:
            (got,) = self.given(kind, plugs).values()
            self.assertLess(apart(got, gives), 2e-5, f"{kind} of { {name: v for name, v in plugs.items() if not isinstance(v, list)} }")

    def test_a_blend_of_mirrored_matrices_goes_the_way_maya_goes(self):
        """Bug, fixed 2026-12-29: a mirrored one was told by all three of its sizes, not by its z alone as
        by the nodes that take one apart: a blend of one with one that is not went wrong at any turn
        (``matrices`` holds those), and of two half a turn apart a third the other way round. What is
        left there is the last digit, of one mirrored or not."""
        off = 0
        for kind, plugs, gives in self.measured["half_apart"]:
            (got,) = self.given(kind, plugs).values()
            off += apart(got, gives) > 1e-4
        self.assertLessEqual(off, 22)

    def test_a_blend_reads_a_mirrored_world_the_way_maya_does(self):
        """Two half a turn apart under a group mirrored and sized unevenly, by a keyed weight:
        the last digit of an angle decides the side there, so the scene keeps the digits of the
        file the numbers were read from."""
        text = ptk.MaText.parse(self.MIRRORED_BLEND.encode())
        values = ptk.MaEval(text)
        for frame, along in (
            (1.0, (0.690929, 1.012132, 0.516251)),
            (2.0, (0.76019, -0.402212, -0.617792)),
            (4.0, (-0.87141, 0.173041, 0.482866)),
            (7.0, (-0.444392, 0.798572, 0.801926)),
            (10.0, (0.691758, -0.510807, -0.675455)),
        ):
            values.go(frame)
            self.assertLess(apart(values.world(text.find("held")[0])[:3], along), 2e-6, frame)

    MIRRORED_BLEND = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "over";
	setAttr ".r" -type "double3" 20 35 50;
	setAttr ".s" -type "double3" -2 1 1;
createNode transform -n "one" -p "over";
	setAttr ".r" -type "double3" 210.00000000000003 0 10;
	setAttr ".ro" 2;
createNode transform -n "two" -p "over";
	setAttr ".r" -type "double3" 210.00000000000003 0 190;
	setAttr ".ro" 2;
createNode transform -n "above";
	setAttr ".r" -type "double3" 0 0 90;
	setAttr ".s" -type "double3" -2 1 1;
createNode transform -n "held" -p "above";
	setAttr ".ro" 2;
createNode blendMatrix -n "blend";
createNode animCurveTU -n "weighs";
	setAttr ".tan" 2;
	setAttr ".wgt" no;
	setAttr -s 4 ".ktv[0:3]" 1 0 4 1.4 7 -0.4 10 0.5;
createNode decomposeMatrix -n "parts";
connectAttr "parts.or" "held.r";
connectAttr "one.wm" "blend.imat";
connectAttr "two.wm" "blend.tgt[0].tmat";
connectAttr "weighs.o" "blend.tgt[0].wgt";
connectAttr "blend.omat" "parts.imat";
connectAttr "held.ro" "parts.ro";
"""

    def test_a_math_node_with_no_answer_gives_what_a_file_opened_there_does(self):
        """Bug: a quotient by nothing was none (Maya's ``multiplyDivide`` gives a hundred
        thousand), and a ``setRange`` of no width its low end (it lets its value through).
        Fixed: 2026-12-23"""
        for kind, plugs, attr, want in self.measured["edges"]:
            with self.subTest(kind, **plugs):
                self.assertAlmostEqual(self.given(kind, plugs)[attr], want, delta=1e-6 * max(1.0, abs(want)))

    def test_a_decompose_tells_its_quaternion_in_maya_s_sign(self):
        """Bug: a turn past a third of a round came in the other of its two spellings about half
        the time, and a rig that read one number of it jumped. Fixed: 2026-12-22"""
        for matrix, gives in self.measured["signs"]:
            got = _Said({"inputMatrix": matrix})._of_decomposeMatrix(_Said.PARTS)
            self.assertLess(apart([got[f"outputQuat{axis}"] for axis in "XYZW"], gives), NEAR, matrix)

    #: A mirrored matrix's axes, and the size, shear, turn and quaternion Maya 2025 takes it into.
    MIRRORED = (
        ((-0.526541, -0.627507, -0.573576, -0.845945, 0.453744, 0.280166, -0.084451, -0.632733, 0.769751), (1, 1, -1), (0, 0, 0), (160, 35, -130), (0.44426, -0.829162, -0.275248, -0.198401)),
        ((-0.433013, -0.25, -0.866025, 1.910667, 0.702101, -0.465193, -0.68828, 0.840035, 0.332583), (1, 2, -1), (-0.3, 0.2, 0.5), (100, 120, 30), (0.225894, 0.636836, -0.557626, 0.482147)),
        ((0.526541, 0.627507, 0.573576, -0.687983, 0.641996, 0.452239, 0.919097, 0.797044, -1.192679), (1, 1, -1.5), (0.3, -0.2, 0.5), (20, -35, 50), (0.275248, -0.198401, 0.44426, 0.829162)),
        ((0.085832, -0.98106, 0.173648, -0.975105, -0.153899, 0.188375, 0.568725, 0.011599, 0.936172), (1, 1, -1), (0.1, -0.2, 0.4), (170, -10, -85), (0.726545, -0.676059, 0.005356, 0.122671)),
    )  # fmt: skip

    def test_a_decompose_tells_a_mirrored_matrix_by_its_z_alone(self):
        """Bug, fixed 2026-12-24: it was told by all three axes, a half turn off."""
        for axes, size, shear, turn, quaternion in self.MIRRORED:
            told = _Said({"inputMatrix": [*axes[0:3], 0.0, *axes[3:6], 0.0, *axes[6:9], 0.0, 0.0, 0.0, 0.0, 1.0], "inputRotateOrder": 0})._of_decomposeMatrix(_Said.PARTS)
            for name, over, want in (("Scale", "XYZ", size), ("Shear", "XYZ", shear), ("Rotate", "XYZ", [math.radians(v) for v in turn]), ("Quat", "XYZW", quaternion)):
                self.assertLess(apart([told[f"output{name}{axis}"] for axis in over], want), 1e-5, (name, axes))

    #: What a reader's words may call.
    WORDS = {"abs": abs, "min": min, "max": max, "cos": math.cos}

    def test_a_decompose_tells_its_turn_by_maya_s_pick(self):
        """A turn has two spellings in any order, and Maya's is the one the reader's words
        (``RigExpr.turn_picked``) and the evaluator each give."""
        for order, matrix, gives in self.measured["turns"]:
            told = _Said({"inputMatrix": matrix, "inputRotateOrder": order})._of_decomposeMatrix(_Said.PARTS)
            got = [math.degrees(told[f"outputRotate{axis}"]) for axis in "XYZ"]
            self.assertLess(apart(got, gives), 1e-4, (order, matrix))
            axes, angles = ptk.MaMatrix.ORDERS[order], ptk.MaMatrix.euler(ptk.MaMatrix.parts(matrix)[2], order)
            near = self.spelled([angles["xyz".index(axis)] for axis in axes])
            for axis, words in zip(axes, ptk.RigExpr.turn_picked(axes)):
                picked = eval(words, {"__builtins__": {}, **self.WORDS}, near)  # noqa: S307 -- our own words, of a program's (RigProgram)
                self.assertAlmostEqual(math.degrees(picked), gives["xyz".index(axis)], delta=1e-4)
            # and back: the spelling of the other rule, out of Maya's (RigProgram.PICKS)
            wrapped = ptk.RigProgram.run(ptk.RigProgram.PICKS["r", "wrapped"], {at: gives["xyz".index(axis)] for at, axis in enumerate(axes)})
            self.assertLess(apart(wrapped.values(), [math.degrees(near[word]) for word in "ijk"]), 1e-3, (order, matrix))

    def test_a_turn_is_spelled_nearest_others_as_the_evaluator_does(self):
        """The reader's words for it (``RigExpr.TURN_NEAREST``), whichever spelling they are given."""
        rnd = random.Random(5)
        for order, axes in enumerate(ptk.MaMatrix.ORDERS):
            for _ in range(40):
                turn = [rnd.uniform(-3.0, 3.0) for _ in range(3)]
                near = [rnd.uniform(-7.0, 7.0) for _ in range(3)]
                want = ptk.MaMatrix.nearest(turn, near, order, power=1)
                read = self.spelled([turn["xyz".index(axis)] for axis in axes])
                read.update(zip("lmn", (near["xyz".index(axis)] for axis in axes)))
                for axis, words in zip(axes, ptk.RigExpr.TURN_NEAREST):
                    got = eval(words, {"__builtins__": {}, **{name: getattr(math, name) for name in ("acos", "cos", "fmod")}, "abs": abs}, read)  # noqa: S307 -- our own words
                    self.assertAlmostEqual(got, want["xyz".index(axis)], 6, (order, turn, near))

    #: A lead's angles, the mirror its follower's group holds, and the angles Maya 2025 gives that
    #: follower: each a half turn from the lead's about an axis, so two spellings stand alike far.
    HALF_TURNS = (
        ((0, 0, 0), (-1, 1, 1), (180, 0, 0)), ((20, 0, 0), (-1, 1, 1), (200, 0, 0)), ((-45, 0, 0), (-1, 1, 1), (135, 0, 0)),
        ((0, 10, 0), (1, -1, -1), (180, -10, 0)), ((0, 45, 0), (1, -1, 1), (0, 225, 0)), ((0, 0, 100), (1, -1, 1), (180, 0, 80)),
        ((0, 0, 90), (1, 1, -1), (0, 0, 270)), ((10, 20, 30), (1, 1, -1), (10, 20, 210)), ((-30, -30, -90), (-1, 1.3, 0.8), (-30, 150, -90)),
        ((-30, 200, 180), (1, -1, -1), (150, 160, 180)), ((45, 45, -90), (1, -1, -1), (45, 225, -90)), ((20, 180, -90), (1, -1, 1), (200, 180, -90)),
    )  # fmt: skip

    def test_a_half_turn_off_its_target_is_told_forward(self):
        """Bug, fixed 2026-12-26: what follows a lead in a mirrored group stands a half turn from it
        about an axis, at every pose of a control that turns about one. It was told now a half
        turn on, now one back, so all that read its rotate jumped by a whole turn."""
        for lead, mirror, gives in self.HALF_TURNS:
            with self.subTest(lead, mirror=mirror):
                turn = ptk.MaMatrix.euler(ptk.MaMatrix.rotation([math.radians(v) for v in gives]), 0)
                near = [math.radians(v) for v in lead]
                self.assertLess(apart([math.degrees(v) for v in ptk.MaMatrix.nearest(turn, near, 0, power=1)], gives), 1e-6)
                for noise in (-2e-7, 0.0, 2e-7):  # a host's singles
                    read = {**self.spelled([v + noise for v in turn]), **dict(zip("lmn", near))}
                    told = [eval(words, {"__builtins__": {}, **{name: getattr(math, name) for name in ("acos", "cos", "fmod")}, "abs": abs}, read) for words in ptk.RigExpr.TURN_NEAREST]  # noqa: S307 -- our own words
                    self.assertLess(apart([math.degrees(v) for v in told], gives), 1e-4, noise)

    def test_an_orient_constraint_that_skips_an_axis_picks_its_angles_by_themselves(self):
        """Bug, fixed 2026-12-24: only with all three of what it gives wired are they those nearest
        its target's own; a parent constraint's always are (measured)."""
        picked, own = (-168.0, 70.0, 162.0), (12.0, 110.0, -18.0)
        for kind, skip, want in (("orientConstraint", "", own), ("orientConstraint", "Y", picked), ("parentConstraint", "Y", own)):
            with self.subTest(kind, skip=skip):
                text = ptk.MaText.new()
                lead, held = (text.make("transform", name) for name in ("lead", "held"))
                text.put(lead, "r", *own, kind="double3")
                made = text.make(kind, "held_by", held)
                text.wire(lead, "pm", made, "tg[0].tpm")
                for of, into in (("t", "tt"), ("r", "tr"), ("ro", "tro"), ("s", "ts")):
                    if of in "rro" or kind == "parentConstraint":
                        text.wire(lead, of, made, f"tg[0].{into}")
                text.wire(held, "pim", made, "cpim")
                text.wire(held, "ro", made, "cro")
                for axis in "XYZ".replace(skip or "-", ""):
                    text.wire(made, f"constraintRotate{axis}", held, f"rotate{axis}")
                values = ptk.MaEval(text)
                got = [math.degrees(v) for v in values.three(made, "constraintRotate")]
                self.assertLess(apart(got, want), 1e-6, got)

    @staticmethod
    def spelled(angles):
        """The turn's spelling nearest none, its angles in the order they turn: what a host that
        picks that one gives the words."""

        def wrapped(v):
            return (v + math.pi) % (2.0 * math.pi) - math.pi

        first, second, third = angles
        other = wrapped(first + math.pi), wrapped(math.pi - second), wrapped(third + math.pi)
        return {**dict(zip("ijk", min((angles, other), key=lambda one: sum(map(abs, one))))), "pi": math.pi}

    #: What an aim constraint on *X* gave in each order for the way it aims (Maya 2025), its up
    #: the scene's: exact half turns among them. (Which way round Maya writes a half turn goes
    #: by the last digit of its own math: these are ones written as the evaluator does.)
    AIMED_ABOUT = (
        (0, (-1, 0, 0), (0, 180, 0)),
        (0, (-1, -1, 0), (0, 180, 45)),
        (0, (-1, 0, 1), (0, 225, 0)),
        (0, (-1, 0, -1), (0, 135, 0)),
        (1, (-1, 0, 0), (0, 180, 0)),
        (3, (-1, -1, 0), (0, -180, -45)),
        (5, (-1, 1, 0), (0, 180, 45)),
    )

    def test_a_turn_that_faces_about_is_spelled_as_maya_does(self):
        """Bug, fixed 2026-12-27: with an angle exactly a half turn, the other spelling was
        counted from the wrong end of it, so an aim straight back gave 180, 0, 180 for 0, 180, 0:
        the same turn, another one once a layer weighs it."""
        for order, way, gives in self.AIMED_ABOUT:
            with self.subTest(order=order, way=way):
                m = ptk.MaMatrix.aimed((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), way, (0.0, 1.0, 0.0))
                self.assertLess(apart([math.degrees(v) for v in ptk.MaMatrix.picked(m, order)], gives), 1e-6)
                axes = ptk.MaMatrix.ORDERS[order]
                angles = ptk.MaMatrix.euler(m, order)
                for noise in (-2e-7, 0.0, 2e-7):  # a host's singles
                    near = self.spelled([angles["xyz".index(axis)] + noise for axis in axes])
                    told = [eval(words, {"__builtins__": {}, **self.WORDS}, near) for words in ptk.RigExpr.turn_picked(axes)]  # noqa: S307 -- our own words
                    far = [(math.degrees(v) - gives["xyz".index(axis)] + 180.0) % 360.0 - 180.0 for axis, v in zip(axes, told)]
                    self.assertLess(max(map(abs, far)), 1e-4, noise)

    #: Turns that are none about an outer axis, as what turns about one axis of the scene alone is:
    #: the angles each is made of in xyz, and those Maya 2025's ``decomposeMatrix`` gives (from
    #: a tenth of a billionth of a radian below none on, it gives the other set).
    ON_THE_EDGE = (
        ((0, 100, 0), (0, 100, 0)), ((0, 91, 40), (0, 91, 40)), ((0, -150, 20), (0, 210, 20)), ((40, 150, 0), (40, 150, 0)), ((10, -100, 0), (10, 260, 0)), ((0, 180, 80), (0, 180, 80)),
        ((0, 135, -45), (180, 45, 135)), ((0, 180, -30), (180, 0, 150)), ((0, 91, -10), (180, 89, 170)), ((0, -100, -90), (180, -80, 90)), ((-10, 160, 0), (170, 20, 180)), ((-90, -150, 0), (90, -30, 180)),
        ((90, 135, 45), (-90, 45, -135)), ((45, 180, 45), (-135, 0, -135)), ((180, 0, 45), (180, 0, 45)), ((30, -10, 180), (30, -10, 180)), ((180, 0, 0), (180, 0, 0)),
    )  # fmt: skip

    def test_a_turn_about_one_axis_alone_is_picked_through_a_host_s_noise(self):
        """Bug, fixed 2026-12-29: at an outer angle of none the noise of a reader's singles took the
        other set on single frames, the more the nearer the middle one is to a quarter turn (up
        to 4.1e-7 over its cosine): 143 degrees off, mixed with keys angle by angle."""
        for turn, gives in self.ON_THE_EDGE:
            m = ptk.MaMatrix.rotation([math.radians(v) for v in turn])
            self.assertLess(apart([math.degrees(v) for v in ptk.MaMatrix.picked(m, 0)], gives), 1e-6, turn)
            noise = 5e-7 / abs(math.cos(math.radians(turn[1])))
            for first, last in itertools.product((-noise, 0.0, noise), repeat=2):
                near = self.spelled([math.radians(v) + off for v, off in zip(turn, (first, 0.0, last))])
                told = [eval(words, {"__builtins__": {}, **self.WORDS}, near) for words in ptk.RigExpr.turn_picked("xyz")]  # noqa: S307 -- our own words
                self.assertLess(apart([math.degrees(v) for v in told], gives), 0.01, (turn, first, last))

    def test_a_turn_told_within_a_quarter_one_has_its_half_turns_told_too(self):
        """Bug, fixed 2026-12-30: the words of a turn whose middle angle is a quarter turn at most (a follicle's)
        told a half turn by the sign of a host's noise. Each spelling a host gives of a turn, that noise beside it."""
        for turn, way in itertools.product(((180, 0, 0), (90, 20, 180), (0, -22.5, 180), (180, 80, 180), (30, 60, -100)), (1, -1)):
            gives = [way * 180.0 if abs(v) == 180 else v for v in turn]
            words = ptk.RigExpr.turn_within("xyz", {"x": way, "z": way})
            for twin, first, last in itertools.product((False, True), (-2e-7, 0.0, 2e-7), (-2e-7, 0.0, 2e-7)):
                x, y, z = (v + off for v, off in zip(map(math.radians, gives), (first, 0.0, last)))
                angles = [math.remainder(v, 2.0 * math.pi) for v in ((x + math.pi, math.pi - y, z + math.pi) if twin else (x, y, z))]
                near = {**dict(zip("ijk", angles)), "pi": math.pi}
                told = [math.degrees(eval(text, {"__builtins__": {}, **self.WORDS}, near)) for text in words]  # noqa: S307 -- our own words
                self.assertLess(max(abs(a - b) for a, b in zip(told, gives)), 1e-4, (turn, way, twin, first, last))

    @staticmethod
    def chosen(order):
        """A target and what reads its turn, each turning in *order*: ``{kind of the table
        "choice": (what gives it, its three angles' plug)}``, and the evaluator, a turn a frame."""
        text, turns = ptk.MaText.new(), len(ptk.MaMatrix.ORDERS)
        lead, twin, one, two, three = (text.make("transform", name) for name in ("lead", "twin", "one", "two", "three"))
        inner = text.make("transform", "inner", lead)
        for node in (lead, twin, one, two, three):
            text.put(node, "ro", order)
        text.put(inner, "ro", (order + 1) % 3 + turns // 2 * (order // 3))
        read = text.make("decomposeMatrix", "read")
        text.wire(lead, "m", read, "inputMatrix")
        text.put(read, "inputRotateOrder", order)
        found = {"decomposed": (read, "outputRotate")}
        for kind, held, leads in (("one", one, (lead,)), ("two", two, (lead, twin)), ("apart", three, (inner,))):
            made = text.make("orientConstraint", f"{kind}_by", held)
            for at, by in enumerate(leads):
                for of, into in (("r", "tr"), ("ro", "tro"), ("pm", "tpm")):
                    text.wire(by, of, made, f"tg[{at}].{into}")
            text.wire(held, "pim", made, "cpim")
            text.wire(held, "ro", made, "cro")
            for axis in "xyz":
                text.wire(made, f"cr{axis}", held, f"r{axis}")
            found[kind] = (made, "constraintRotate")
        return text, (lead, twin), found

    @classmethod
    @functools.lru_cache(None)
    def choices(cls, order):
        """``[(angles, {kind: (what Maya gives, what the evaluator does)})]`` of each turn of the
        table "choice" in *order*, all angles in degrees and the order they turn in."""
        table, axes, out = cls.measured["choice"], ptk.MaMatrix.ORDERS[order], []
        turns = list(itertools.product(table["outer"], table["middle"], table["outer"]))
        text, leads, found = cls.chosen(order)
        for lead, axis in itertools.product(leads, axes):
            ptk.MaParts(text).play(lead, f"r{axis}", range(len(turns)), [turn[axes.index(axis)] for turn in turns])
        values = ptk.MaEval(text)
        for at, turn in enumerate(turns):
            values.go(at)
            told = {kind: [math.degrees(values.three(*found[kind])["xyz".index(axis)]) for axis in axes] for kind in table["kinds"]}
            out.append((turn, {kind: (table["gives"][axes][row][3 * at : 3 * at + 3], told[kind]) for row, kind in enumerate(table["kinds"])}))
        return out

    @staticmethod
    def tied(angles):
        """Whether the two sets that spell a turn sum alike, so the last digit of Maya's doubles
        says which it gives."""
        half = [abs(v if way else v + (180.0 if v <= 0.0 else -180.0)) for way in (0, 1) for v in angles[::2]]
        return abs(half[0] + half[1] + abs(180.0 - angles[1]) - half[2] - half[3] - abs(angles[1])) < 1e-6

    def test_the_angles_that_spell_a_turn_are_those_maya_chooses(self):
        """Bug, fixed 2026-12-29: a half turn was told by the order alone, 180 degrees off Maya's
        for four of six cubes turned half round about one axis and mixed with their keys. The
        table is Maya's choice at every edge, in every order: outer angles of none, a quarter and
        a half turn, and a thousandth of a degree beside; middle ones at each quarter and past.
        Of these edges one in two hundred goes by a digit past the evaluator's: the other set of
        two that sum alike, or a whole turn on, the same turn always."""
        for order, axes in enumerate(ptk.MaMatrix.ORDERS):
            seen, missed = 0, []
            for turn, rows in self.choices(order):
                for kind, (gives, told) in rows.items():
                    seen += 1
                    if apart(gives, told) > 1e-4:
                        missed.append((kind, turn, gives, told))
                        turns = [ptk.MaMatrix.rotation([math.radians(one[axes.index(axis)]) for axis in "xyz"], order) for one in (gives, told)]
                        self.assertLess(apart(*turns), 1e-5, missed[-1])
            with self.subTest(axes):
                self.assertLess(len(missed), 0.01 * seen, missed[:4])

    def test_a_host_s_words_stand_where_maya_s_choice_does(self):
        """The words a host with no pick of its own works by (``RigExpr.turn_picked``), told which
        way each half turn goes, against Maya's table and not the evaluator. A hair beside a half
        turn, with the middle angle a quarter one, is told a whole turn on: singles hold no such hair."""
        for order, axes in enumerate(ptk.MaMatrix.ORDERS):
            words = {}
            missed = []
            for turn, rows in self.choices(order):
                room = abs(math.cos(math.radians(turn[1])))
                noise = 2e-7 / room if room > 1e-3 else 2e-7
                for kind in ("decomposed", "two", "apart"):
                    gives = rows[kind][0]
                    halves = tuple(math.copysign(1, v) if abs(abs(v) - 180.0) < 1e-6 else 0 for v in gives[::2])
                    if halves not in words:
                        said = {axis: way for axis, way in zip(axes[::2], halves) if way}
                        words[halves] = [compile(text, axes, "eval") for text in ptk.RigExpr.turn_picked(axes, said)]
                    for first, last in ((0.0, 0.0), (noise, -noise), (-noise, noise)):
                        near = [math.radians(v) + off for v, off in zip(gives, (first, 0.0, last))]
                        near = self.spelled(near) if room > 1e-3 else {**dict(zip("ijk", (near[0], near[1], 0.0))), "pi": math.pi}
                        told = [math.degrees(eval(text, {"__builtins__": {}, **self.WORDS}, near)) for text in words[halves]]  # noqa: S307 -- our own words
                        off = [abs(a - b) for a, b in zip(gives, told)]
                        if room < 1e-3 and any(0.0 < abs(abs(v) - 180.0) < 0.01 for v in gives[::2]):
                            off = [min(v, abs(v - 360.0)) for v in off]
                        if max(off) > 0.02 and not self.tied(gives):
                            missed.append((kind, turn, gives, told))
            with self.subTest(axes):
                self.assertFalse(missed, f"{len(missed)}: {missed[:4]}")

    def test_a_mix_by_the_shortest_way_is_spelled_as_a_decompose_does(self):
        """Bug, fixed 2026-12-29: a ``pairBlend`` that mixes two turns the shortest way gave the
        angles whose middle one is within a quarter turn, not Maya's: the same turn, but another
        once one of them is read, or the node turns in another order than the mix."""
        for order, one, two, share, gives in self.measured["slerped"]:
            text = ptk.MaText.new()
            mix = text.make("pairBlend", "mix")
            for attr, value in (("ri", 1), ("ro", order), ("w", share)):
                text.put(mix, attr, value)
            for side, turn in ((1, one), (2, two)):
                for axis, v in zip("xyz", turn):
                    text.put(mix, f"ir{axis}{side}", v)
            values = ptk.MaEval(text)
            got = [math.degrees(values.number(mix, f"outRotate{axis}")) for axis in "XYZ"]
            self.assertLess(apart([(a - b + 180.0) % 360.0 - 180.0 for a, b in zip(got, gives)], (0, 0, 0)), 1e-3, (order, one, two, share, got, gives))

    def test_the_half_of_a_quarter_turn_has_one_number(self):
        """Bug, fixed 2026-12-30: 90 degrees and -90 went another way round on Linux, whose sine of 45
        degrees ends a digit lower than Maya's: such a half turn goes by that digit."""
        x, y, z, w = ptk.MaMatrix.spun((math.radians(90), 0.0, 0.0))
        self.assertEqual((x, w), (math.cos(math.pi / 4),) * 2)
        self.assertEqual(ptk.MaMatrix.spun((0.0, 0.0, math.radians(-90)))[2:], [-w, w])

    def test_turns_half_a_turn_apart_are_mixed_the_way_maya_goes(self):
        """Bug, fixed 2026-12-29: two turns of several axes just half a turn apart went the other way
        round than Maya's by *shortest* or *longest* (a share of the way, so up to a half turn off):
        which is the shorter, the last digit of the two says, and theirs were read back out of matrices.
        Bare, under one or two turned groups, a joint's by its orient, a parent constraint's by its
        offset. (Where groups stand at any angle, 5 of 135 go by the last digit of the inverse of one.
        Maya was measured on Windows: under groups, another system's library of math adds 4 such ties.)"""
        off = {kind: 0 for kind in ("bare", "group", "groups", "sloped", "joint", "parent")}
        for kind, way, weight, order, one, two, over, above, offset, orient, gives in self.measured["opposed"]:
            text = ptk.MaText.new()

            def stands(name, turn, under, sort="transform"):
                made = text.make(sort, name, *([under] if under else []))
                text.put(made, "r", *turn[0], kind="double3")
                text.put(made, "ro", turn[1])
                return made

            hung, holds = stands("hung", over, None), stands("holds", above, None)
            held = stands("held", ([0, 0, 0], order), holds)
            made = text.make("parentConstraint" if kind == "parent" else "orientConstraint", "held_by", held)
            for at, turn in enumerate((one, two)):
                lead = stands(f"lead{at}", turn, hung, "joint" if orient else "transform")
                wired = [("pm", "tpm"), ("r", "tr"), ("ro", "tro"), *([("jo", "tjo")] if orient else [])]
                if orient:
                    text.put(lead, "jo", *orient, kind="double3")
                for of, into in wired:
                    text.wire(lead, of, made, f"tg[{at}].{into}")
                text.put(made, f"tg[{at}].tw", weight if at else 1.0)
                if offset:
                    text.put(made, f"tg[{at}].tor", *offset, kind="double3")
            text.put(made, "int", way)
            text.wire(held, "pim", made, "cpim")
            text.wire(held, "ro", made, "cro")
            for axis in "XYZ":
                text.wire(made, f"constraintRotate{axis}", held, f"rotate{axis}")
            got = ptk.MaEval(text).three(made, "constraintRotate")
            off[kind] += apart(ptk.MaMatrix.rotation(got, order), ptk.MaMatrix.rotation([math.radians(v) for v in gives], order)) > 1e-5
        if os.name != "nt":
            self.assertLessEqual(sum(off.pop(kind) for kind in ("sloped", "group", "groups")), 9)
        else:
            self.assertLessEqual(off.pop("sloped"), 5)
        self.assertEqual(set(off.values()), {0}, off)

    def test_a_turn_keyed_by_quaternion_is_told_by_the_angles_a_decompose_picks(self):
        """Bug, fixed 2026-12-29: it was told by the angles whose middle one is within a quarter turn: a
        turn about Y from 170 to 190 came as 10 to -10 (its others a half turn each) to what read
        it. The keys are read as they are, never through a matrix, so two a half turn apart go
        Maya's way too. (What a file just opened plays: one Maya is keying holds older handles. A half
        turn just half way between two keys is left out: the last digit says its sign.)"""
        for way, angles, told in self.measured["keyed"]:
            none = [None] * len(angles)
            curves = [MaCurve([1.0, 11.0, 21.0], [math.radians(row[axis]) for row in angles], [MaCurve.FIXED] * 3, [MaCurve.LINEAR] * 3, none, none, False, (0, 0)) for axis in range(3)]
            turns = MaTurns(curves, way)
            for frame, gives in told:
                self.assertLess(apart([math.degrees(v) for v in turns.at(frame)], gives), 1e-3, (way, angles, frame))
            many = [[math.degrees(v) for v in row] for row in turns.told_at([frame for frame, _gives in told]).tolist()]
            self.assertLess(max(apart(got, gives) for got, (_frame, gives) in zip(many, told)), 1e-3, (way, angles))

    #: Rotate order, the way a straight line runs, the up it is held by, its front twist; and
    #: the angles Maya 2025's ``motionPath`` gives there.
    ON_A_PATH = (
        (0, (-3, -3, -3), (2, 0, -1), -110, (20.8934, 144.7356, 45.0)),
        (0, (1, -2, -3), (0, -1, 1), 75, (3.7858, 126.6992, 116.5651)),
        (1, (-2, 1, 2), (2, 1, 1), 160, (77.3522, 10.3274, 132.6599)),
        (2, (2, -1, -1), (-1, 1, 2), 30, (122.3393, 71.5037, 49.7452)),
        (3, (-1, 1, 3), (-1, 1, 0), 160, (27.8696, 71.5651, 162.4516)),
        (4, (2, -1, 2), (-2, 0, -1), 75, (213.8953, 53.4326, 10.3711)),
        (5, (-2, 1, 1), (2, 0, 0), 30, (19.7606, 196.7787, 31.4822)),
        # and straight ones, a half turn among their angles
        (0, (-1, -1, -1), (0, 1, 0), 0, (30, 144.7356, 45)), (3, (-1, -1, 0), (0, 1, 0), 0, (0, 180, -45)), (4, (-1, -1, 0), (0, 1, 0), 0, (0, 180, 45)),
        (5, (-1, 1, -1), (0, 1, 0), 0, (0, 135, 35.2644)), (5, (-1, -1, 1), (0, 1, 0), 0, (180, -45, 144.7356)), (0, (-1, 0, 1), (0, 1, 0), 0, (0, 225, 0)),
    )

    def test_a_motion_path_spells_its_turn_as_a_decompose_does(self):
        """Bug, fixed 2026-12-28: its angles were told with the middle one within a quarter turn,
        which Maya's are not (1800 turns in every order go by ``MaMatrix.picked``): the same
        turn, another one once an animation layer adds to it."""
        for order, way, up, twist, gives in self.ON_A_PATH:
            with self.subTest(order=order, way=way):
                text = ptk.MaText.new()
                shape, ride = text.make("nurbsCurve", "wayShape", text.make("transform", "way")), text.make("motionPath", "ride")
                text.put(shape, "cc", 1, 1, 0, False, 3, 2, 0, 1, 2, 0, 0, 0, *way, kind="nurbsCurve")
                for attr, value in (("fm", True), ("f", True), ("u", 0.5), ("fa", 0), ("ua", 1), ("wut", 3), ("ro", order), ("ft", twist)):
                    text.put(ride, attr, value)
                text.put(ride, "wu", *map(float, up), kind="double3")
                text.wire(shape, "ws", ride, "gp")
                got = [math.degrees(v) for v in ptk.MaEval(text).three(ride, "rotate")]
                self.assertLess(apart(got, gives), 1e-3)

    def test_an_aim_a_hair_off_straight_back_turns_about_its_own_axis(self):
        """Bug, fixed 2026-12-27: an aim with no up took the way Maya turns one that is straight
        back four times too soon, so a hair before it the turn was a half turn about the wrong axis."""
        for off, gives in ((1e-4, (0.0, 0.0, 179.99427)), (1e-5, (0.0, 0.0, 179.99943)), (3.1622776601683793e-06, (0.0, 179.99982, 0.0)), (0.0, (0.0, 180.0, 0.0))):
            with self.subTest(off=off):
                text = ptk.MaText.new()
                lead, held = (text.make("transform", name) for name in ("lead", "held"))
                text.put(lead, "t", -1.0, off, 0.0, kind="double3")
                made = text.make("aimConstraint", "held_by", held)
                text.put(made, "wut", 4)
                text.wire(lead, "t", made, "tg[0].tt")
                text.wire(lead, "pm", made, "tg[0].tpm")
                text.wire(held, "pim", made, "cpim")
                values = ptk.MaEval(text)
                got = ptk.MaMatrix.rotation(values.three(made, "constraintRotate"))
                self.assertLess(apart(got, ptk.MaMatrix.rotation([math.radians(v) for v in gives])), 1e-4)

    def test_an_aim_turns_as_maya_s_does(self):
        """Every mode, target, space and envelope; straight behind it, about the direction Maya
        takes; off, none of the turn. Bug, fixed 2026-12-29: one a hair off straight behind (a sine
        between 1e-5 and 1.4e-5) was taken for straight, and a share of it went the other way round."""
        for plugs, gives in self.measured["aims"]:
            got = _Said({"enable": True, "envelope": 1.0, **plugs})._of_aimMatrix(None)["outputMatrix"]
            self.assertLess(apart(got, gives), NEAR, plugs)

    def test_a_layer_weighs_as_maya_s_does(self):
        """Muted, soloed, over what is below or added to it, under another layer. Bug: no layer's
        weight was worked out, so one muted, weighed or over what is below it played whole, and
        added. Fixed: 2026-12-23"""
        for scene in self.measured["layers"]["weights"]:
            rows, found, under = scene["rows"], {}, lambda name: None if name == "BaseAnimation" else scene["under"].get(name, "BaseAnimation")
            for name, row in rows.items():  # each after what it is under
                above = found.get(under(name), {"outMute": False, "foregroundWeight": 1.0})
                said = {**row["set"], "parentMute": above["outMute"], "parentWeight": above["foregroundWeight"], "rotationAccumulationMode": 0}
                said["siblingSolo"] = name != "BaseAnimation" and any(rows[other]["set"]["solo"] for other in rows if under(other) == under(name))
                found[name] = ptk.MaLayers.weights(said.__getitem__)
                with self.subTest(name=name, rows=rows):
                    self.assertLess(apart([found[name][attr] for attr in ("outMute", "foregroundWeight", "backgroundWeight")], row["gives"]), NEAR)

    def test_a_layer_s_blend_node_gives_what_maya_s_does(self):
        """Every type of number, each way of adding turns and sizes, signs of both kinds."""
        for row in self.measured["layers"]["blends"]:
            (below, own), (a, b) = row["of"], row["weights"]
            with self.subTest(**row):
                if isinstance(below, list):
                    got = ptk.MaLayers.turned([math.radians(v) for v in below], [math.radians(v) for v in own], a, b, row["mode"], row["order"])
                    self.assertLess(apart(MaMatrix.rotation(got, row["order"]), MaMatrix.rotation([math.radians(v) for v in row["gives"]], row["order"])), NEAR)
                    continue
                unit = math.radians(1.0) if row["kind"].endswith(("DA", "FA")) else 1.0  # an angle's node works in radians
                got = ptk.MaLayers.blended(row["kind"], below * unit, own * unit, a, b, bool(row["mode"])) / unit
                self.assertAlmostEqual(got, row["gives"], delta=2e-3 if row["kind"].endswith("Time") else 1e-4)


if __name__ == "__main__":
    unittest.main()

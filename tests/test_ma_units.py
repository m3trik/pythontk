# coding=utf-8
"""A rig is one rig whatever unit its Maya file is stated in: read out of a file in inches, in
meters or in radians, its graph is the one read out of a file in centimeters and degrees.

Bugs, fixed 2026-12-23: a constant of a matrix product, a constraint's offset, a path's keys and
an expression's numbers were each told in a unit of their own, and the driven key or the math node
Maya puts a ``unitConversion`` before was opaque: in any file not in centimeters its rig was baked.
"""

import math
import re
import unittest

import pythontk as ptk
from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene


class _File:
    """The text of a scene in *linear* and *angle*, every length of it given in centimeters and
    every angle in degrees, wired as Maya wires one: each wire between a plain number and a length
    or an angle through the ``unitConversion`` that makes the number the scene's own (measured in
    2025; none stands where the two are one, as in radians)."""

    def __init__(self, linear: str = "centimeter", angle: str = "degree"):
        self.held = {"distance": MaEval.LENGTHS[linear], "angle": 1.0 if angle == "radian" else math.pi / 180.0, "": 1.0}
        self.length, self.turn = 1.0 / self.held["distance"], math.radians(1.0) / self.held["angle"]
        self.made = 0
        self.nodes = [f'//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l {linear} -a {angle} -t film;']
        self.wires = []

    def node(self, kind: str, name: str, *said: str) -> str:
        self.nodes += [f'createNode {kind} -n "{name}";', *(f"\t{line};" for line in said)]
        return name

    def wire(self, source: str, gives: str, target: str, takes: str) -> None:
        """*source*, a number of the kind *gives*, into *target*, one of *takes*."""
        factor = self.held[takes] / self.held[gives]
        if factor != 1.0:
            self.made += 1
            between = self.node("unitConversion", f"unitConversion{self.made}", f'setAttr ".cf" {factor!r}')
            self.wires.append(f'connectAttr "{source}" "{between}.i";')
            source = f"{between}.o"
        self.wires.append(f'connectAttr "{source}" "{target}";')

    def keyed(self, kind: str, target: str, driver: str, gives: str, pairs) -> None:
        """A driven key: *driver*, of the kind *gives*, moves *target* by a curve of *kind*."""
        x, y = {"distance": self.length, "angle": self.turn, "": 1.0}[gives], {"L": self.length, "A": self.turn, "U": 1.0}[kind[-1]]
        points = " ".join(f"{a * x!r} {b * y!r}" for a, b in pairs)
        curve = self.node(kind, target.replace(".", "_"), 'setAttr ".tan" 2', f'setAttr -s {len(pairs)} ".ktv[0:{len(pairs) - 1}]" {points}')
        self.wire(driver, gives, f"{curve}.i", "")
        self.wires.append(f'connectAttr "{curve}.o" "{target}";')

    def scene(self) -> MaTextScene:
        return MaTextScene(ptk.MaText.parse("\n".join([*self.nodes, *self.wires, ""]).encode()))

    def graph(self):
        return MaRigReading(self.scene()).graph()


#: Every file the rig is held in beside the one in centimeters and degrees.
STATED = (("inch", "degree"), ("meter", "degree"), ("millimeter", "degree"), ("foot", "degree"), ("centimeter", "radian"), ("inch", "radian"))


class UnitsCase(unittest.TestCase):
    def lead(self, file: _File) -> str:
        """A node at (10, 4, -6) cm, turned (0, 0, 30) degrees."""
        k, a = file.length, file.turn
        return file.node("transform", "lead", f'setAttr ".t" -type "double3" {10 * k!r} {4 * k!r} {-6 * k!r}', f'setAttr ".r" -type "double3" 0 0 {30 * a!r}')

    def alike(self, one, other, at="") -> None:
        """The two hold the same, each number as near as a file's digits have it."""
        if isinstance(one, dict):
            self.assertEqual(sorted(one), sorted(other), at)
            for key in one:
                self.alike(one[key], other[key], f"{at}/{key}")
        elif isinstance(one, (list, tuple)):
            self.assertEqual(len(one), len(other), at)
            for k, (a, b) in enumerate(zip(one, other)):
                self.alike(a, b, f"{at}/{k}")
        elif isinstance(one, str):
            number = r"(?<![\w.])\d+(?:\.\d+)?(?:e-?\d+)?"
            self.assertEqual(re.sub(number, "#", one), re.sub(number, "#", other), at)
            self.alike([float(v) for v in re.findall(number, one)], [float(v) for v in re.findall(number, other)], at)
        elif isinstance(one, (int, float)) and not isinstance(one, bool):
            self.assertAlmostEqual(one, other, 6, at)
        else:
            self.assertEqual(one, other, at)

    def told(self, build):
        """The graph of what *build* puts in a file, in centimeters and degrees, each other way
        of stating the file held to be the same one."""

        def read(*units):
            file = _File(*units)
            build(file, self.lead(file))
            graph = file.graph()
            self.assertEqual((graph["source"]["linear_unit"], graph["source"]["angular_unit"]), ("cm", "deg"))
            return {"nodes": graph["nodes"], "records": [{key: v for key, v in record.items() if key != "provenance"} for record in graph["records"]]}

        want = read()
        self.assertTrue(want["records"])
        self.assertNotIn("opaque", [record["op"] for record in want["records"]])
        for units in STATED:
            with self.subTest(units=units):
                self.alike(want, read(*units))
        return want["records"]

    def test_the_offset_of_a_constraint(self):
        def build(file, lead):
            k, a = file.length, file.turn
            file.node("transform", "held")
            file.node("parentConstraint", "c", f'setAttr ".tg[0].tot" -type "double3" {5 * k!r} {-2 * k!r} {3 * k!r}', f'setAttr ".tg[0].tor" -type "double3" 0 {45 * a!r} 0')
            file.nodes[-3] = 'createNode parentConstraint -n "c" -p "held";'
            for a_, b in (("t", "tg[0].tt"), ("r", "tg[0].tr"), ("ro", "tg[0].tro"), ("s", "tg[0].ts"), ("pm", "tg[0].tpm")):
                file.wires.append(f'connectAttr "{lead}.{a_}" "c.{b}";')
            for axis in "xyz":
                file.wires += [f'connectAttr "c.ct{axis}" "held.t{axis}";', f'connectAttr "c.cr{axis}" "held.r{axis}";']

        (record,) = self.told(build)
        self.alike(record["sources"][0]["offset"]["translate"], [5.0, -2.0, 3.0])
        self.alike(record["sources"][0]["offset"]["rotate"], [0.0, 45.0, 0.0])

    def test_a_constant_of_a_matrix_product(self):
        """Its numbers are centimeters in every file, as Maya holds them."""

        def build(file, lead):
            file.node("transform", "held")
            file.node("multMatrix", "mm", 'setAttr -s 2 ".i"', 'setAttr ".i[0]" -type "matrix" 1 0 0 0 0 1 0 0 0 0 1 0 50 5 0 1')
            file.wires += [f'connectAttr "{lead}.wm" "mm.i[1]";', 'connectAttr "mm.o" "held.opm";']

        self.told(build)

    def test_math_on_a_length_and_on_an_angle(self):
        def build(file, lead):
            for name, plug, kind in (("moved", "t", "distance"), ("turned", "r", "angle")):  # three numbers on one wire
                file.node("transform", name)
                file.node("multiplyDivide", f"{name}_half", 'setAttr ".i2" -type "float3" 0.5 0.5 0.5')
                file.wire(f"{lead}.{plug}", kind, f"{name}_half.i1", "")
                file.wire(f"{name}_half.o", "", f"{name}.{plug}", kind)
            file.node("transform", "mixed")
            file.node("plusMinusAverage", "sum", 'setAttr -s 2 ".i1"', f'setAttr ".i1[1]" {7 * file.length!r}')
            file.wire(f"{lead}.tx", "distance", "sum.i1[0]", "")
            file.wire("sum.o1", "", "mixed.ty", "distance")

        records = {record["target"]: record["params"] for record in self.told(build)}
        self.alike(records["/moved.translate.x"], {"scale": 0.5, "offset": 0.0})
        self.alike(records["/turned.rotate.z"], {"scale": 0.5, "offset": 0.0})
        self.alike(records["/mixed.translate.y"], {"scale": 1.0, "offset": 7.0})

    def test_a_driven_key(self):
        """Each kind over each: its keys are of the driver as the graph tells it."""
        pairs = ((0.0, 0.0), (30.0, 9.0), (90.0, 12.0))

        def build(file, lead):
            file.node("transform", "held")
            for kind, plug, driver, gives in (
                ("animCurveUL", "tx", "tx", "distance"), ("animCurveUA", "rx", "tx", "distance"), ("animCurveUU", "sx", "tx", "distance"),
                ("animCurveUL", "ty", "rz", "angle"), ("animCurveUA", "ry", "rz", "angle"), ("animCurveUU", "sy", "rz", "angle"),
            ):  # fmt: skip
                file.keyed(kind, f"held.{plug}", f"{lead}.{driver}", gives, pairs)

        records = self.told(build)
        self.assertEqual(len(records), 6)
        for record in records:
            self.alike([point[:2] for point in record["params"]["points"]], [list(pair) for pair in pairs], record["target"])

    def test_a_driven_key_over_a_driver_that_runs_the_other_way(self):
        """A number times the driver, and one added, are the keys' own."""

        def build(file, lead):
            file.node("transform", "held")
            file.node("multiplyDivide", "back", 'setAttr ".i2x" -2')
            file.wire(f"{lead}.tx", "distance", "back.i1x", "")
            file.keyed("animCurveUA", "held.rx", "back.ox", "", [(x * file.length, y) for x, y in ((-20.0, 90.0), (0.0, 0.0))])

        (record,) = self.told(build)
        self.assertEqual(record["sources"], [{"plug": "/lead.translate.x", "role": "a"}])
        self.alike([point[:2] for point in record["params"]["points"]], [[0.0, 0.0], [10.0, 90.0]])

    def test_an_expression(self):
        """It counts in the file's own units, by numbers a person typed in them."""

        def build(file, lead):
            k, a = file.length, file.turn
            file.node("transform", "held")
            file.node("expression", "e", "setAttr -k on \".nds\"", f'setAttr ".ixp" -type "string" ".O[0]=.I[0] * 2 + {5 * k!r};\\n.O[1]=.I[1] * {0.1 * k / a!r} + {k!r};"')
            file.wire(f"{lead}.tx", "distance", "e.in[0]", "")
            file.wire(f"{lead}.rz", "angle", "e.in[1]", "")
            file.wire("e.out[0]", "", "held.ty", "distance")
            file.wire("e.out[1]", "", "held.tx", "distance")

        records = {record["target"]: record["params"]["expr"] for record in self.told(build)}
        self.assertEqual(ptk.RigExpr.value(records["/held.translate.y"], {"a": 10.0}), 25.0)
        self.assertAlmostEqual(ptk.RigExpr.value(records["/held.translate.x"], {"a": 30.0}), 4.0)

    def test_an_expression_with_a_loop(self):
        """A program: each input is what its wire carries, so it still counts in the file's own."""
        for units in ((), *STATED):
            with self.subTest(units=units):
                file = _File(*units)
                lead, k = self.lead(file), file.length
                file.node("transform", "held")
                text = f"float $x = .I[0];\\nfloat $y = 0;\\nint $i;\\nfor ($i = 0; $i < 3; $i++) $y += $x * 0.25;\\nif ($x > {8 * k!r}) $y += {k!r};\\n.O[0]=$y;"
                file.node("expression", "e", f'setAttr ".ixp" -type "string" "{text}"')
                file.wire(f"{lead}.tx", "distance", "e.in[0]", "")
                file.wire("e.out[0]", "", "held.ty", "distance")
                program, last = file.graph()["records"]
                self.assertEqual((program["op"], last["op"]), ("program", "linear"))
                self.assertAlmostEqual(RigProgram.run(program["params"]["program"], {0: 10.0})[0] * last["params"]["scale"], 8.5)

    def test_a_loop_that_reads_an_angle(self):
        """The wire of an angle carries the file's own unit into it: through a conversion in a
        file in degrees, straight in one in radians, which is told in degrees all the same."""
        for units in ((), *STATED):
            with self.subTest(units=units):
                file = _File(*units)
                lead, a = self.lead(file), file.turn
                file.node("transform", "held")
                file.node("decomposeMatrix", "stands")
                file.wires.append(f'connectAttr "{lead}.wm" "stands.imat";')
                text = f"float $x = .I[0] + .I[1];\\nfloat $y = 0;\\nint $i;\\nfor ($i = 0; $i < 3; $i++) $y += $x / {a!r};\\n.O[0]=$y;"
                file.node("expression", "e", f'setAttr ".ixp" -type "string" "{text}"')
                file.wire(f"{lead}.rz", "angle", "e.in[0]", "")
                file.wire("stands.orz", "angle", "e.in[1]", "")
                file.wires.append('connectAttr "e.out[0]" "held.sx";')
                program, last = file.graph()["records"]
                self.assertEqual((program["op"], last["op"]), ("program", "linear"))
                self.assertAlmostEqual(RigProgram.run(program["params"]["program"], {0: 30.0, 1: 30.0})[0] * last["params"]["scale"], 180.0, 5)

    def test_the_keys_of_a_path(self):
        """A motion path's place on its curve is of the kind of a length: 1 is 0.3937 in a file in inches."""

        def build(file, lead):
            points = " ".join(f"{x * file.length!r} 0 0" for x in (0, 3, 6, 9))
            file.node("transform", "track")
            file.node("nurbsCurve", "trackShape", f'setAttr ".cc" -type "nurbsCurve" 3 1 0 no 3 6 0 0 0 1 1 1 4 {points}')
            file.nodes[-2] = 'createNode nurbsCurve -n "trackShape" -p "track";'
            file.node("transform", "held")
            file.node("motionPath", "p", 'setAttr ".fm" yes')
            file.node("animCurveTL", "p_u", 'setAttr ".tan" 2', f'setAttr -s 2 ".ktv[0:1]" 1 0 24 {file.length!r}')
            file.wires += ['connectAttr "trackShape.ws" "p.gp";', 'connectAttr "p_u.o" "p.u";', *(f'connectAttr "p.{x}c" "held.t{x}";' for x in "xyz")]

        (record,) = self.told(build)
        self.alike(record["params"]["u"]["keys"]["values"], [0.0, 1.0])

    def test_an_attribute_of_a_persons_own(self):
        """Maya writes its default and its ends as it holds them, centimeters and radians, and
        its value in the file's units."""
        for units in ((), *STATED):
            with self.subTest(units=units):
                file = _File(*units)
                k, a = file.length, file.turn
                file.node(
                    "transform", "held",
                    'addAttr -ci true -k true -sn "gap" -ln "gap" -dv 2 -min -5 -max 20 -at "doubleLinear"',
                    'addAttr -ci true -k true -sn "lean" -ln "lean" -dv 0.5 -min -1 -max 1.5 -at "doubleAngle"',
                    'addAttr -ci true -k true -sn "rest" -ln "rest" -dv 0.5 -at "doubleAngle"',
                    f'setAttr -k on ".gap" {12 * k!r}', f'setAttr -k on ".lean" {35 * a!r}',
                )  # fmt: skip
                scene = file.scene()
                (held,) = scene.named("held")
                self.alike([scene.get(held, name) for name in ("gap", "lean", "rest")], [12.0, 35.0, math.degrees(0.5)])
                gap, lean = scene.declared(held, "gap"), scene.declared(held, "lean")
                self.alike([gap["default"], gap["min"], gap["max"]], [2.0, -5.0, 20.0])
                self.alike([lean["default"], lean["min"], lean["max"]], [math.degrees(v) for v in (0.5, -1.0, 1.5)])
                self.alike(scene.scene.about(held, "lean")["max"], math.degrees(1.5))

    def test_at_home_its_numbers_are_those_a_person_typed(self):
        """Built in a scene worked in the unit it was, a rig's math counts in that unit, through
        the conversions Maya itself puts there. Bug, fixed 2026-12-23: it counted in centimeters."""
        names = ("lead", "keyed", "sum", "said", "near")

        def build(file, lead):
            for name in names[1:]:
                file.node("transform", name)
            file.keyed("animCurveUU", "keyed.sx", f"{lead}.tx", "distance", ((0.0, 0.0), (4 / file.length, 2.0)))
            file.node("multiplyDivide", "by", 'setAttr ".i2x" 2')
            file.node("plusMinusAverage", "more", 'setAttr -s 2 ".i1"', 'setAttr ".i1[1]" 3')
            file.wire(f"{lead}.tx", "distance", "by.i1x", "")
            file.wire("by.ox", "", "more.i1[0]", "")
            file.wire("more.o1", "", "sum.ty", "distance")
            file.node("expression", "e", 'setAttr ".ixp" -type "string" ".O[0]=sin(.I[0]) * 7 + exp(.I[0]);"')
            file.wire(f"{lead}.ty", "distance", "e.in[0]", "")
            file.wire("e.out[0]", "", "said.tx", "distance")
            file.wire(f"{lead}.tx", "distance", "near.tx", "distance")

        for units in ((), *STATED):
            with self.subTest(units=units):
                file = _File(*units)
                build(file, self.lead(file))
                scene, home = file.scene(), ptk.MaText.new()
                stands = {name: scene.values.world(scene.named(name)[0]) for name in names}
                ptk.MaLanding(home, {}).clock({"linear_unit": scene.worked(scene.scene)[0]})
                for name, (across, *_rest) in stands.items():
                    made = home.make("transform", name)
                    home.put(made, "t", *stands[name][12:15], kind="double3")
                    home.put(made, "s", across if name == "keyed" else 1.0, 1.0, 1.0, kind="double3")
                said = ptk.MaRigBuilder(home).build(file.graph(), list(home.nodes.values()))
                self.assertEqual(len(said["built"]), 4, said["report"])
                back = MaTextScene(ptk.MaText.parse("\n".join(home.stated()).encode()))
                held = lambda kind: next(node for node in back.scene.nodes.values() if node.type == kind)  # noqa: E731
                number = lambda kind, plug: back.values.number(held(kind), plug)  # noqa: E731
                self.alike([number("multiplyDivide", "input2X"), number("plusMinusAverage", "input1D[1]")], [2.0, 3.0])
                self.assertEqual(back.get(held("expression"), "internalExpression"), ".O[0] = sin(.I[0]) * 7 + exp(.I[0]);")
                self.alike([x for x, *_rest in back.keys(held("animCurveUU"))], [0.0, 4.0])
                self.alike([back.values.world(back.named(name)[0]) for name in names[1:]], [stands[name] for name in names[1:]])

    def test_at_home_the_keys_a_length_goes_by(self):
        """Bug, fixed 2026-12-30: keys that give a length, whole or a part of a sum, over a driver, time or the two,
        were written in the unit the scene is worked in, as centimeters: a hundredth of the way in one of meters."""
        ramp = ptk.KeyCurve([ptk.CurveKey(0.0, 0.0, interpolation="linear"), ptk.CurveKey(20.0, 30.0, interpolation="linear")]).to_dict()
        says = {"whole": "keyed(keys, a)", "sum": "keyed(keys, a) + a * 2.0 + 1.0", "less": "keyed(keys, a) * 0.5 - 2.0", "math": "keyed(keys, a) * a"}
        wants = {"whole": 15.0, "sum": 36.0, "less": 5.5, "math": 150.0}
        nodes = [{"id": f"/{name}", "name": name, "type": "transform"} for name in ("lead", *says)]
        for unit in ("cm", "m", "mm", "in"):
            for channel, plug in (("translate.x", "translateX"), ("rotate.y", "rotateY")):
                with self.subTest(unit=unit, channel=channel):
                    home = ptk.MaText.new()
                    made = {name: home.make("transform", name) for name in ("lead", *says)}
                    home.put(made["lead"], "t", 10.0, 4.0, -6.0, kind="double3")
                    for name, stands in wants.items():
                        home.put(made[name], plug, stands)
                    ptk.MaLanding(home, {}).clock({"linear_unit": unit})
                    sources = [{"plug": "/lead.translate.x", "role": "a"}, {"keys": ramp, "role": "keys"}]
                    records = [{"id": name, "shape": "channel", "op": "expr", "target": f"/{name}.{channel}", "sources": sources, "params": {"expr": expr}} for name, expr in says.items()]
                    graph = {"version": 1, "source": {"app": "other", "linear_unit": "cm", "angular_unit": "deg", "fps": 24.0}, "nodes": nodes, "records": records}
                    said = ptk.MaRigBuilder(home).build(graph, list(made.values()))
                    self.assertEqual(len(said["built"]), len(says), said["report"])
                    back = MaTextScene(ptk.MaText.parse("\n".join(home.stated()).encode()))
                    told = math.degrees if channel == "rotate.y" else float
                    self.alike({name: told(back.values.number(back.named(name)[0], plug)) for name in says}, wants)

    def test_at_home_a_matrix_put_together_of_lengths(self):
        """Bug, fixed 2026-12-30: math that gives a part of a matrix a length was worked out in centimeters, and
        read as so many of the unit the scene is worked in: a hundred times as far, in one of meters. A length
        that is another as it is goes by one wire."""
        nodes = [{"id": f"/{name}", "name": name, "type": "transform"} for name in ("lead", "put")]
        for unit in ("cm", "m", "mm", "in"):
            with self.subTest(unit=unit):
                home = ptk.MaText.new()
                lead, put = (home.make("transform", name) for name in ("lead", "put"))
                home.put(lead, "t", 10.0, 4.0, -6.0, kind="double3")
                ptk.MaLanding(home, {}).clock({"linear_unit": unit})
                sources = [{"plug": f"/lead.translate.{letter}", "role": role} for letter, role in (("x", "a"), ("y", "b"))]
                record = {"id": "put", "shape": "transform", "op": "matrix", "target": {"id": "/put", "channels": ["world"]}, "sources": sources}
                record["params"] = {"expr": "compose(translate=(a * 2.0 + 1.0, b, 5.0), rotate=(0.0, 0.0, b * 10.0))"}
                graph = {"version": 1, "source": {"app": "other", "linear_unit": "cm", "angular_unit": "deg", "fps": 24.0}, "nodes": nodes, "records": [record]}
                said = ptk.MaRigBuilder(home).build(graph, [lead, put])
                self.assertEqual(said["built"], ["put"], said["report"])
                back = MaTextScene(ptk.MaText.parse("\n".join(home.stated()).encode()))
                (made,) = (node for node in back.scene.nodes.values() if node.type == "composeMatrix")
                self.alike([back.values.number(made, f"inputTranslate{letter}") for letter in "XYZ"], [21.0, 4.0, 5.0])
                self.assertEqual(back.values.source(made, "inputTranslateY")[0].name, "lead")
                self.assertAlmostEqual(math.degrees(back.values.number(made, "inputRotateZ")), 40.0)

    def test_a_ramp_is_one_node_on_each_lap(self):
        """Bug, fixed 2026-12-30: a ramp that gives a length, in a scene worked in another unit than centimeters, or
        one multiplied by something, came home with a blend of 0 and 1 around it, and one more on each lap."""
        ramp = ('setAttr ".imx" 20', 'setAttr ".omn" 1', 'setAttr ".omx" 4', 'setAttr -s 3 ".vl[0:2]"  0 0 3 0.6 1 3 1 0.2 3')
        for unit in ("cm", "m"):
            with self.subTest(unit=unit):
                file, names = _File(), ("lead", "slid", "wide")
                self.lead(file)
                for name in names[1:]:
                    file.node("transform", name)
                file.node("remapValue", "bend", *ramp)
                file.node("multiplyDivide", "by")
                for source, target in (("lead.tx", "bend.i"), ("bend.ov", "slid.ty"), ("bend.ov", "by.i1x"), ("lead.sy", "by.i2x"), ("by.ox", "wide.sx")):
                    file.wires.append(f'connectAttr "{source}" "{target}";')
                scene, laps = file.scene(), []
                for _lap in range(4):
                    home, stands = ptk.MaText.new(), {name: scene.values.world(scene.named(name)[0]) for name in names}
                    for name, held in stands.items():
                        made = home.make("transform", name)
                        home.put(made, "t", *held[12:15], kind="double3")
                        home.put(made, "s", held[0] if name == "wide" else 1.0, 1.0, 1.0, kind="double3")
                    ptk.MaLanding(home, {}).clock({"linear_unit": unit})
                    said = ptk.MaRigBuilder(home).build(MaRigReading(scene).graph(), list(home.nodes.values()))
                    self.assertEqual(len(said["built"]), 2, said["report"])
                    scene = MaTextScene(ptk.MaText.parse("\n".join(home.stated()).encode()))
                    self.alike(scene.values.world(scene.named("wide")[0])[0], stands["wide"][0])
                    self.alike(scene.values.world(scene.named("slid")[0])[13], stands["slid"][13])
                    laps.append(sorted(node.type for node in scene.scene.nodes.values() if node.type in ("remapValue", "blendTwoAttr", "multiplyDivide", "plusMinusAverage", "expression")))
                self.assertEqual(laps[1:], laps[:-1])
                self.assertEqual(laps[0].count("remapValue"), 2 if "blendTwoAttr" in laps[0] or unit == "m" else 1, laps[0])

    def test_how_large_a_locator_is_drawn(self):
        """Maya draws one its size times the scene's working unit (its box measured in 2025: 1
        reaches 1 cm, 2.54 and 100); its own place is a length as any other."""
        for linear, reach in (("centimeter", 1.0), ("inch", 2.54), ("meter", 100.0)):
            with self.subTest(linear=linear):
                file = _File(linear)
                for name, *said in (("new",), ("big", f'setAttr ".los" -type "double3" {" ".join([repr(3 * file.length)] * 3)}'), ("flat", f'setAttr ".los" -type "double3" {file.length!r} {file.length!r} 0', f'setAttr ".lp" -type "double3" 0 {5 * file.length!r} 0')):
                    file.node("transform", name)
                    file.nodes += [f'createNode locator -n "{name}Shape" -p "{name}";', *(f"\t{line};" for line in said)]
                scene = file.scene()
                nodes = ptk.MaNodes(scene.values, [scene.named(name)[0] for name in ("new", "big", "flat")])
                new, big, flat = (nodes.locator(uid) for uid, held in nodes.nodes.items() if held.node.type == "transform")
                self.alike([new[0], big[0]], [reach, 3 * reach])
                self.alike(flat[1], {"localPosition": [0.0, 5.0, 0.0], "localScale": [reach, reach, 0.0]})


if __name__ == "__main__":
    unittest.main()

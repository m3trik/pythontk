# !/usr/bin/python
# coding=utf-8
"""A network too long to be one formula, told as programs (``MaRigReading._stepped``), and made again.

No program reads a number through a key curve, so one ends at each: the next takes what the curve
makes of it, the curve said with the input (``keyed``). A scene of Maya's own is among the fixtures
of the whole trip (``ma_one_curve_within``)."""

import unittest
from unittest import mock

from pythontk import MaEval, MaRigBuilder, MaText, RigGraph
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

HEAD = 'requires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'


@mock.patch.object(MaRigReading, "LONGEST", 400)  # as one of twice the links is long
class LongNetworks(unittest.TestCase):
    #: Where the dial is tried, and what a driven key makes of what it reads: a hill, past its ends too.
    DIAL = (-1.5, -0.4, 0.0, 0.3, 0.8, 1.1, 1.9)
    KEYS = "-2 1.4 0 1 1.5 2.1 4 1.5"

    def scene(self, links=8, curves=(4,), ends=("one",), node=""):
        """A dial and the nodes *ends*, each up by the end of one chain of *links* products of sums, a
        driven key before each link of *curves*; *node* is what else the file says."""
        said = [HEAD, 'createNode transform -n "dial";', '\taddAttr -ci true -k true -sn "at" -ln "at" -dv 0.4 -at "double";', '\tsetAttr -k on ".at";']
        said += [f'createNode transform -n "{end}";' for end in ends]
        wires, fed = [], ("dial.at", "dial.at")
        for k in range(links):
            said += [f'createNode plusMinusAverage -n "sum{k}";', "\tsetAttr \".op\" 3;", f'createNode multiplyDivide -n "times{k}";', '\tsetAttr ".i2" -type "float3" 0.5 0.7 1 ;']
            first = fed[0]
            if k in curves:
                said += [f'createNode animCurveUU -n "warp{k}";', '\tsetAttr ".tan" 18;', f'\tsetAttr -s 4 ".ktv[0:3]" {self.KEYS};', '\tsetAttr ".pst" 1;', '\tsetAttr ".pre" 1;']
                wires.append((first, f"warp{k}.i"))
                first = f"warp{k}.o"
            wires += [(first, f"sum{k}.i1[0]"), (fed[1], f"sum{k}.i1[1]"), (f"sum{k}.o1", f"times{k}.i1x"), (f"sum{k}.o1", f"times{k}.i1y"), (fed[1], f"times{k}.i2x")]
            fed = f"times{k}.ox", f"times{k}.oy"
        wires += [(f"times{links - 1 - n}.ox", f"{end}.ty") for n, end in enumerate(ends)]
        return MaText.parse("\n".join([*said, *(f'connectAttr "{a}" "{b}";' for a, b in wires), node, ""]).encode())

    def told(self, text):
        read = MaRigReading(MaTextScene(text))
        graph = read.graph()
        self.assertEqual([record["op"] for record in graph["records"] if record["shape"] == "channel" and record["op"] not in ("program", "linear", "expr")], [])
        return graph, [record for record in graph["records"] if record["op"] == "program"]

    def again(self, graph, stand):
        """The scene the *graph* makes, of nodes that *stand* where they do and nothing moves."""
        said = [HEAD, 'createNode transform -n "dial";', '\taddAttr -ci true -k true -sn "at" -ln "at" -dv 0.4 -at "double";', '\tsetAttr -k on ".at";']
        text = MaText.parse("\n".join([*said, *(f'createNode transform -n "{end}";\n\tsetAttr ".ty" {at!r};' for end, at in stand.items()), ""]).encode())
        transforms = [node for node in text.nodes.values() if node.type == "transform"]
        said = MaRigBuilder(text).build(graph, transforms)
        self.assertEqual([row for row in said["report"] if row["kind"] != "native"], [])
        return text

    def stand(self, text, ends):
        """Where the nodes *ends* stand as the file is saved."""
        values = MaEval(text)
        return {end: values.world(text.find(end)[0])[13] for end in ends}

    def heights(self, text, ends):
        (dial,) = text.find("dial")
        out = []
        for at in self.DIAL:
            text.put(dial, "at", at)
            out += self.stand(text, ends).values()
        text.put(dial, "at", 0.4)
        return out

    def assertPlays(self, **asked):
        """The scene asked for comes home by its graph and stands as it did, twice over; its programs."""
        ends = asked.get("ends", ("one",))
        text = self.scene(**asked)
        want, stand = self.heights(text, ends), self.stand(text, ends)
        self.assertGreater(max(want) - min(want), 1e-3)
        first = None
        for _lap in (1, 2):
            graph, programs = self.told(text)
            text = self.again(graph, stand)
            for got, stood in zip(self.heights(text, ends), want):
                self.assertAlmostEqual(got, stood, delta=1e-6)
            if first is None:
                first = programs
                self.assertEqual(sum(node.type == "animCurveUU" for node in text.nodes.values()), len(asked.get("curves", (4,))))
        return first

    def test_a_driven_key_within_one_ends_a_program_and_starts_the_next(self):
        """Bug, fixed 2026-12-30: one driven key within a long network, and all of it was baked."""
        before, after = self.assertPlays()
        self.assertEqual([source.get("keyed") for source in before["sources"]], [None])
        (keyed,) = [source for source in after["sources"] if source.get("keyed")]
        self.assertTrue(RigGraph.split_plug(keyed["plug"])[0] == RigGraph.split_plug(before["target"]["plug"])[0] if "plug" in before["target"] else True)
        self.assertEqual(len(keyed["keyed"]["times"]), 4)

    def test_one_a_link_is_one_program_a_link(self):
        self.assertEqual(len(self.assertPlays(curves=(2, 4, 6))), 4)

    def test_what_two_nodes_read_at_two_places_is_told_once(self):
        self.assertEqual(len(self.assertPlays(ends=("one", "two"))), 2)

    def test_one_the_chain_starts_by_is_an_input_s(self):
        (program,) = self.assertPlays(curves=(0,))
        self.assertEqual([bool(source.get("keyed")) for source in program["sources"]].count(True), 1)

    def loops(self, wires, *nodes):
        """A node moved by a person's own MEL that goes round a loop, which *nodes* and *wires* feed,
        as :meth:`assertPlays` tries it: its programs."""
        said = [HEAD, 'createNode transform -n "dial";', '\taddAttr -ci true -k true -sn "at" -ln "at" -dv 0.4 -at "double";', '\tsetAttr -k on ".at";', 'createNode transform -n "one";', *nodes]
        mel = "int $i; float $x = .I[0]; for ($i = 0; $i < 40; $i++) { if ($x > 1.2) $x *= 0.9; else $x += .I[0]; } .O[0] = $x;"
        said += ['createNode expression -n "sums";', '\tsetAttr -k on ".nds";', f'\tsetAttr ".ixp" -type "string" "{mel}";', *(f'connectAttr "{a}" "{b}";' for a, b in (*wires, ("sums.out[0]", "one.ty"))), ""]
        text = MaText.parse("\n".join(said).encode())
        want, stand = self.heights(text, ("one",)), self.stand(text, ("one",))
        self.assertGreater(max(want) - min(want), 1e-3)
        graph, programs = self.told(text)
        self.assertEqual([record["target"] for record in graph["records"] if record["op"] != "program"], ["/one.translate.y"])
        for got, stood in zip(self.heights(self.again(graph, stand), ("one",)), want):
            self.assertAlmostEqual(got, stood, delta=1e-6)
        return programs

    def test_an_expression_node_s_input_may_be_a_driven_key_s(self):
        """Bug, fixed 2026-12-30: a node of a person's own MEL fed by a driven key was baked."""
        (program,) = self.loops((("dial.at", "warp.i"), ("warp.o", "sums.in[0]")), 'createNode animCurveUU -n "warp";', '\tsetAttr ".tan" 18;', f'\tsetAttr -s 4 ".ktv[0:3]" {self.KEYS};')
        self.assertEqual([len(source["keyed"]["times"]) for source in program["sources"]], [4])

    def test_one_may_be_what_math_gives(self):
        """Bug, fixed 2026-12-30: so was one fed by more than one number times another."""
        squared = 'createNode multiplyDivide -n "squared";', '\tsetAttr ".i2" -type "float3" 1 1 1 ;'
        made = self.loops((("dial.at", "squared.i1x"), ("dial.at", "squared.i2x"), ("squared.ox", "sums.in[0]")), *squared)
        self.assertEqual(len(made), 2)


class LongChains(unittest.TestCase):
    """What follows from a chain longer than Python may call down is worked out, and the rig beside it read.
    Added: 2026-12-31"""

    #: A rig the chain has no part in.
    BESIDE = (
        'createNode transform -n "hand";\n\tsetAttr ".tx" 3;\ncreateNode transform -n "prop";\ncreateNode pointConstraint -n "prop_pc" -p "prop";\n'
        'connectAttr "hand.t" "prop_pc.tg[0].tt";\nconnectAttr "prop_pc.ct" "prop.t";\n'
    )
    KEYS = 'createNode animCurveTL -n "keys";\n\tsetAttr ".tan" 2;\n\tsetAttr ".ktv[0:1]"  1 0 24 10;\n'

    def scene(self, *said):
        return MaText.parse("".join((HEAD, self.BESIDE, self.KEYS, *said)).encode())

    def sums(self, links):
        """A keyed number through *links* sums, each one more than the last, into ``end.tx``."""
        said = ['createNode transform -n "start";\ncreateNode transform -n "end";\nconnectAttr "keys.o" "start.tx";\n']
        for at in range(links):
            said.append(f'createNode addDoubleLinear -n "sum{at}";\n\tsetAttr ".i2" 1;\nconnectAttr "{f"sum{at - 1}.o" if at else "start.tx"}" "sum{at}.i1";\n')
        return self.scene(*said, f'connectAttr "sum{links - 1}.o" "end.tx";\n')

    def follows(self, links, *also):
        """*links* transforms, each held to the one before by a constraint, by the plugs *also* of each too."""
        said = ['createNode transform -n "at0";\nconnectAttr "keys.o" "at0.tx";\n']
        for at in range(1, links):
            said.append(f'createNode transform -n "at{at}";\ncreateNode pointConstraint -n "held{at}" -p "at{at}";\nconnectAttr "at{at - 1}.t" "held{at}.tg[0].tt";\nconnectAttr "held{at}.ct" "at{at}.t";\n')
            said += [f'connectAttr "at{at - 1}.{plug}" "held{at}.tg[0].{into}";\n' for plug, into in also]
        return self.scene(*said)

    def test_the_end_of_a_chain_is_worked_out_at_each_frame(self):
        for what, text, end, more in (
            ("math", self.sums(1500), "end", 1500.0),
            ("constraints", self.follows(600), "at599", 0.0),
            ("what each hangs in", self.follows(600, ("pm", "tpm")), "at599", 0.0),
        ):
            with self.subTest(what):
                values, (node,) = MaEval(text), text.find(end)
                for frame, at in ((1.0, 0.0), (24.0, 10.0)):
                    values.go(frame)
                    self.assertAlmostEqual(values.number(node, "translateX"), at + more)
                self.assertEqual(values.loops, set())

    def test_the_rig_beside_a_chain_is_read(self):
        for what, text in (("math", self.sums(130)), ("constraints", self.follows(400))):
            with self.subTest(what):
                records = MaRigReading(MaTextScene(text)).graph()["records"]
                self.assertIn(("blend", "/prop"), [(record["op"], record["target"].get("id") if isinstance(record["target"], dict) else record["target"]) for record in records])

    def test_a_round_on_the_way_is_worked_out_as_by_recursion(self):
        """What follows from itself goes by where it is come into: a chain read from its far end comes in there too."""
        said = [
            'createNode transform -n "start";\ncreateNode transform -n "end";\nconnectAttr "keys.o" "start.tx";\n',
            *(f'createNode addDoubleLinear -n "sum{at}";\n\tsetAttr ".i1" {at};\n\tsetAttr ".i2" 1;\n' for at in range(12)),
            *(f'connectAttr "sum{at}.o" "sum{at + 1}.i1";\n' for at in range(11)),
            'connectAttr "sum7.o" "sum4.i2";\nconnectAttr "sum9.o" "sum2.i2";\nconnectAttr "start.tx" "sum0.i1";\nconnectAttr "sum11.o" "end.tx";\n',
        ]
        told = []
        for deep in (1000, 1, 3, 8):
            with mock.patch.object(MaEval, "DEEP", deep):
                text = self.scene(*said)
                values = MaEval(text)
                told.append((values.number(text.find("end")[0], "translateX"), sorted(text.nodes[uid].name for uid in values.loops)))
        self.assertEqual(told[1:], told[:1] * 3)
        self.assertIn("sum4", told[0][1])


if __name__ == "__main__":
    unittest.main()

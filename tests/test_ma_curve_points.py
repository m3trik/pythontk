# coding=utf-8
"""What a place of a curve moves in a Maya scene (``pointOnCurveInfo``, ``nearestPointOnCurve``,
``arcLengthDimension``): read as Maya plays it, and made as the node it was.

The fixtures are scenes Maya 2025 wrote, with where it put each node on whole frames and between
them. ``ma_curve_points``: a lid (a locator a point, a joint aimed at each), a rope (tangent, normal
and their cross in a ``fourByFourMatrix``), a cable (joints aimed one at the next), the place brought
into a parent's space four ways, and a slider. ``ma_curve_points_found``: the nearest place, its
parameter into a point and into a motion path; a curve read in its own space; lengths."""

import gzip
import json
import math
import os
import tempfile
import unittest

from pythontk.core_utils.engines.rig_graph.rig_model import RigGraph
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_text import MaText

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
CURVE = (
    'createNode transform -n "way";\ncreateNode nurbsCurve -n "wayShape" -p "way";\n'
    '\tsetAttr ".cc" -type "nurbsCurve" 3 2 0 no 3 7 0 0 0 1 2 2 2 5 -8 0 0 -4 3 1 0 -1 2 4 2 -1 8 0 0;\n'
    'createNode pointOnCurveInfo -n "point";\n\tsetAttr ".pr" 0.6;\nconnectAttr "wayShape.ws" "point.ic";\n'
)
#: The nodes that tell a place of a curve, and what a file may hold more or fewer of at home.
TOLD = ("pointOnCurveInfo", "nearestPointOnCurve", "motionPath")


class _Case(unittest.TestCase):
    @classmethod
    def fixture(cls, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as fh:
            scene = MaText.parse(fh.read())
        with gzip.open(os.path.join(FIXTURES, f"{name}.json.gz"), "rt") as fh:
            truth = json.load(fh)
        truth.pop("moved", None)  # by a hand: no frame of what plays
        return scene, truth

    def parse(self, body):
        return MaText.parse((HEAD + CURVE + body).encode())

    def graph(self, scene):
        return RigGraph.from_dict(MaRigReading(MaTextScene(scene)).graph())

    def opaque(self, graph):
        return {str(record.target.get("id") if isinstance(record.target, dict) else record.target): record.provenance for record in graph.records if record.shape == "opaque"}

    def off(self, scene, truth, near=1e-3):
        """``{node: how far it plays from where Maya has it}``, of each that does."""
        values, out = MaEval(scene), {}
        for frame, rows in truth.items():
            values.go(float(frame))
            for name, want in rows.items():
                far = max(abs(a - b) for a, b in zip(values.world(scene.find(name)[0]), want))
                if far > near:
                    out[name] = max(far, out.get(name, 0.0))
        return out

    def count(self, scene):
        """``{type: how many}`` of the nodes that tell a place of a curve."""
        return {kind: sum(node.type == kind for node in scene.nodes.values()) for kind in TOLD}

    def held(self, scene):
        """The transforms of *scene*, by name."""
        return sorted(node.name for node in scene.nodes.values() if node.type == "transform")

    def made_again(self, scene):
        """*scene* with its rig taken out and made of its own graph, as its file says it."""
        graph, reading = self.graph(scene).to_dict(), MaRigReading
        network = {*reading.MATH, *reading.MATRICES, *reading.CONVERSIONS, "motionPath", "aimConstraint", "arcLengthDimension"}
        values, gone, stood = MaEval(scene), {node.id for node in scene.nodes.values() if node.type in network}, []
        for node in (node for node in scene.nodes.values() if scene.is_a(node, "transform") and node.id not in gone):
            for name, turn in (("translate", 1.0), ("rotate", 180.0 / math.pi), ("scale", 1.0)):
                if any(end is not None and end[0].id in gone for end in (values.source(node, name + axis) for axis in "XYZ")):
                    stood.append((node, name[0], [v * turn for v in values.three(node, name)]))
        scene.drop(*gone)
        for node, name, held in stood:  # as a scene that comes home holds each
            scene.put(node, name, *held, kind="double3")
        report = MaRigBuilder(scene).build(graph, [node for node in scene.nodes.values() if scene.is_a(node, "transform")])
        with tempfile.TemporaryDirectory() as folder:
            return MaText.load(scene.write(os.path.join(folder, "again.ma"))), report


class TestScenes(_Case):
    SCENES = ("ma_curve_points", "ma_curve_points_found")

    def test_each_plays_as_maya_does(self):
        for name in self.SCENES:
            with self.subTest(name):
                self.assertEqual(self.off(*self.fixture(name)), {})

    def test_nothing_is_opaque(self):
        for name in self.SCENES:
            with self.subTest(name):
                self.assertEqual(self.opaque(self.graph(self.fixture(name)[0])), {})

    def test_the_graph_is_of_the_schema(self):
        for name in self.SCENES:
            with self.subTest(name):
                for record in self.graph(self.fixture(name)[0]).records:
                    self.assertEqual(RigGraph.OPS[record.key].faults(record) if record.key in RigGraph.OPS else [], [], record.target)


class TestRead(_Case):
    def path(self, body):
        """The one ``transform/path`` of a scene that has *body* beside a curve and a point of it."""
        (record,) = [record for record in self.graph(self.parse(body)).records if record.op == "path"]
        return record

    def test_a_place_straight_into_a_node_is_its_path(self):
        record = self.path('createNode transform -n "held";\nconnectAttr "point.p" "held.t";\n')
        self.assertEqual((record.target, record.name), ({"id": "/held", "channels": ["translate"]}, "point"))
        self.assertEqual(record.params, {"kind": "point", "u": 0.6, "parametric": [0.0, 1.0, 2.0], "follow": False})

    def test_axis_by_axis_too(self):
        record = self.path('createNode transform -n "held";\nconnectAttr "point.px" "held.tx";\nconnectAttr "point.py" "held.ty";\nconnectAttr "point.pz" "held.tz";\n')
        self.assertEqual(record.target, {"id": "/held", "channels": ["translate"]})

    def test_under_a_group_it_counts_that_too(self):
        """As a motion path's: the world's numbers as the node's own channels."""
        held = 'createNode transform -n "over";\n\tsetAttr ".t" 1 2 3;\ncreateNode transform -n "held" -p "over";\n'
        self.assertIs(self.path(held + 'connectAttr "point.p" "held.t";\n').params.get("own"), True)
        through = 'createNode pointMatrixMult -n "into";\nconnectAttr "point.p" "into.ip";\nconnectAttr "{}" "into.im";\nconnectAttr "into.o" "held.t";\n'
        for by in ("held.pim", "over.wim"):
            with self.subTest(by):
                record = self.path(held + through.format(by))
                self.assertEqual((record.target["id"], record.params.get("own")), ("/over/held", None))

    def test_a_share_of_its_range_is_said(self):
        record = self.path('setAttr "point.top" yes;\ncreateNode transform -n "held";\nconnectAttr "point.p" "held.t";\n')
        self.assertIs(record.params["percent"], True)

    def test_a_number_of_it_is_a_measure_of_a_node_of_its_own(self):
        graph = self.graph(self.parse('createNode transform -n "held";\nconnectAttr "point.py" "held.tx";\nconnectAttr "point.ntz" "held.ty";\nconnectAttr "point.nnx" "held.tz";\n'))
        (path,) = [record for record in graph.records if record.op == "path"]
        self.assertEqual((path.target, path.params["follow"]), ({"id": "#point", "channels": ["world"]}, True))
        read = {record.target: {key: record.sources[0].get(key) for key in ("measure", "id", "part")} for record in graph.records if record.op == "linear"}
        self.assertEqual(read, {f"/held.translate.{axis}": {"measure": "place", "id": "#point", "part": part} for axis, part in zip("xyz", ("ty", "mxz", "myx"))})

    def test_a_frame_of_its_tangent_normal_and_cross_is_its_own(self):
        """Not the twelve numbers of it, six of them a cross product's."""
        rows = {0: "point.nt", 1: "point.nn", 2: "side.o", 3: "point.p"}
        wires = "".join(f'connectAttr "{plug}{axis}" "frame.i{row}{column}";\n' for row, plug in rows.items() for column, axis in enumerate("xyz"))
        body = 'createNode vectorProduct -n "side";\n\tsetAttr ".op" 2;\nconnectAttr "point.nt" "side.i1";\nconnectAttr "point.nn" "side.i2";\ncreateNode fourByFourMatrix -n "frame";\n'
        graph = self.graph(self.parse(f'{body}{wires}createNode transform -n "held";\nconnectAttr "frame.o" "held.opm";\n'))
        (matrix,) = [record for record in graph.records if record.op == "matrix"]
        self.assertEqual((matrix.params["expr"], [source["id"] for source in matrix.sources]), ("a", ["#point"]))

    def test_the_nearest_place_reads_what_it_is_nearest_to(self):
        body = 'createNode nearestPointOnCurve -n "near";\nconnectAttr "wayShape.ws" "near.ic";\ncreateNode transform -n "led";\ncreateNode locator -n "ledShape" -p "led";\nconnectAttr "ledShape.wp" "near.ip";\n'
        record = self.path(body + 'createNode transform -n "held";\nconnectAttr "near.p" "held.t";\n')
        self.assertEqual((record.params["kind"], {source["role"]: source["id"] for source in record.sources}), ("nearest", {"curve": "/way", "near": "/led"}))
        self.assertNotIn("u", record.params)

    def test_its_parameter_is_a_measure(self):
        body = 'createNode nearestPointOnCurve -n "near";\nconnectAttr "wayShape.ws" "near.ic";\ncreateNode transform -n "led";\ncreateNode locator -n "ledShape" -p "led";\nconnectAttr "ledShape.wp" "near.ip";\nconnectAttr "near.pr" "point.pr";\n'
        graph = self.graph(self.parse(body + 'createNode transform -n "held";\nconnectAttr "point.p" "held.t";\n'))
        paths = {record.target["id"]: record for record in graph.records if record.op == "path"}
        self.assertEqual(set(paths), {"#near", "/held"})
        self.assertEqual(paths["/held"].params["u"], {"plug": "/point.parameter"})
        (read,) = [record.sources[0] for record in graph.records if record.op == "linear"]
        self.assertEqual({key: read[key] for key in ("measure", "id")}, {"measure": "parameter", "id": "#near"})


class TestMadeAgain(_Case):
    """Each scene with its rig made anew of its own graph: as Maya played it, with the nodes it had."""

    def test_as_the_nodes_it_was(self):
        for name in TestScenes.SCENES:
            with self.subTest(name):
                scene, truth = self.fixture(name)
                count, held = self.count(scene), self.held(scene)
                again, report = self.made_again(scene)
                self.assertEqual(report.get("failed") or [], [])
                self.assertEqual(self.count(again), count)
                self.assertEqual(self.held(again), held)  # a dimension is the shape of the transform it was
                self.assertEqual(self.off(again, truth), {})


if __name__ == "__main__":
    unittest.main()

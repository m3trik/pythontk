# coding=utf-8
"""What follows a curve in a Maya scene: read as Maya plays it, keys and all, and made as
Maya's own command makes one.

The fixture (``ma_paths``) is a scene Maya 2025 wrote, with where it put each node: each axis
down the curve and up, either way round; each up control; a curve that is moved, closed or
driven along; a node that keeps its own turn, one in a group, a joint; and what few apps hold: a
bank, a twist set, keyed or driven, the curve's own normal for up, and a ``uValue`` that counts
the curve's spans, even ones or not, on a closed curve, a polyline and one a skin bends."""

import gzip
import json
import math
import os
import tempfile
import unittest

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_paths")


def held(name):
    """The scene Maya wrote that is kept as *name*, and where it put each node."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "held.ma")
        with gzip.open(name + ".ma.gz", "rb") as packed, open(path, "wb") as plain:
            plain.write(packed.read())
        text = ptk.MaText.load(path)
    with gzip.open(name + ".json.gz", "rt", encoding="utf-8") as told:
        return text, json.load(told)


class TestOverItsOwn(unittest.TestCase):
    """Paths wired by hand into the offset parent matrix of what rides them (``ma_paths_over``):
    each node keeps channels and keys of its own beneath, which a path of its own channels would
    take from it."""

    @classmethod
    def setUpClass(cls):
        cls.text, cls.truth = held(FIXTURE + "_over")
        cls.records = MaRigReading(ptk.MaTextScene(cls.text)).graph()["records"]
        cls.over = {record["target"]["id"].rsplit("/", 1)[-1]: record for record in cls.records if record["op"] == "matrix"}
        cls.paths = {record["target"]["id"]: record for record in cls.records if record["op"] == "path"}

    def test_every_node_plays_where_maya_puts_it(self):
        values = ptk.MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(node=name, frame=frame):
                    got = values.world(self.text.find(name)[0])
                    self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 2e-3)  # a bank's turn, at the end of its own place

    def test_each_is_a_path_and_a_matrix_that_reads_where_it_is(self):
        """Added: 2026-12-23. A path into a matrix was read as a drive of no known kind, and its node baked."""
        self.assertEqual({record["op"] for record in self.records}, {"path", "matrix"})
        self.assertEqual(set(self.over), {"rider", "parts", "slid", "canted", "carried", "towed", "upped", "banked", "part", "over", "hook"})
        for name, record in self.over.items():
            with self.subTest(name):
                self.assertEqual(record["target"]["channels"], ["offset_parent"])
                (path,) = [self.paths[source["id"]] for source in record["sources"] if str(source.get("id")).startswith("#")]
                self.assertEqual(path["target"]["channels"], ["world"])
                self.assertEqual(path["params"]["follow"], name not in ("slid", "canted"))
                self.assertEqual(len(path["params"]["u"]["keys"]["times"]), 2)

    def test_what_stands_between_the_two_is_the_matrixs(self):
        """A parent, a share, a turn beside the path's."""
        told = {name: record["params"]["expr"] for name, record in self.over.items()}
        self.assertEqual((told["rider"], told["carried"], told["towed"], told["part"]), ("a", "a * inverse(b)", "a * b * inverse(a)", "blend(k0, a, b)"))
        self.assertEqual(told["canted"], "k0 * a")  # a turn nothing drives: the matrix it is
        turn = ptk.MaMatrix.rotation([math.radians(v) for v in (15, 0, 40)])
        self.assertTrue(all(abs(a - b) < 1e-9 for a, b in zip(self.over["canted"]["params"]["constants"][0], turn)))

    def test_the_markers_maya_draws_along_a_path_are_no_nodes(self):
        """Bug, fixed 2026-12-24: each key of a path landed as an empty more, and was told."""
        values = ptk.MaEval(self.text)
        nodes = ptk.MaNodes(values, [self.text.nodes[uid] for uid in self.text.roots])
        self.assertEqual([held.path for held in nodes.nodes.values() if "positionMarker" in held.path], [])
        self.assertNotIn("positionMarker", " ".join(ptk.MaUnread(self.text, values).sentences()))

    def test_one_two_nodes_ride_is_a_path_of_each(self):
        """The one's channels are the path's; the other's are its own."""
        self.assertEqual(self.paths["/plain"]["target"]["channels"], ["translate", "rotate"])
        self.assertEqual([record["name"] for record in self.paths.values()].count("both_ride"), 2)

    def test_the_schema_holds_them(self):
        graph = MaRigReading(ptk.MaTextScene(self.text)).graph()
        self.assertEqual(ptk.RigGraph.from_dict(graph).problems(), [])


class TestUnderAGroup(unittest.TestCase):
    """Paths whose node, whose curve, or both hang under a group sized unevenly and turned, or mirrored,
    one that plays its size and turn too (``ma_hung_paths``)."""

    def setUp(self):
        self.text, self.truth = held(os.path.join(os.path.dirname(FIXTURE), "ma_hung_paths"))
        self.truth.pop("moved")

    def read(self):
        graph = MaRigReading(ptk.MaTextScene(self.text)).graph()
        return graph, {record["target"]["id"].rsplit("/", 1)[-1]: record for record in graph["records"] if record["op"] == "path"}

    def stand(self):
        values = ptk.MaEval(self.text)
        for frame, nodes in self.truth.items():
            values.go(float(frame))
            for name, want in nodes.items():
                with self.subTest(node=name, frame=frame):
                    self.assertLess(max(abs(a - b) for a, b in zip(values.world(self.text.find(name)[0]), want)), 1e-3)

    def test_each_plays_where_maya_puts_it(self):
        self.stand()

    def test_it_gives_its_nodes_own_channels_and_goes_home_so(self):
        """Bug, fixed 2026-12-26: a motion path knows nothing of what its node hangs in, so where it is on
        the curve is told in there. No record said that, and it was baked."""
        graph, paths = self.read()
        self.assertEqual([record["op"] for record in graph["records"] if record["op"] != "path"], [])
        self.assertEqual({name for name, record in paths.items() if record["params"].get("own")}, {f"{kind}_{way}" for kind in ("runs", "slides") for way in ("own", "both", "mir", "mio", "far")} | {"runs_live", "runs_banked"})
        values = ptk.MaEval(self.text)
        stood = {name: [values.three(self.text.find(name)[0], what) for what in ("translate", "rotate")] for name in paths}
        self.text.drop(*[node.id for node in self.text.nodes.values() if node.type in ("motionPath", "addDoubleLinear")])  # the second by its pivot
        for name, (place, turn) in stood.items():
            self.text.put(self.text.find(name)[0], "translate", *place, kind="double3")
            self.text.put(self.text.find(name)[0], "rotate", *map(math.degrees, turn), kind="double3")
        said = MaRigBuilder(self.text).build(graph, list(self.text.nodes.values()))
        self.assertEqual(([entry for entry in said["report"] if entry["severity"] == "error"], said["baked"]), ([], []))
        self.assertEqual({name: record["params"].get("own") for name, record in self.read()[1].items()}, {name: record["params"].get("own") for name, record in paths.items()})
        self.stand()

    def test_it_counts_its_group_wherever_that_stands(self):
        """Bug, fixed 2026-12-26: one whose group stood at the origin was told in the world, true
        until the group is moved. With a landed rig's root turned it was a path on top of what its node
        hangs in, which no node of Maya's says, and was baked."""
        text, _truth = held(FIXTURE)
        records = MaRigReading(ptk.MaTextScene(text)).graph()["records"]
        hung = {record["target"]["id"]: record["params"].get("own", False) for record in records if record["op"] == "path"}
        self.assertEqual({node_id for node_id, own in hung.items() if own}, {node_id for node_id in hung if node_id.count("/") > 1})
        self.assertIn("/holder/kid", hung)

    def test_a_lean_told_in_a_group_is_the_worlds_again(self):
        """Bug, fixed 2026-12-26: a lean goes by a bend, one over a length. A curve told in a sized
        group has its lengths there, so its *Bank Scale* is so much less; read as the world's, the
        node leaned by that much less again."""
        text = ptk.MaText.parse(
            b"""//Maya ASCII 2025 scene
            createNode transform -n "sized";
                setAttr ".s" -type "double3" 2 2 2;
            createNode transform -n "car" -p "sized";
            createNode transform -n "way";
            createNode nurbsCurve -n "wayShape" -p "way";
                setAttr ".cc" -type "nurbsCurve" 3 1 0 no 3 6 0 0 0 1 1 1 4 0 0 0 4 0 6 9 0 6 14 0 0;
            createNode transformGeometry -n "seen";
            createNode motionPath -n "ride";
                setAttr ".fm" yes;
                setAttr ".f" yes;
                setAttr ".b" yes;
                setAttr ".bs" 3;
                setAttr ".u" 0.4;
            connectAttr "wayShape.ws" "seen.ig";
            connectAttr "sized.wim" "seen.txf";
            connectAttr "seen.og" "ride.gp";
            connectAttr "ride.ac" "car.t";
            connectAttr "ride.r" "car.r";
            """
        )
        record = lambda: next(record for record in MaRigReading(ptk.MaTextScene(text)).graph()["records"] if record["op"] == "path")  # noqa: E731
        told, values = record(), ptk.MaEval(text)
        self.assertEqual((told["params"].get("own"), told["params"]["bank"]["scale"]), (None, 6.0))
        stood = values.world(text.find("car")[0])
        text.drop(*[text.find(name)[0].id for name in ("ride", "seen")])
        landing = ptk.RigLanding(None, landed={"/sized/car": {}})
        said = MaRigBuilder(text).build({"nodes": MaRigReading(ptk.MaTextScene(text)).graph()["nodes"], "records": [told]}, list(text.nodes.values()), landing=landing)
        self.assertEqual(said["baked"], [])
        self.assertEqual(record()["params"]["bank"], told["params"]["bank"])
        self.assertLess(max(abs(a - b) for a, b in zip(ptk.MaEval(text).world(text.find("car")[0]), stood)), 1e-6)

    def test_a_place_wired_whole_is_worked_out(self):
        """Bug, fixed 2026-12-27: a node a motion path places by its three numbers wired as one was said
        to stand still, only Maya knowing what moves it, while it played."""
        text = ptk.MaText.parse(
            b"""//Maya ASCII 2025 scene
            createNode transform -n "car";
            createNode transform -n "way";
            createNode nurbsCurve -n "wayShape" -p "way";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 4 0 0;
            createNode motionPath -n "ride";
                setAttr ".fm" yes;
                setAttr ".u" 0.5;
            connectAttr "wayShape.ws" "ride.gp";
            connectAttr "ride.ac" "car.t";
            """
        )
        values = ptk.MaEval(text)
        self.assertAlmostEqual(values.world(text.find("car")[0])[12], 2.0, places=9)
        self.assertEqual(ptk.MaUnread(text, values).sentences(), [])

    def test_what_reads_how_far_one_that_rolls_by_that_runs_is_in_no_loop(self):
        """Bug, fixed 2026-12-29: a path's still ``uValue`` led its own roll by a driven key, so what else read
        it was said to follow from itself, and was baked. Where its roll was asked for before it was (as what gives
        still numbers is), it rolled by none until the next frame, and what rides it was baked."""
        text = ptk.MaText.parse(
            b"""//Maya ASCII 2025 scene
            createNode transform -n "reads";
            createNode transform -n "car";
            createNode transform -n "way";
            createNode nurbsCurve -n "wayShape" -p "way";
                setAttr ".cc" -type "nurbsCurve" 1 1 0 no 3 2 0 1 2 0 0 0 4 0 0;
            createNode animCurveUA -n "rolls";
                setAttr -s 2 ".ktv[0:1]"  0 0 1 90;
            createNode motionPath -n "ride";
                setAttr ".fm" yes;
                setAttr ".f" yes;
                setAttr ".u" 0.5;
            connectAttr "wayShape.ws" "ride.gp";
            connectAttr "ride.u" "rolls.i";
            connectAttr "rolls.o" "ride.ft";
            connectAttr "ride.ac" "car.t";
            connectAttr "ride.r" "car.r";
            connectAttr "ride.u" "reads.tx";
            """
        )
        for first, plug in (("reads", "worldMatrix[0]"), ("car", "worldMatrix[0]"), ("rolls", "output")):
            with self.subTest(first=first):
                values = ptk.MaEval(text)
                values.get(text.find(first)[0], plug)
                self.assertAlmostEqual(math.degrees(values.number(text.find("ride")[0], "frontTwist")), 45.0, places=6)
                self.assertEqual((values.loops, *(round(values.world(text.find(name)[0])[12], 9) for name in ("reads", "car"))), (set(), 0.5, 2.0))


class TestMayasOwn(unittest.TestCase):
    #: What each says beyond a share of its curve's length.
    MORE = {
        "param": ["parametric"], "dialed": ["parametric"], "lap": ["parametric"], "corners": ["parametric"], "bent": ["parametric"],
        "bank": ["bank"], "banked": ["bank"], "twist": ["twist"], "spun": ["twist"], "spun_bone": ["twist"],
    }  # fmt: skip

    @classmethod
    def setUpClass(cls):
        cls.text, cls.truth = held(FIXTURE)
        cls.graph = MaRigReading(ptk.MaTextScene(cls.text)).graph()
        cls.records = {record["target"]["id"].rsplit("/", 1)[-1]: record for record in cls.graph["records"] if record["op"] == "path"}

    def test_every_node_plays_where_maya_puts_it(self):
        values = ptk.MaEval(self.text)
        for name, frames in self.truth.items():
            for frame, want in frames.items():
                with self.subTest(node=name, frame=frame):
                    values.go(float(frame))
                    got = values.world(self.text.find(name)[0])
                    self.assertLess(ptk.RigVerify.worst(abs(a - b) for a, b in zip(got, want)), 1e-3)

    def test_one_told_by_its_curves_knots_holds_past_its_ends(self):
        """Bug, fixed 2026-12-26: its curve's last span ran on, so what rode it stood meters off and was keyed
        there. Maya holds it at the end it passed (measured in Maya 2025, on a closed curve too)."""
        text, _truth = held(FIXTURE)
        node, path = text.find("dialed")[0], text.find("motionPath21")[0]
        stood = {}
        for place in (-5.0, 0.0, 3.0, 9.0):  # of a curve whose knots go from 0 to 3
            text.put(path, "uValue", place)
            stood[place] = ptk.MaEval(text).world(node)
        self.assertEqual((stood[-5.0], stood[9.0]), (stood[0.0], stood[3.0]))
        self.assertNotEqual(stood[0.0], stood[3.0])

    def test_each_is_one_record_and_nothing_else(self):
        """What Maya puts between the path and the node, for its pivot, is the path's."""
        self.assertEqual(set(self.records), set(self.truth))
        self.assertEqual([record["op"] for record in self.graph["records"] if record["op"] != "path"], ["skin"])  # the bent curve's

    def test_a_keyed_place_is_its_keys_and_a_dialed_one_its_dial(self):
        for name, record in self.records.items():
            u = record["params"]["u"]
            with self.subTest(name):
                if name == "driven":
                    self.assertEqual(u, {"plug": "/ctl.along"})
                elif not isinstance(u, dict):
                    self.assertAlmostEqual(u, {"parked": 0.4, "dialed": 1.1, "bent": 1.7}[name])
                else:
                    self.assertEqual(len(u["keys"]["times"]), 2)

    def test_its_axes_and_its_up_are_said_as_an_aims_are(self):
        said = {name: record["params"] for name, record in self.records.items()}
        self.assertEqual((said["facing"]["front_axis"], said["invert"]["front_axis"]), ([0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]))
        self.assertEqual((said["plain"]["up_axis"], said["upinv"]["up_axis"]), ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]))
        self.assertEqual(said["sideup"]["up_ref"], {"kind": "axis", "vector": [1.0, 0.0, 0.0]})
        self.assertEqual(said["obj"]["up_ref"], {"kind": "object", "role": "up"})
        self.assertEqual(said["turnup"]["up_ref"], {"kind": "object_axis", "role": "up", "axis": [0.0, 0.0, 1.0]})
        self.assertNotIn("front_axis", said["still"])
        self.assertEqual(self.records["still"]["target"]["channels"], ["translate"])

    def test_only_a_persons_name_is_one(self):
        self.assertEqual({name: record["name"] for name, record in self.records.items() if record.get("name")}, {"kid": "ride"})

    def test_what_it_does_beyond_is_said_in_numbers(self):
        for name, record in self.records.items():
            with self.subTest(name):
                self.assertEqual([word for word in ("parametric", "bank", "twist") if word in record["params"]], self.MORE.get(name, []))
        said = {name: record["params"] for name, record in self.records.items()}
        self.assertEqual(said["dialed"]["parametric"], [0.0, 0.5, 2.0, 3.0])  # where each span begins
        self.assertEqual(said["lap"]["parametric"], [float(k) for k in range(9)])
        self.assertEqual(said["banked"]["bank"], {"scale": 60.0, "limit": 40.0})
        self.assertEqual((said["spun"]["twist"]["side"], said["spun"]["twist"]["up"]), (-25.0, {"plug": "/ctl.lean"}))
        self.assertEqual([round(v, 6) for v in said["spun"]["twist"]["front"]["keys"]["values"]], [0.0, 200.0])
        self.assertEqual(said["normal"]["up_ref"], {"kind": "normal"})


if __name__ == "__main__":
    unittest.main()

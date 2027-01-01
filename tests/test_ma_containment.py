# !/usr/bin/python
# coding=utf-8
"""A fault nobody foresaw costs the one owner it was met at in a scene file (``ptk.Containment``): a
driver of its rig, a mesh, a skin, a material, a node it plays, a statement as it is written."""

import gzip
import logging
import os
import tempfile
import unittest
from unittest import mock

import pythontk as ptk
from pythontk.file_utils.ma_file.ma_landing import MaLanding
from pythontk.file_utils.ma_file.ma_materials import MaMaterials
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_rigging import MaRigBuilder
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaMesh

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


class Slip(AttributeError):
    """A slip of the code's own."""


def slipping(owner, method, name_of):
    """*method* of the class *owner*, raising for the first argument *name_of* gives True of."""
    held = getattr(owner, method)

    def run(self, first, *args, **kwargs):
        if name_of(self, first):
            raise Slip(method)
        return held(self, first, *args, **kwargs)

    return mock.patch.object(owner, method, run)


class _Contained(unittest.TestCase):
    def setUp(self):
        held = mock.patch.object(ptk.Containment, "strict", False)
        held.start()
        self.addCleanup(held.stop)
        logging.getLogger("pythontk").setLevel(logging.ERROR)
        self.addCleanup(logging.getLogger("pythontk").setLevel, logging.NOTSET)


class AStillNumber(_Contained):
    """One wire of math nothing moves that is not worked out: it stays, and every other number lands."""

    BODY = "".join(
        f'createNode transform -n "{name}";\ncreateNode multDoubleLinear -n "of_{name}";\n\tsetAttr ".i1" {number};\n\tsetAttr ".i2" 2;\nconnectAttr "of_{name}.o" "{name}.tx";\n'
        for name, number in (("a", 2), ("b", 3))
    )

    def test_a_wire_costs_itself(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = os.path.join(folder.name, "still.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(f'//Maya ASCII 2025 scene\nrequires maya "2025";\n{self.BODY}')
        with slipping(ptk.MaStill, "_number", lambda self, start: start[0].name == "of_a"), mock.patch.object(ptk.MaReading.logger, "warning") as said:
            reading = ptk.MaReading(path)
        a, b = (reading.text.find(name)[0] for name in "ab")
        self.assertEqual((list(a.sources), list(b.sources), reading.values.get(b, "translateX")), (["translateX"], [], 6.0))
        self.assertEqual([call.args[0] for call in said.call_args_list], ["What of_a.output gives a.translateX could not be worked out: it stays wired (Slip: _number)."])


class ARigRead(_Contained):
    """One driver of a scene unread: the rest of its rig is read, planned and built."""

    def scene(self, name):
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as held:
            return MaTextScene(ptk.MaText.parse(held.read()))

    def plan(self, scene):
        graph = ptk.RigGraph.from_dict(MaRigReading(scene).graph())
        self.assertEqual(graph.problems(), [])
        built = ptk.RigPlanner.plan(graph, ptk.RigCapability.from_dict(MaRigBuilder.capability())).build
        return graph, {part for record_id in built for part in graph.record(record_id).driven_parts()}

    def lost(self, name, reader, node):
        """The parts no record drives once *reader* fails for *node*, and the graph then."""
        _graph, whole = self.plan(self.scene(name))
        with slipping(MaRigReading, reader, lambda self, one: (self.scene.name(one) if reader != "_read_wire" else f"{self.scene.name(one[0])}.{one[1]}") == node):
            graph, left = self.plan(self.scene(name))
        self.assertEqual(graph.coverage()["unaccounted"], 0)
        self.assertLessEqual(left, whole)
        unread = [record for record in graph.records if record.params.get("unread")]
        self.assertEqual({record.params["unread"] for record in unread}, {f"Slip: {reader}"})
        return whole - left

    def test_a_constraint_costs_what_it_holds(self):
        self.assertEqual({part.rsplit("/", 1)[-1] for part in self.lost("ma_mirrored_limb", "_read_blend", "reach_b_pointConstraint1")}, {"reach_b"})

    def test_a_handle_costs_its_chain(self):
        self.assertEqual({part.rsplit("/", 1)[-1] for part in self.lost("ma_mirrored_limb", "_read_ik", "arm_ik")}, {"up_ik", "lo_ik", "hand_ik"})

    def test_each_other_driver_costs_what_it_moves(self):
        for reader, node, parts in (
            ("_read_aim", "aim_aimConstraint1", {"/aim"}),
            ("_read_motion_path", "motionPath2", {"/rides"}),
            ("_read_expression", "e2", {"/ex2", "/e2.O"}),
            ("_read_driven_key", "sdk_rotateX", {"/sdk"}),
            ("_read_wire", "gapped.gap", {"/gapped.gap"}),
        ):
            with self.subTest(reader):
                self.assertEqual(self.lost("ma_units", reader, node), parts)


class AFileRead(_Contained):
    def laid(self, name):
        """The path of the scene *name*, laid out where a reading can open it."""
        path = os.path.join(ptk.TempArtifacts("ptk_containment").dir_path(), f"{name}.ma")
        with gzip.open(os.path.join(FIXTURES, f"{name}.ma.gz"), "rb") as held, open(path, "wb") as laid:
            laid.write(held.read())
        return path

    def test_a_mesh_costs_that_one(self):
        path = self.laid("ma_units")
        points = lambda reading: {held.name: len(reading.nodes.mesh(uid).points) for uid, held in reading.nodes.nodes.items() if held.shaped}  # noqa: E731
        whole = points(ptk.MaReading(path))
        of = MaMesh.of

        def slips(values, shape):
            if shape.name == "ex2Shape":
                raise Slip("of")
            return of(values, shape)

        with mock.patch.object(MaMesh, "of", slips):
            reading = ptk.MaReading(path)
            reading.unread()  # what the log says of the file reads each mesh too
            left = points(reading)
        self.assertTrue(whole["ex2"])
        self.assertEqual(left, dict(whole, ex2=0))

    def test_a_skin_costs_that_one(self):
        path = self.laid("ma_units")
        self.assertTrue(ptk.MaReading(path).nodes.skins)
        with mock.patch("pythontk.file_utils.ma_file.ma_nodes.MaSkin", side_effect=Slip("skin")):
            reading = ptk.MaReading(path)
        self.assertFalse(reading.nodes.skins)
        self.assertEqual(list(reading.faults.left.values()), ["Slip: skin"])

    def test_what_plays_of_a_material_costs_that_one(self):
        path = self.laid("ma_driven_maps")
        whole = ptk.MaReading(path).replays()["materials"]
        name = sorted(whole)[0]
        with slipping(MaMaterials, "reading", lambda _self, shader: shader.name == name):
            left = ptk.MaReading(path).replays()["materials"]
        self.assertEqual(sorted(left), sorted(whole)[1:])

    def test_a_material_a_rig_drives_costs_no_rig(self):
        path = self.laid("ma_driven_maps")
        whole = ptk.MaReading(path).graph()
        with slipping(MaMaterials, "reading", lambda *_given: True):
            self.assertEqual(len(ptk.MaReading(path).graph()["records"]), len(whole["records"]))

    def test_what_a_rig_drives_past_the_tree_costs_its_own_owner(self):
        """Bug: a fault in what one light, camera, mesh or material tells the rig left the
        whole rig out. Fixed: 2026-12-27"""
        from pythontk.file_utils.ma_file.ma_cameras import MaCameras
        from pythontk.file_utils.ma_file.ma_lights import MaLights
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        def driven(path):
            records = ptk.MaReading(path).graph()["records"]
            return {held if isinstance(held, str) else held["id"] for held in (record["target"] for record in records)}

        for name, owner, slip in (
            ("ma_driven_maps", "/iris.", (MaMaterials, "gains", lambda _self, shader: shader.name == "iris")),
            ("ma_driven_maps", "/iris.", (MaMaterials, "driven", lambda _self, shader: shader.name == "iris")),
            ("ma_driven_maps", "/spot.", (MaLights, "stated", lambda _self, node: node.name == "spot")),
            ("ma_driven_shapes", "/keyed.", (MaNodes, "shapes", lambda self, uid: self.nodes[uid].name == "keyed")),
            ("ma_driven_shapes", "/keyed.", (MaNodes, "numbers", lambda self, uid: self.nodes[uid].name == "keyed")),
        ):
            path = self.laid(name)
            whole = driven(path)
            self.assertTrue([held for held in whole if held.startswith(owner)])
            with self.subTest(slip=slip[1]), slipping(*slip):
                self.assertLessEqual({held for held in whole if not held.startswith(owner)}, driven(path))
        path = self.laid("ma_driven_maps")
        with mock.patch.object(MaCameras, "stated", side_effect=Slip("stated")):
            self.assertIn("/iris.baseColor.uv.offset.x", driven(path))

    #: A lead with keys, and three that follow it through a node each, the last with keys of its own beside.
    FOLLOWED = """//Maya ASCII 2025 scene
requires maya "2025";
createNode transform -n "lead";
createNode animCurveTL -n "lead_tx";
	setAttr -s 2 ".ktv[0:1]"  1 0 5 8;
connectAttr "lead_tx.o" "lead.tx";
createNode transform -n "a";
createNode transform -n "b";
createNode transform -n "c";
createNode animCurveTL -n "c_ty";
	setAttr -s 2 ".ktv[0:1]"  1 0 5 3;
connectAttr "c_ty.o" "c.ty";
""" + "".join(
        f"""createNode multDoubleLinear -n "by_{name}";
	setAttr ".i2" 2;
connectAttr "lead.tx" "by_{name}.i1";
connectAttr "by_{name}.o" "{name}.tx";
"""
        for name in "abc"
    )

    def followed(self):
        """A reading of :attr:`FOLLOWED`."""
        path = os.path.join(ptk.TempArtifacts("ptk_containment").dir_path(), "followed.ma")
        with open(path, "w", encoding="utf-8") as laid:
            laid.write(self.FOLLOWED + "// End of followed.ma\n")
        return ptk.MaReading(path)

    def test_a_key_that_is_no_number_costs_that_key(self):
        """Bug: one at no time failed the whole file, and one of no value too as C++ on Windows spells it. Fixed: 2026-12-31"""
        whole = self.followed()
        plays = lambda reading: {reading.nodes.nodes[uid].name: {prop: {axis: (curve.times.tolist(), curve.values.tolist()) for axis, curve in axes.items()} for prop, axes in moves.items()} for uid, moves in reading.nodes.curves().items()}  # noqa: E731
        want = plays(whole)
        for keys in ("1 0 3 -nan(ind) 5 3", "1 0 1.#INF 7 5 3", "1 0 nan 7 5 3"):
            with self.subTest(keys), mock.patch.object(AFileRead, "FOLLOWED", self.FOLLOWED.replace('-s 2 ".ktv[0:1]"  1 0 5 3', f'-s 3 ".ktv[0:2]"  {keys}')):
                reading = self.followed()
                self.assertEqual((plays(reading), reading.faults.left), (want, {}))
                self.assertIn("1 curve (c_ty) plays without the keys whose time or value the file has as no number (1 of 3).", reading.unread())
        self.assertEqual(whole.unread(), [])

    def test_what_plays_of_a_node_costs_that_one(self):
        """Bug: a fault in working out what one node plays failed the whole file. Fixed: 2026-12-27"""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        def plays(reading):
            return {reading.nodes.nodes[uid].name: {prop: {axis: curve.values.tolist() for axis, curve in axes.items()} for prop, axes in moves.items()} for uid, moves in reading.nodes.curves().items()}

        whole = plays(self.followed())
        self.assertEqual(set(whole), {"lead", "a", "b", "c"})
        for slip in (
            (MaNodes, "carried", lambda self, uid: self.nodes[uid].name == "c"),  # as its channels are gone through
            (MaNodes, "_stand", lambda _self, held: held.name == "c"),  # and as it is sampled
        ):
            with self.subTest(slip=slip[1]), slipping(*slip):
                reading = self.followed()
                self.assertEqual(plays(reading), {name: moves for name, moves in whole.items() if name != "c"})
                self.assertEqual(len(reading.faults.left), 1)

    def test_what_a_rig_plays_of_a_node_costs_that_one(self):
        """As the one above, of what is worked out once a rig was not built."""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        def asked(*slip):
            reading = self.followed()
            reading.nodes.rigged = lambda node, plug: f"/{node.name}" if node.name in "abc" and plug == "translateX" else None
            with slipping(*slip) if slip else mock.MagicMock():
                told = reading.nodes.play_solves()
            return {reading.nodes.nodes[uid].name: names for uid, names in told.items()}, reading

        whole, _reading = asked()
        self.assertEqual(set(whole), {"a", "b", "c"})
        told, reading = asked(MaNodes, "_stand", lambda _self, held: held.name == "c")
        self.assertEqual(set(told), {"a", "b"})
        held = next(uid for uid, node in reading.nodes.nodes.items() if node.name == "c")
        self.assertEqual({prop: list(axes) for prop, axes in reading.nodes.curves()[held].items()}, {"translate": [1]})  # its own keys

    def test_what_a_node_draws_costs_that_one(self):
        """Bug: a fault in telling what one node draws failed the whole file. Fixed: 2026-12-27"""
        from pythontk.file_utils.ma_file.ma_nodes import MaNodes

        path = self.laid("ma_units")
        kinds = lambda: {held.name: held.kind for held in ptk.MaReading(path).nodes.nodes.values()}  # noqa: E731
        whole = kinds()
        self.assertEqual(whole["ex2"], "Mesh")
        with slipping(MaNodes, "worn", lambda _self, shape: shape.name == "ex2Shape"):
            self.assertEqual(kinds(), {**whole, "ex2": "Null"})

    def test_a_material_costs_that_one(self):
        path = self.laid("ma_driven_maps")
        whole = ptk.MaReading(path).materials()
        name = whole["materials"][0]["name"]
        with slipping(MaMaterials, "entry", lambda _self, shader: shader.name == name):
            reading = ptk.MaReading(path)
            left = reading.materials()
        self.assertEqual(left["materials"], whole["materials"][1:])
        self.assertEqual(left["scene_materials"], whole["scene_materials"])  # each still arrives, plain
        self.assertEqual(list(reading.faults.left.values()), ["Slip: entry"])


class AFileWritten(_Contained):
    """What a sender states of two lamps, one of them hidden."""

    def land(self, *slip):
        """``(the light under each lamp, whether the first shows)`` of a file stated again until it meets no fault."""
        light = {"type": "SphereLight", "color": [1.0, 1.0, 1.0], "intensity": 1.0}
        faults = ptk.Containment()

        def state():
            scene = ptk.MaText.new()
            lamps = {name: [scene.make("transform", name)] for name in ("lamp", "lantern")}
            MaLanding(scene, lamps, faults=faults).land({"lights": [{"path": [name], "light": light} for name in lamps]}, shown={"lamp": 0})
            return scene

        with slipping(*slip) if slip else mock.MagicMock():
            scene = faults.whole(state)
        drawn = {name: [scene.nodes[uid].type for uid in scene.find(name)[0].children] for name in ("lamp", "lantern")}
        return drawn, scene.find("lamp")[0].values.get("visibility", True)

    def test_a_light_costs_that_one(self):
        self.assertEqual(self.land(), ({"lamp": ["pointLight"], "lantern": ["pointLight"]}, False))
        drawn, shown = self.land(MaLanding, "_light", lambda _self, node: node.name == "lamp")
        self.assertEqual((drawn["lantern"], shown), (["pointLight"], False))
        self.assertNotIn("pointLight", drawn["lamp"])

    def test_keys_that_cannot_be_written_cost_their_own_node(self):
        """Bug: a fault in one node's keys sent every node's without. Fixed: 2026-12-27"""
        rows = ptk.KeyCurve(keys=[ptk.CurveKey(1.0, 0.0), ptk.CurveKey(9.0, 0.0)]).to_dict()
        shows = {"own": [[1.0, 1], [5.0, 0]]}
        lamp = lambda _self, node: node.name.startswith("lamp")  # noqa: E731
        for what, said, broken, plug in (
            ("a hand's", {"keys": {"translateX": rows}}, (MaLanding, "_family", lamp), "translateX"),
            ("an attribute's", {"keys": {"dial": rows}}, (ptk.MaText, "part_of", lamp), "dial"),
            ("a shot's", {"shots": {"channels": {name: {"dial": {"value": 0.0, "keys": [[1.0, 0.0], [9.0, 2.0]]}} for name in ("lamp", "lantern")}}},
             (ptk.MaText, "lacks", lamp), "dial"),
            ("what shows", {"shown": shows}, (ptk.MaText, "run", lamp), "visibility"),
        ):
            faults = ptk.Containment()

            def state():
                scene = ptk.MaText.new()
                lamps = {name: [scene.make("transform", name)] for name in ("lamp", "lantern")}
                for (node,) in lamps.values() if "keys" in said else ():  # a shot's gives its own
                    scene.give(node, "dial", 0.0)
                held = {word: {name: value for name in lamps} if word != "shots" else value for word, value in said.items()}
                shots = held.pop("shots", None)
                MaLanding(scene, lamps, faults=faults).land({"shots": shots} if shots else {}, **held)
                return scene

            with self.subTest(what=what):
                scene = faults.whole(state)
                self.assertEqual([plug in scene.find(name)[0].sources for name in ("lamp", "lantern")], [True, True])
                with slipping(*broken):
                    scene = faults.whole(state)
                self.assertEqual([plug in scene.find(name)[0].sources for name in ("lamp", "lantern")], [False, True], faults.left)

    def test_one_kind_of_statement_costs_that_kind(self):
        self.assertEqual(self.land(MaLanding, "_visibility", lambda *_given: True), ({"lamp": ["pointLight"], "lantern": ["pointLight"]}, True))

    def test_a_writer_that_states_its_file_once_raises(self):
        scene = ptk.MaText.new()
        lamp = scene.make("transform", "lamp")
        with slipping(MaLanding, "_light", lambda *_given: True), self.assertRaises(Slip):
            MaLanding(scene, {"lamp": [lamp]}).land({"lights": [{"path": ["lamp"], "light": {}}]})


if __name__ == "__main__":
    unittest.main()

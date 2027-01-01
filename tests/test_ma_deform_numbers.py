# !/usr/bin/python
# coding=utf-8
"""A number of a deformer that something drives (``MaDeformNumbers``), a channel of the node that
draws the mesh as a blend shape's weight is: the record of what sets it, one built onto it, and
what is said of a number no record tells. That Maya and the other app move the same file the same way is
held by that host's ``test_ma_deforms.py``, on the same scenes."""

import gzip
import json
import math
import os
import tempfile
import unittest

from pythontk import MaDeformNumbers, MaEval, MaReading, MaRigBuilder
from pythontk.file_utils.ma_file.ma_rigging import PureMaChannels

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
X, Y = "/ctl.translate.x", "/ctl.translate.y"


class _Case(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(os.path.join(FIXTURES, "ma_deforms.json.gz"), "rt", encoding="utf-8") as fh:
            cls.scenes = json.load(fh)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = os.path.join(folder.name, "scene.ma")

    def read(self, name, *changes):
        text = self.scenes[name]["ma"]
        for old, new in changes:
            self.assertIn(old, text)
            text = text.replace(old, new)
        with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return MaReading(self.path)

    @staticmethod
    def said(reading):
        """``{the deformer's number a record sets: (its op, [the plug of each source])}``."""
        records = [record for record in reading.graph()["records"] if isinstance(record["target"], str)]
        return {MaDeformNumbers.word(record["target"].partition(".")[2]): (record["op"], [source.get("plug") for source in record["sources"]]) for record in records if MaDeformNumbers.DEFORMERS in record["target"]}


class TestRead(_Case):
    def test_each_kind_of_deformer_has_a_record_of_what_sets_its_number(self):
        """Bug, fixed 2026-12-25: none had one, so each number was a key on every frame."""
        for name, want in {
            "dn_skin_key": {"Skin_Envelope:envelope": ("curve", [X])},
            "dn_cluster_wire": {"pull:envelope": ("linear", [X])},
            "dn_cage_expr": {"cage:envelope": ("expr", [X, Y])},
            "dn_mush_key": {"dm:envelope": ("curve", [X])},
            "dn_bend_all": {"bow:highBound": ("expr", [X, Y]), "bow:lowBound": ("curve", [X]), "bow:envelope": ("linear", [X])},
            "dn_flare": {"bow:curve": ("expr", [X, Y]), "bow:startFlareX": ("curve", [X]), "bow:endFlareZ": ("linear", [X])},
            "dn_joint": {"pull:envelope": ("curve", ["/j0/j1.rotate.z"]), "bow:curvature": ("linear", ["/j0/j1.rotate.z"])},
            "dn_deep": {"pull:envelope": ("linear", [X])},  # seventy nodes in a row
        }.items():
            with self.subTest(name):
                self.assertEqual(self.said(self.read(name)), want)

    def test_what_reads_a_driven_number_reads_what_drives_it(self):
        """For the other app has a driver read a driven number of a deformer a frame late, or never."""
        self.assertEqual({plug for _op, plugs in self.said(self.read("dn_chain")).values() for plug in plugs}, {X})
        self.assertIn("/m.stated.deformers:pull:envelope", {plug for _op, plugs in self.said(self.read("dn_reads")).values() for plug in plugs}, "a keyed one is read as it is")

    def test_one_of_two_meshes_is_a_number_of_each(self):
        targets = [record["target"] for record in self.read("dn_two").graph()["records"] if "pull" in str(record["target"])]
        self.assertEqual(sorted(targets), ["/m.stated.deformers:pull:envelope", "/w.stated.deformers:pull:envelope"])


class TestSaid(_Case):
    def heard(self, reading):
        with self.assertLogs(reading.logger, "INFO") as told:
            reading.logger.info("read")
            reading.rig()
        return "\n".join([*told.output, *reading.unread()])

    def test_one_only_maya_works_out_is_said_by_its_mesh(self):
        """Bug, fixed 2026-12-25: the mesh stood still at that number, unsaid."""
        reading = self.read("dn_cluster_wire", ('connectAttr "ctl.tx" "pull.en";', 'createNode noise -n "grain";\nconnectAttr "ctl.tx" "grain.u";\nconnectAttr "grain.oa" "pull.en";'))
        self.assertIn("1 shape (m) is deformed by a number that stands still: only Maya works out what sets it (noise).", self.heard(reading))

    def test_one_no_record_tells_is_said_to_play_by_its_keys(self):
        """Forty nodes more, each adding nothing, before the seventy: deeper than a network is read."""
        row = "".join(f'createNode addDoubleLinear -n "z{k}";\nconnectAttr "z{k - 1}.o" "z{k}.i1";\n' for k in range(40)).replace("z-1.o", "ctl.tx")
        reading = self.read("dn_deep", ('connectAttr "ctl.tx" "addDoubleLinear1.i1";', row + 'connectAttr "z39.o" "addDoubleLinear1.i1";'))
        self.assertIn("1 mesh (m) plays a number of what deforms it by a key on each frame", self.heard(reading))

    def test_one_a_record_tells_is_not(self):
        for name in ("dn_cluster_wire", "dn_chain", "dn_two", "dn_deep"):
            with self.subTest(name):
                self.assertNotIn("a number", self.heard(self.read(name)))


class TestBuild(_Case):
    """A record set onto a deformer's number, by the code that sets one onto any channel."""

    def built(self, name, *targets, channels=None, **params):
        scene = self.read(name).text
        nodes = [node for node in scene.nodes.values() if scene.is_a(node, "transform")]
        graph = {"version": 1, "source": {"host": "other", "up_axis": "y", "angular_unit": "rad", "linear_unit": "cm", "fps": 24}, "nodes": [{"id": f"/{node.name}"} for node in nodes]}
        graph["records"] = [{"id": f"rec{at or ''}", "shape": "channel", "op": "linear", "target": target, "sources": [{"role": "a", "plug": X}], "params": params} for at, target in enumerate(targets)]
        if channels is not None:
            channels.scene = scene
        return scene, MaRigBuilder(scene, channels=channels).build(graph, nodes)

    TARGET = "/m.stated.deformers:pull:envelope"

    def test_one_lands_on_the_deformer(self):
        scene, said = self.built("dn_cluster_wire", self.TARGET, scale=0.5)
        self.assertEqual(said["built"], ["rec"], said["report"])
        (pull,) = scene.find("pull")
        values, (ctl,) = MaEval(scene), scene.find("ctl")
        values.go(12.0)
        self.assertAlmostEqual(values.number(pull, "envelope"), 0.5 * values.number(ctl, "translateX"), 5)
        self.assertNotIn("envelope", " ".join(pull.added), "it is Maya's own, never added")

    def test_one_held_in_several_places_drives_each_by_its_measure(self):
        class Two(PureMaChannels):
            def deform_plugs(self, node, word):
                (step,) = self.scene.find("bow")
                return [(step, "startAngle", 1.0, 0.0), (step, "endAngle", -2.0, 10.0)]

        scene, said = self.built("dn_twist_key", "/m.stated.deformers:bow:angle", channels=Two(), scale=30.0)
        self.assertEqual(said["built"], ["rec"], said["report"])
        values, (bow,), (ctl,) = MaEval(scene), scene.find("bow"), scene.find("ctl")
        values.go(12.0)
        at = 30.0 * values.number(ctl, "translateX")
        self.assertAlmostEqual(math.degrees(values.number(bow, "startAngle")), at, 4)
        self.assertAlmostEqual(math.degrees(values.number(bow, "endAngle")), 10.0 - 2.0 * at, 4)

    def test_one_deformer_of_two_meshes_is_driven_once(self):
        """Bug, fixed 2026-12-25: each mesh's record wired it, and Maya refused the second wire."""
        scene, said = self.built("dn_two", self.TARGET, self.TARGET.replace("/m.", "/w."), scale=0.5)
        self.assertEqual(said["built"], ["rec", "rec1"], said["report"])
        (pull,) = scene.find("pull")
        self.assertEqual(len([wire for wire in scene.wires_of(pull) if wire.target[-1] == pull.id and wire.into == "envelope"]), 1)

    def test_one_of_a_mesh_stated_by_its_points_is_passed_over(self):
        class Flat(PureMaChannels):
            def deform_plugs(self, node, word):
                return None

        _scene, said = self.built("dn_cluster_wire", self.TARGET, channels=Flat())
        self.assertEqual((said["built"], [entry for entry in said["report"] if entry["severity"] != "info"]), ([], []))

    def test_a_number_nothing_has_is_refused_by_name(self):
        _scene, said = self.built("dn_cluster_wire", "/m.stated.deformers:gone:envelope")
        self.assertEqual(said["built"], [])
        self.assertIn("nothing that deforms m in Maya has that number", str(said["report"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)

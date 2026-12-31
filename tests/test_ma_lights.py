# !/usr/bin/python
# coding=utf-8
"""A light of a ``.ma`` is what its node draws, as a camera is: each setting of Maya's its statement
does not say, and what a person gave it, is told by name, with its keys, its drivers and what is said
of it. The scene is one Maya wrote (``fixtures/ma_lit``), held to what Maya gave each number."""

import gzip
import json
import os
import shutil
import tempfile
import unittest

import pythontk as ptk

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_lit")


class MaLightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        path = os.path.join(cls.folder.name, "lit.ma")
        with gzip.open(FIXTURE + ".ma.gz", "rb") as packed, open(path, "wb") as plain:
            shutil.copyfileobj(packed, plain)
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as held:
            cls.truth = json.load(held)
        cls.reading = ptk.MaReading(path)
        cls.nodes = cls.reading.nodes
        cls.uids = {held.name: uid for uid, held in cls.nodes.nodes.items()}

    def notes(self, name):
        return self.nodes.notes(self.uids[name], drawn=True)

    def said(self, name):
        return next(entry["light"] for entry in self.reading.lights() if entry["path"][-1] == name)

    def test_each_setting_its_statement_does_not_say_is_told(self):
        spot, bulb, sun, panel = map(self.notes, ("spot", "bulb", "sun", "panel"))
        self.assertEqual({name: spot[name] for name in ("barnDoors", "leftBarnDoor", "dropoff", "penumbraAngle", "shadowRays")}, {"barnDoors": True, "leftBarnDoor": 10.0, "dropoff": 3.0, "penumbraAngle": -5.0, "shadowRays": 4})
        self.assertEqual([round(part, 6) for part in spot["shadowColor"]], [0.2, 0.0, 0.4])
        self.assertEqual((bulb["dmapResolution"], bulb["dmapFilterSize"], bulb["fogRadius"], sun["lightAngle"], panel["overrideDisplayType"]), (1024, 3, 2.0, 3.0, "Reference"))

    def test_what_its_statement_says_is_told_there_alone(self):
        for name in ("spot", "bulb", "sun", "panel", "gate", "keyed", "wired", "worked"):
            with self.subTest(name):
                self.assertEqual({"color", "intensity", "coneAngle", "emitDiffuse", "emitSpecular", *ptk.MaLightTable.CONTROLS} & set(self.notes(name)), set())
                self.assertEqual(set(self.notes(name)) & set((self.said(name).get("attrs") or {}).get("maya") or {}), set())

    def test_a_reader_with_no_node_is_told_mayas_own_controls(self):
        """The live Maya reader, and what it feeds (USD, FBX, the previews)."""
        scene = self.reading.scene
        (_node, said), = ptk.MaLights(scene, scene.colors).read(scene.named("spot"))[0]
        self.assertEqual({name: said["attrs"]["maya"][name] for name in ("dropoff", "penumbraAngle", "aiSamples", "decayRate")}, {"dropoff": 3.0, "penumbraAngle": -5.0, "aiSamples": 3, "decayRate": 0})

    def test_a_decay_is_told_where_it_is_not_the_one_a_light_is_written_with(self):
        self.assertEqual([self.notes(name).get("decayRate") for name in ("spot", "bulb", "panel", "sun")], ["No Decay", "Linear", None, None])

    def lamp(self, more):
        path = os.path.join(self.folder.name, "lamp.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write('//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\ncreateNode script -n "sceneConfigurationScriptNode";\n\tsetAttr ".b" -type "string" "playbackOptions -min 1 -max 11 -ast 1 -aet 11 ";\n\tsetAttr ".st" 6;\n')
            fh.write(f'createNode transform -n "lamp";\ncreateNode pointLight -n "lampShape" -p "lamp";\n{more}')
        return ptk.MaReading(path)

    def test_a_temperature_switched_off_waits_at_its_number(self):
        """Bug, fixed 2026-12-30: one switched off came home as the 6500 K a light starts at."""
        row = '\taddAttr -ci true -sn "ai_color_temperature" -ln "aiColorTemperature" -dv 6500 -at "float";\n'
        (off,), (plain,) = (self.lamp(f'{row}\tsetAttr ".ai_color_temperature" {kelvin};\n').lights() for kelvin in (3000, 6500))
        self.assertEqual((off["light"]["colorTemperature"], off["light"].get("enableColorTemperature", False)), (3000.0, False))
        self.assertEqual(off["light"]["color"], plain["light"]["color"])
        self.assertNotIn("colorTemperature", plain["light"])

    def test_what_its_level_is_a_measure_of_stays_as_the_file_opens(self):
        """Bug, fixed 2026-12-30: no other app plays a light's *normalize*, and its level was told by the
        one it has at each frame, unsaid: 2500 times too strong before the key."""
        body = (
            '\taddAttr -ci true -sn "ai_normalize" -ln "aiNormalize" -dv 1 -min 0 -max 1 -at "bool";\n\taddAttr -ci true -sn "ai_radius" -ln "aiRadius" -min 0 -at "float";\n\tsetAttr ".ai_radius" 3;\n'
            'createNode animCurveTU -n "n";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0 8 1;\n\tsetAttr -s 2 ".kot[0:1]"  5 5;\nconnectAttr "n.o" "lampShape.ai_normalize";\n'
            'createNode animCurveTU -n "k";\n\tsetAttr -s 2 ".ktv[0:1]"  1 5 11 10;\nconnectAttr "k.o" "lampShape.in";\n'
        )
        reading = self.lamp(body)
        (entry,) = reading.lights()
        self.assertEqual([line for line in reading.notices if "aiNormalize" in line and "lamp" in line], reading.notices)
        self.assertEqual(len(reading.notices), 1)
        (replay,) = reading.replays(materials=False)[ptk.HandoffManifest.LIGHTS].values()
        first, last = replay.said[0], replay.said[-1]
        self.assertEqual({said["normalize"] for said in replay.said}, {entry["light"]["normalize"]})
        self.assertAlmostEqual(last["intensity"] / first["intensity"], 2.0, 5)
        ambient = self.lamp('createNode transform -n "glow" -p "lamp";\ncreateNode ambientLight -n "glowShape" -p "glow";\n' + 'createNode animCurveTU -n "k";\n\tsetAttr -s 2 ".ktv[0:1]"  1 5 11 10;\nconnectAttr "k.o" "lampShape.in";\n')
        self.assertEqual([len(held) for held in ambient.replays(materials=False).values()], [1])  # one no statement holds is passed by

    def test_a_size_alone_is_one_nothing_else_tells_or_reads(self):
        """So an app whose lights have a size of their own may say it there."""
        curve = 'createNode animCurveTU -n "{0}";\n\tsetAttr -s 2 ".ktv[0:1]"  1 1 11 2;\nconnectAttr "{0}.o" "{1}";\n'

        def plate(name: str, rows: str = "") -> str:
            return f'createNode transform -n "{name}";\n\tsetAttr ".s" -type "double3" 2 3 4;\n{rows}createNode areaLight -n "{name}Shape" -p "{name}";\n'

        reading = self.lamp(
            plate("still") + plate("keyed") + curve.format("k", "keyed.sx") + plate("driven") + 'connectAttr "lamp.tx" "driven.sx";\n'
            + plate("whole") + 'connectAttr "lamp.s" "whole.s";\n' + plate("bound", '\tsetAttr ".msxe" yes;\n') + plate("holds") + 'createNode transform -n "kid" -p "holds";\n'
            + plate("read") + 'createNode transform -n "reader";\nconnectAttr "read.sz" "reader.tx";\n' + plate("aimed") + 'connectAttr "aimed.t" "reader.r";\n'
            + plate("about", '\tsetAttr ".sp" -type "double3" 1 0 0;\n') + plate("leans", '\tsetAttr ".sh" -type "double3" 1 0 0;\n')
        )  # fmt: skip
        lamps = {held.name: uid for uid, held in reading.nodes.nodes.items() if held.light is not None and held.name != "lamp"}
        alone, itself = ({name for name, uid in lamps.items() if told(uid)} for told in (reading.nodes.sizes_alone, reading.nodes.sizes_itself))
        self.assertEqual(alone, {"still", "keyed", "aimed"})
        self.assertEqual(itself, {*alone, "holds", "about", "leans"})  # what turns about a point or holds others may be another size, once they are kept
        self.assertEqual({*lamps} - itself, {"driven", "whole", "bound", "read"})

    def test_a_plate_sizes_its_node_beside_the_scale_that_has(self):
        """Bug, fixed 2026-12-30: a light's own size was left out where its node's scale is keyed."""
        text = ptk.MaText.new()
        still, keyed, driven = nodes = [text.make("transform", name) for name in ("still", "keyed", "driven")]
        for node in nodes:
            text.put(node, "s", 100.0, 100.0, 100.0, kind="double3")
        curves = [text.make("animCurveTU", f"keyed_scale{axis}") for axis in "XYZ"]
        for curve, axis in zip(curves, "XYZ"):
            text.run(curve, "ktv[]", ["1", "100", "11", "300"], 2)
            text.wire(curve, "o", keyed, f"scale{axis}")
        text.wire(still, "tx", driven, "sx")
        entries = [{"path": [node.name], "light": {"type": "RectLight", "width": 0.005, "height": 0.01}} for node in nodes]
        landing = ptk.MaLanding(text, {node.name: [node] for node in nodes})
        landing.land({ptk.HandoffManifest.LIGHTS: entries}, own=True)
        values = ptk.MaEval(text)
        self.assertEqual(values.three(still, "scale"), [25.0, 50.0, 100.0])
        self.assertEqual([[key.value for key in values.key_curve(curve, 24.0).keys] for curve in curves], [[25.0, 75.0], [50.0, 150.0], [100.0, 300.0]])
        self.assertEqual([line.partition(":")[0] for line in landing.notices], ["driven"])

    def test_a_share_switched_off_is_none_and_says_what_it_was(self):
        bulb, sun, spot = map(self.said, ("bulb", "sun", "spot"))
        self.assertEqual((bulb["diffuse"], bulb.get("specular", 1.0), bulb["attrs"]["maya"]), (0.0, 1.0, {"emitDiffuse": False, "aiDiffuse": 0.5}))
        self.assertEqual((sun["specular"], sun["attrs"]["maya"], "attrs" in spot and "maya" in spot["attrs"]), (0.0, {"emitSpecular": False}, False))

    def test_what_a_person_gave_it_keeps_what_is_said_of_it(self):
        notes, abouts = self.notes("spot"), self.nodes.abouts(self.uids["spot"], drawn=True)
        self.assertEqual((notes["gain"], notes["mood"], notes["note"]), (3.5, 4, "key side"))
        self.assertEqual({word: abouts["gain"][word] for word in ("min", "max", "default", "description")}, {"min": 0.0, "max": 5.0, "default": 2.0, "description": "How strong it is"})
        self.assertEqual([tuple(item) for item in abouts["mood"]["items"]], [(0, "calm"), (4, "warm"), (9, "cold")])

    def test_what_drives_it_is_a_record_of_what_its_node_draws(self):
        records = {r["target"]: sorted(s["plug"] for s in r["sources"]) for r in self.reading.graph()["records"] if r["shape"] == "channel"}
        self.assertEqual(
            {target: sources for target, sources in records.items() if target.split(".")[0] in ("/wired", "/worked", "/box", "/gate")},
            {
                "/wired.drawn.dropoff": ["/ctl.translate.x"],
                "/worked.drawn.fogIntensity": ["/ctl.translate.x"],
                "/worked.drawn.lift": ["/ctl.translate.x"],
                "/box.translate.y": ["/wired.drawn.dropoff"],
                "/box.translate.z": ["/worked.drawn.lift"],
                "/gate.stated.diffuse": ["/ctl.translate.x"],
            },
        )

    def test_a_color_or_a_level_is_none_of_what_crosses_by_name(self):
        spot = self.reading.text.find("spotShape")[0]
        self.assertEqual([self.nodes.crosses(spot, plug) for plug in ("dropoff", "shadColorR", "gain", "intensity", "colorR", "aiExposure", "emitDiffuse")], [True, True, True, False, False, False, False])


if __name__ == "__main__":
    unittest.main()

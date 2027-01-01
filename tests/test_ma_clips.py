# coding=utf-8
"""The clips a Maya scene keeps by name (``MaClips``): the animation sources of its Time Editor,
read as they stand, told apart from what plays, and written as Maya 2025 writes and takes them
(each law measured there: ``MaClips``)."""

import json
import math
import tempfile
import unittest
from pathlib import Path

import pythontk as ptk

HEAD = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l meter -a degree -t ntsc;
createNode transform -n "grpA";
createNode transform -n "hero" -p "grpA";
\taddAttr -ci true -k true -sn "fk" -ln "fk" -at "double";
createNode transform -n "grpB";
createNode transform -n "hero" -p "grpB";
\tsetAttr ".tx" 7;
"""

SOURCES = """createNode animCurveTL -n "Walk_hero_translateX";
\tsetAttr -s 2 ".ktv[0:1]"  1 0 11 5;
createNode animCurveTA -n "Walk_hero_rotateY";
\tsetAttr -s 2 ".ktv[0:1]"  1 0 11 90;
createNode animCurveTL -n "hero_translateX";
\tsetAttr -s 2 ".ktv[0:1]"  1 3 21 4;
createNode timeEditorAnimSource -n "Walk";
\tsetAttr -s 4 ".an";
\tsetAttr ".an[0].at" -type "string" "grpA|hero.translateX";
\tsetAttr ".an[1].at" -type "string" "grpA|hero.rotateY";
\tsetAttr ".an[2].asv" 200;
\tsetAttr ".an[2].at" -type "string" "grpA|hero.translateY";
\tsetAttr ".an[3].asv" 1.5707963267948966;
\tsetAttr ".an[3].at" -type "string" "grpA|hero.rotateX";
\tsetAttr ".s" 1;
\tsetAttr ".d" 12;
\tsetAttr ".ics" 41;
\tsetAttr ".icd" 24;
\tsetAttr ".iad" 24;
createNode timeEditorAnimSource -n "Idle";
\tsetAttr ".an[0].at" -type "string" "grpA|hero.translateX";
\tsetAttr ".an[1].at" -type "string" "gone.translateX";
\tsetAttr ".s" 1;
\tsetAttr ".d" 20;
connectAttr "Walk_hero_translateX.o" "Walk.an[0].as";
connectAttr "Walk_hero_rotateY.o" "Walk.an[1].as";
connectAttr "hero_translateX.o" "Idle.an[0].as";
"""
LIVE = 'connectAttr "hero_translateX.o" "|grpA|hero.tx";\n'


class TestClips(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.path = Path(held.name) / "clips.ma"

    def reading(self, said):
        self.path.write_text(said, encoding="utf-8", newline="\n")
        reading = ptk.MaReading(str(self.path))
        reading.nodes.curves()
        return reading, reading.clips()

    def test_what_waits_is_a_take_and_what_plays_names_what_it_plays(self):
        reading, playing = self.reading(HEAD + SOURCES + LIVE)
        nodes = reading.nodes
        self.assertEqual([clip.name for clip in nodes.clips.values()], ["Walk"])
        self.assertEqual([(clip.name, plays) for clip, plays in playing.values() if plays], [("Idle", {("grpA|hero", False, None): 1})])
        self.assertEqual(nodes.takes(), [nodes.TAKE, *nodes.clips])
        ((take, clip),) = nodes.clips.items()
        self.assertEqual((clip.span, clip.placed), ((1.0, 13.0), (41.0, 24.0)))
        ((uid, moves),) = nodes.curves(take).items()
        self.assertEqual(nodes.nodes[uid].path, "|grpA|hero")
        told = {(what, at): [(key.time, round(key.value, 6)) for key in channel.curve.keys] for what, held in moves.items() for at, channel in held.items()}
        wanted = {("translate", 0): [(1.0, 0.0), (11.0, 500.0)], ("rotate", 1): [(1.0, 0.0), (11.0, 90.0)], ("translate", 1): [(1.0, 200.0)], ("rotate", 0): [(1.0, 90.0)]}
        self.assertEqual(told, wanted)  # in centimeters and degrees
        self.assertTrue(any("gone.translateX" in said for said in reading.notices))

    def test_a_curve_with_no_keys_is_the_number_it_plays(self):
        """Bug, fixed 2026-12-25: one in a clip stopped the import."""
        reading, _playing = self.reading(HEAD + SOURCES.replace('\tsetAttr -s 2 ".ktv[0:1]"  1 0 11 5;\n', ""))
        rows = {row["plug"]: row["curve"] for clip in reading.nodes.clips.values() if clip.name == "Walk" for row in clip.curves}
        self.assertEqual(rows["translateX"], 0.0)
        self.assertEqual(rows["rotateY"].name, "Walk_hero_rotateY")

    def test_a_scene_whose_clips_all_wait_is_a_still(self):
        reading, playing = self.reading(HEAD + SOURCES)
        self.assertFalse(reading.animated)
        self.assertEqual([plays for _clip, plays in playing.values()], [{}, {}])
        self.assertEqual([clip.name for clip in reading.nodes.clips.values()], ["Walk", "Idle"])

    def test_a_curve_two_clips_hold_plays_as_the_first(self):
        """Another's of it is a copy, which waits: none is lost."""
        more = 'createNode timeEditorAnimSource -n "Same";\n\tsetAttr ".an[0].at" -type "string" "grpA|hero.translateX";\nconnectAttr "hero_translateX.o" "Same.an[0].as";\n'
        reading, playing = self.reading(HEAD + SOURCES + LIVE + more)
        self.assertEqual([clip.name for clip, plays in playing.values() if plays], ["Idle"])
        self.assertEqual([clip.name for clip in reading.nodes.clips.values()], ["Walk", "Same"])

    def test_one_written_is_read_as_it_was(self):
        self.path.write_text(HEAD + SOURCES + LIVE, encoding="utf-8", newline="\n")
        text = ptk.MaText.load(str(self.path))
        hero = text.find("grpA|hero")[0]
        keys = ptk.KeyCurve([ptk.CurveKey(1.0, 0.0, interpolation="linear"), ptk.CurveKey(9.0, 90.0, interpolation="linear")])
        rows = [{"node": hero, "plug": "rotateZ", "curve": keys}, {"node": hero, "plug": "rotateX", "curve": 180.0}, {"node": hero, "plug": "translateZ", "curve": 2.0}]
        made = ptk.MaClips.write(text, ptk.MaEval(text), ptk.MaClip("Run cycle.001", rows, placed=(3.0, 16.0)))
        text.give(made, ptk.MaNodes.own_name("start", made.type), 7, {"label": "start"})
        text.give(made, ptk.MaNodes.own_name("givenName", made.type), "Bo", {"label": "givenName"})  # not the converter's
        said = "".join(made.text)
        self.assertIn('"grpA|hero.rotateZ"', said)  # with no | before it, which Create Clip finds nothing by
        text.write(str(self.path))
        values = ptk.MaEval(ptk.MaText.load(str(self.path)))
        clip = next(clip for clip in ptk.MaClips.read(values) if clip.name == "Run cycle.001")
        self.assertEqual((clip.span, clip.placed), ((1.0, 9.0), (3.0, 16.0)))
        self.assertEqual(ptk.MaReading(str(self.path)).nodes.clip_notes(clip), ({"start_": 7, "givenName_": "Bo"}, {"start_": {"label": "start"}, "givenName_": {"label": "givenName"}}))
        numbers = {row["plug"]: row["curve"] for row in clip.curves if isinstance(row["curve"], float)}
        self.assertEqual({plug: round(value, 9) for plug, value in numbers.items()}, {"rotateX": round(math.pi, 9), "translateZ": 200.0})  # as Maya holds each
        self.assertEqual([(key.time, round(key.value, 6)) for key in values.key_curve(clip.curves[0]["curve"], values.fps, math.degrees(1.0)).keys], [(1.0, 0.0), (9.0, 90.0)])

    def test_eased_keys_are_kept_by_the_keys_that_play_them(self):
        """Bug, fixed 2026-12-24: a channel with an eased span was left out of its clip, unsaid."""
        self.path.write_text(HEAD, encoding="utf-8", newline="\n")
        text = ptk.MaText.load(str(self.path))
        eased = ptk.KeyCurve([ptk.CurveKey(0.0, 0.0, interpolation="linear", samples=[(3.0, 1.0), (6.0, -0.5)]), ptk.CurveKey(10.0, 4.0)])
        rows = [{"node": text.find("grpA|hero")[0], "plug": "translateY", "curve": eased}]
        self.assertIsNotNone(ptk.MaClips.write(text, ptk.MaEval(text), ptk.MaClip("Bounce", rows)))
        values = ptk.MaEval(text)
        ((row,),) = [clip.curves for clip in ptk.MaClips.read(values)]
        kept = values.key_curve(row["curve"], values.fps, 0.01)  # held in centimeters
        self.assertTrue(all(abs(kept.evaluate(frame) - eased.evaluate(frame)) < 2e-3 for frame in range(11)))
        self.assertEqual([key.time for key in kept.keys if not key.generated], [0.0, 10.0])

    def test_the_tracks_a_node_keeps_are_told_by_its_name(self):
        """What is no list of them, edited by hand, is said and left out."""
        rows = [{"name": "Kept", "mute": True, "strips": [{"clip": "Walk", "start": 1.0, "end": 41.0, "repeat": 2.0}]}, {"clip": "Idle"}]
        self.path.write_text(HEAD + SOURCES, encoding="utf-8", newline="\n")
        text = ptk.MaText.load(str(self.path))
        text.give(text.find("grpA|hero")[0], ptk.MaClips.TRACKS, json.dumps(rows))
        text.give(text.find("grpB|hero")[0], ptk.MaClips.TRACKS, "[Kept")
        text.write(str(self.path))
        reading = ptk.MaReading(str(self.path))
        self.assertEqual(reading.tracks(), {("grpA|hero", False): [rows[0], {**rows[1], "strips": []}]})
        self.assertTrue(any(ptk.MaClips.TRACKS in said for said in reading.notices), reading.notices)
        self.assertTrue(all(ptk.MaClips.TRACKS not in reading.nodes.notes(uid) for uid in reading.nodes.nodes))

    def test_a_weight_is_named_by_its_alias(self):
        """As Maya's own sources name it, and by no index."""
        shape = 'createNode blendShape -n "mood";\n\taddAttr -ci true -h true -sn "aal" -ln "attributeAliasList" -dt "attributeAlias";\n\tsetAttr ".w[0]"  0;\n\tsetAttr ".aal" -type "attributeAlias" 2 "smile" "weight[0]" ;\n'
        self.path.write_text(HEAD + shape, encoding="utf-8", newline="\n")
        text = ptk.MaText.load(str(self.path))
        rows = [{"node": text.find("mood")[0], "plug": "weight[0]", "curve": 0.5}]
        self.assertIn('"mood.smile"', "".join(ptk.MaClips.write(text, ptk.MaEval(text), ptk.MaClip("Smile", rows)).text))
        text.write(str(self.path))
        ((row,),) = [clip.curves for clip in ptk.MaClips.read(ptk.MaEval(ptk.MaText.load(str(self.path))))]
        self.assertEqual((row["node"].name, row["plug"], row["curve"]), ("mood", "weight[0]", 0.5))


if __name__ == "__main__":
    unittest.main()

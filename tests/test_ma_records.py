# !/usr/bin/python
# coding=utf-8
"""The records a written ``.ma`` holds: stated as Maya's own nodes, and read of the file alone."""

import json
import os
import tempfile
import unittest
from unittest import mock

from pythontk import AudioUtils, HandoffManifest, MaLanding, MaReading, MaText, MaTextScene, RemotePaths, SceneRecords, Scope, ShotStore, ShotTransfer
from pythontk.file_utils.ma_file.ma_records import MaRecords, _Shots


class TestStatedRecords(unittest.TestCase):
    """What a sender says of its scene's records is in the file, for a reader with no note of it."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.path = os.path.join(self.folder, "room.ma")
        self.sound = os.path.join(self.folder, "sound", "Click One.wav")
        self.ma = MaText.new()
        self.ma.path = self.path
        self.ball = self.ma.make("transform", "ball")
        self.other = self.ma.make("transform", "other")

    def shots(self):
        store = ShotStore()
        store.define_shot(name="open", start=1, end=20, objects=["ball", "gone"], description="The door opens")
        store.define_shot(name="shut", start=21, end=40, objects=["other"])
        audio = [{"name": "Click One", "file": self.sound, "start": 5.0, "end": 12.0, "offset": 0.0}]
        return ShotTransfer.encode(store.to_dict(), audio=audio)

    def land(self, sections):
        MaLanding(self.ma, {"ball": [self.ball], "other": [self.other]}).land(sections)
        self.ma.write(self.path)
        with open(self.path, "rb") as held:
            self.assertNotIn(b"//@", held.read())  # nothing said beside the nodes
        return MaReading(self.path)

    def test_the_shots_and_their_sounds_are_in_the_file(self):
        reading = self.land({HandoffManifest.SHOTS: self.shots()})
        found = reading.manifest()[HandoffManifest.SHOTS]
        self.assertEqual([shot["name"] for shot in found["store"]["shots"]], ["open", "shut"])
        self.assertEqual([shot["objects"] for shot in found["store"]["shots"]], [["ball"], ["other"]])
        self.assertEqual(found["store"]["shots"][0]["description"], "The door opens")
        (clip,) = found["audio"]
        self.assertEqual((clip["name"], clip["start"], clip["end"]), ("Click One", 5.0, 12.0))
        self.assertEqual(os.path.normpath(clip["file"]), os.path.normpath(self.sound))

    def test_maya_plays_each_sound_with_no_tool_of_ours(self):
        """A track is keys no Maya plays: the ``audio`` node it is heard by is in the file,
        as our tools make it, and is not read as a second sound. Bug: it was called as the track
        is, small letters and underscores, and so was the sound that came home. Fixed: 2026-12-30"""
        reading = self.land({HandoffManifest.SHOTS: self.shots()})
        (node,) = [n for n in reading.text.nodes.values() if n.type == "audio"]
        self.assertEqual((node.name, reading.values.stored(node, AudioUtils.NODE_TRACK)), ("Click_One", "click_one"))
        self.assertEqual(reading.values.stored(node, MaText.GIVEN_NAME), "Click One")
        with open(self.path, encoding="utf-8") as held:
            self.assertRegex(held.read().partition('createNode audio -n "Click_One";')[2], r'^[^;]*;?(?s:.)*?setAttr "\.o" 5(\.0)?;')
        self.assertEqual(os.path.normpath(reading.values.stored(node, "filename")), os.path.normpath(self.sound))
        self.assertEqual(len(reading.manifest()[HandoffManifest.SHOTS]["audio"]), 1)

    def test_a_sound_is_named_for_the_machine_that_asked_and_read_where_it_was_sent(self):
        """The file is written on another machine, where the project it is spelled from does not stand."""
        home = tempfile.mkdtemp()
        run = RemotePaths([(os.path.join(home, "scenes"), self.folder), (os.path.join(home, "sound"), os.path.join(self.folder, "sound"))],
                          {os.path.join(home, "scenes"): home})  # fmt: skip
        with mock.patch.object(RemotePaths, "of_run", return_value=run):
            reading = self.land({HandoffManifest.SHOTS: self.shots()})
            (clip,) = reading.manifest()[HandoffManifest.SHOTS]["audio"]
        (node,) = [n for n in reading.text.nodes.values() if n.type == "audio"]
        self.assertEqual(SceneRecords.AUDIO_FILE_MAP.load(MaRecords.of(reading.scene, self.path)), {"click_one": "sound/Click One.wav"})
        self.assertEqual(os.path.normpath(reading.values.stored(node, "filename")), os.path.join(home, "sound", "Click One.wav"))
        self.assertEqual(os.path.normpath(clip["file"]), os.path.normpath(self.sound))

    def test_a_sound_a_person_placed_in_maya_crosses(self):
        """Bug: only the sounds of our own tracks were read; one dropped on Maya's time
        slider was lost, and nothing said so. Fixed: 2026-12-22"""
        sound = self.sound.replace("\\", "/")
        said = [f'setAttr ".f" -type "string" "{sound}"', 'setAttr ".o" 10', 'setAttr ".ss" 2', 'setAttr ".se" 26']
        self.ma.make("audio", "voice", None, *said)
        self.ma.make("audio", "quiet", None, *said, 'setAttr ".mu" yes')
        self.ma.write(self.path)
        (clip,) = MaReading(self.path).manifest()[HandoffManifest.SHOTS]["audio"]
        self.assertEqual({k: clip[k] for k in ("name", "start", "end", "offset")}, {"name": "voice", "start": 10.0, "end": 34.0, "offset": 2.0})
        self.assertEqual(os.path.normpath(clip["file"]), os.path.normpath(self.sound))
        self.assertIn("1 node (quiet) stays behind (a muted sound).", MaReading(self.path).unread())

    def test_a_sound_cut_at_its_head_plays_from_there(self):
        """Bug: a strip trimmed at its head was written from the start of its file, so Maya
        played, and brought back, what had been cut away. Measured there: ``sourceStart`` 12 and
        ``sourceEnd`` 30 at an ``offset`` of 10 sound from 10 to 28. Fixed: 2026-12-30"""
        cut = {"name": "vo", "file": self.sound, "start": 10.0, "end": 28.0, "offset": 12.0}
        reading = self.land({HandoffManifest.SHOTS: ShotTransfer.encode({}, audio=[cut, {**cut, "name": "vo.001", "start": 40.0, "end": 50.0, "offset": 0.0}])})
        placed = {node.name: [reading.values.number(node, plug) / 250.0 for plug in ("offset", "sourceStart", "sourceEnd", "endFrame")] for node in reading.text.nodes.values() if node.type == "audio"}
        self.assertEqual(placed, {"vo": [10.0, 12.0, 30.0, 28.0], "vo_2": [40.0, 0.0, 10.0, 50.0]})
        found = reading.manifest()[HandoffManifest.SHOTS]["audio"]
        self.assertEqual([(clip["name"], clip["start"], clip["end"], clip["offset"]) for clip in found], [("vo", 10.0, 28.0, 12.0), ("vo_2", 40.0, 50.0, 0.0)])

    def heard(self, *clips):
        """What the file's sounds are read back as, *clips* ``(name, file, start, end)`` told."""
        told = [{"name": name, "file": os.path.join(self.folder, file), "start": start, "end": end, "offset": 0.0} for name, file, start, end in clips]
        found = self.land({HandoffManifest.SHOTS: ShotTransfer.encode({}, audio=told)}).manifest()[HandoffManifest.SHOTS]["audio"]
        return [(clip["name"], os.path.basename(clip["file"]), clip["start"], clip["end"]) for clip in found]

    def test_two_sounds_whose_names_fold_to_one_are_two(self):
        """Bug: a track's name holds letters, digits and underscores alone, and two strips that
        came to one name were one track: one's file for both, and nothing said so. Fixed: 2026-12-22"""
        self.assertEqual(
            self.heard(("Step-1", "a.wav", 1.0, 5.0), ("step_1", "b.wav", 10.0, 15.0)),
            [("Step-1", "a.wav", 1.0, 5.0), ("step_1_2", "b.wav", 10.0, 15.0)],
        )

    def test_a_name_with_no_letter_a_track_holds_costs_nothing(self):
        """Bug: one such strip and none of the scene's shots were written. Fixed: 2026-12-22"""
        self.assertEqual(
            self.heard(("+++", "a.wav", 1.0, 5.0), ("(!).wav", "b.wav", 10.0, 15.0)),
            [("+++", "a.wav", 1.0, 5.0), ("sound_2", "b.wav", 10.0, 15.0)],
        )

    def test_a_repeat_of_a_sound_is_its_track_again(self):
        """Bug: a track that plays twice came home as two tracks. A repeat bears the number an
        app tells copies by; one that sounds over another is a track of its own. Fixed: 2026-12-22"""
        self.assertEqual(
            self.heard(("vo", "vo.wav", 1.0, 5.0), ("vo.001", "vo.wav", 10.0, 15.0), ("vo.002", "vo.wav", 12.0, 20.0)),
            [("vo", "vo.wav", 1.0, 5.0), ("vo", "vo.wav", 10.0, 15.0), ("vo_2", "vo.wav", 12.0, 20.0)],
        )

    def test_a_sound_that_ends_at_the_first_frame_of_all_ends(self):
        """Bug, fixed 2026-12-31: one that ended at frame 0 was taken for one of no end, so the next,
        begun before that, was put on its track and cut there."""
        for ends in (0.0, 1.0):
            with self.subTest(ends=ends):
                store = MaRecords.of(MaTextScene(MaText.new()), "a.ma")
                shots = _Shots(store)
                shots._tracks([{"file": "vo.wav", "name": "vo", "start": -20.0, "end": ends}, {"file": "vo.wav", "name": "vo", "start": -10.0, "end": 10.0}])
                self.assertEqual([(clip["name"], clip["start"], clip["end"]) for clip in shots.sounds()], [("vo", -20.0, ends), ("vo_2", -10.0, 10.0)])

    def test_a_track_of_a_length_nobody_can_say_plays_to_its_end(self):
        """Bug: an mp3 that never stops was told to end where it starts, unless a copy of it
        stood in a cache. Fixed: 2026-12-22"""
        self.assertEqual(self.heard(("song", "song.mp3", 8.0, None)), [("song", "song.mp3", 8.0, None)])

    def test_they_are_on_the_node_maya_keeps_them_on(self):
        reading = self.land({HandoffManifest.SHOTS: self.shots()})
        (node,) = reading.text.find(MaRecords.name(Scope.PRIVATE))
        self.assertEqual(node.type, "network")
        self.assertIn(SceneRecords.SHOT_STORE.key, node.added)

    def test_another_record_is_stated_by_its_own_key(self):
        spec = next(s for s in SceneRecords.all() if s.portable and not s.section and s.scope is Scope.PRIVATE and s.key != SceneRecords.EMISSIVE_REGISTRY.key)
        payload = {spec.key: {"a": {"b": 1}}}
        reading = self.land({HandoffManifest.RECORDS: payload})
        self.assertEqual(MaRecords.of(reading.scene, self.path).read(Scope.PRIVATE, spec.key) is not None, True)

    def test_an_emissive_groups_copy_is_tagged_in_the_file(self):
        base = self.ma.make("standardSurface", "lamp")
        copy = self.ma.make("standardSurface", "lamp_glow", None, 'setAttr ".e" 0.5')
        entry = {"group": "signals", "base": "lamp", "strength": 2.0, "states": {"on": {"tint": [1.0, 0.5, 0.0], "weight": 1.0}}}
        key = SceneRecords.EMISSIVE_REGISTRY.key
        reading = self.land({HandoffManifest.RECORDS: {key: {"copies": {"lamp_glow": entry}}}})
        glow = MaRecords.of(reading.scene, self.path).owners()[key].HOST
        self.assertEqual(glow.copies(), {"lamp_glow": {"group": "signals", "base": "lamp", "strength": 2.0}})
        self.assertEqual(glow.emission_states("lamp_glow"), entry["states"])
        self.assertTrue(base.name and copy.name)

    def test_a_group_whose_keys_are_not_yet_stated_is_received(self):
        """Bug, fixed 2026-12-24: the copy's keys are its shader's, stated after the records, so
        the record keyed it, which this file refuses, and its states were lost with it."""
        self.ma.make("standardSurface", "lamp")
        self.ma.make("standardSurface", "lamp_glow")
        entry = {"group": "signals", "base": "lamp", "strength": 2.0, "keys": [[1.0, 0.0], [9.0, 2.0]], "states": {"on": {"tint": [1.0, 0.5, 0.0], "weight": 1.0}}}
        key = SceneRecords.EMISSIVE_REGISTRY.key
        reading = self.land({HandoffManifest.RECORDS: {key: {"copies": {"lamp_glow": entry}}}})
        glow = MaRecords.of(reading.scene, self.path).owners()[key].HOST
        self.assertEqual(glow.emission_states("lamp_glow"), entry["states"])

    #: A Time Warp that plays frame 4 at 13, as Maya writes one.
    WARP = (
        'createNode animCurveTT -n "timewarp";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 3 ".ktv[0:2]"  1 1 13 4 25 25;\n'
        'connectAttr "timewarp.a" ":time1.twir";\nselect -ne :time1;\n\tsetAttr ".o" 1;\n\tsetAttr ".unw" 1;\n\tsetAttr ".etw" yes;\n'
    )

    def warped(self, sections, more=""):
        """*sections* landed, and *more* said after them, under :attr:`WARP`."""
        self.land(sections)
        with open(self.path, "a", encoding="utf-8", newline="\n") as held:
            held.write(more + self.WARP)
        return MaReading(self.path)

    def test_keys_are_told_as_the_time_warp_plays_them(self):
        """Bug, fixed 2026-12-25: a glow's keys, its tint's and an effect's were told where a
        person set them, while the scene played them through its Time Warp."""
        self.ma.make("standardSurface", "lamp", None, 'setAttr ".ec" -type "float3" 1 1 1')
        self.ma.make("standardSurface", "lamp_glow", None, 'setAttr ".ec" -type "float3" 1 1 1')
        self.ma.say(self.ball, 'addAttr -ci true -k true -sn "opacity" -ln "opacity" -min 0 -max 1 -at "double"')
        entry = {"group": "signals", "base": "lamp", "strength": 2.0}
        key = SceneRecords.EMISSIVE_REGISTRY.key
        curves = "".join(
            f'createNode animCurveTU -n "{name}";\n\tsetAttr ".tan" 2;\n\tsetAttr ".wgt" no;\n\tsetAttr -s 2 ".ktv[0:1]"  5 0 25 1;\nconnectAttr "{name}.o" "{into}";\n'
            for name, into in (("glow", "lamp_glow.e"), ("red", "lamp_glow.ecr"), ("shown", "ball.opacity"))
        )
        reading = self.warped({HandoffManifest.RECORDS: {key: {"copies": {"lamp_glow": entry}}}}, curves)
        store = MaRecords.of(reading.scene, self.path)
        glow, shots = store.owners()[key].HOST, store.owners()[SceneRecords.SHOT_STORE.key]
        tint = [(frame, red) for frame, (red, _green, _blue), _held in glow.emission_tint_keys("lamp_glow")]
        shown = [(frame, value) for frame, value, _word in shots.channels()["|ball"]["opacity"]["keys"]]
        for told in (glow.emission_keys("lamp_glow"), tint, shown):
            told = dict(told)
            for frame, value in ((5.0, 0.0), (13.0, 0.0), (19.0, 0.475), (22.0, 0.7375), (25.0, 1.0)):
                self.assertAlmostEqual(told[frame], value, places=6)

    def test_a_sound_starts_where_its_track_is_keyed_whatever_the_warp(self):
        """The ``audio`` node a track is heard by starts at a frame of its own: no Time Warp moves it."""
        reading = self.warped({HandoffManifest.SHOTS: self.shots()})
        (clip,) = reading.manifest()[HandoffManifest.SHOTS]["audio"]
        self.assertEqual((clip["start"], clip["end"]), (5.0, 12.0))

    def test_each_carrier_is_kept_as_mayas_own_tools_keep_it(self):
        """Bug, fixed 2026-12-24: only a second pass through Maya hid the one and tied the
        other to the clock, without which Optimize Scene Size deletes a scene's shots."""
        shown = self.ma.make("transform", MaRecords.name(Scope.DELIVERABLE))
        shape = self.ma.make("locator", "data_exportShape", shown)
        self.land({HandoffManifest.SHOTS: self.shots()})
        back = MaText.load(self.path)
        (kept,), (shown,), (shape,) = (back.find(name) for name in (MaRecords.name(Scope.PRIVATE), shown.name, shape.name))
        self.assertEqual(kept.sources["keepAlive"], (back.find("time1")[0].id, "message"))
        self.assertEqual([node.values.get("hiddenInOutliner") for node in (shown, shape)], [True, True])
        self.assertEqual([shape.values.get(f"localScale{axis}") for axis in "XYZ"], [0.0, 0.0, 0.0])
        self.assertTrue(all(shown.flags[f"{family}{axis}"]["lock"] for family in ("translate", "rotate", "scale") for axis in "XYZ"), shown.flags)

    def test_what_the_tools_of_an_app_keep_for_a_scene_alone_goes_home_with_it(self):
        """Bug: a scene's export baseline, its light rigs and its bake state were lost in the
        trip through the other app. Each is held there as it is stored, read by nothing, and
        the scene's own again at home; what undoes a bake stays behind, and that is said."""
        baseline = {"scene": os.path.join(self.folder, "room.ma").replace("\\", "/"), "paths": ["|ball"], "hash": "aa"}
        kept = {"light_rigs": '{"key": {"rig":  "studio"}}', "a_tool_of_yours": "plain words"}
        private = self.ma.make("network", MaRecords.name(Scope.PRIVATE))
        for key, text in {**kept, "smart_bake_sessions": '[{"id": "a"}]', "key_stash": '{"clips": [{"clip_id": 1}]}', "texture_combine": "{}"}.items():
            self.ma.give(private, key, text)
        self.ma.give(private, "hierarchy_baseline", json.dumps(baseline))
        self.ma.give(private, SceneRecords.HELD.key, json.dumps({"elsewhere": {"its_own": "1"}}))
        self.ma.write(self.path)
        with self.assertLogs(level="WARNING") as said:
            sent = MaReading(self.path).manifest()[HandoffManifest.RECORDS]
        self.assertEqual(len([line for line in said.output if "SmartBake" in line]), 1, said.output)
        held = sent.pop(SceneRecords.HELD.key)
        self.assertEqual((sent, sorted(held)), ({}, ["elsewhere", "maya"]))
        self.assertEqual({key: held["maya"].pop(key) for key in kept}, kept)
        self.assertEqual((json.loads(held["maya"].pop("hierarchy_baseline")), held["maya"]), (baseline, {}))

        home = os.path.join(self.folder, "home.ma")
        self.ma = MaText.new()
        self.ma.path = home
        self.ball, self.other = self.ma.make("transform", "ball"), self.ma.make("transform", "other")
        again = MaReading(self.path).manifest()[HandoffManifest.RECORDS]
        self.path = home
        store = MaRecords.of(self.land({HandoffManifest.RECORDS: again}).scene, home)
        self.assertEqual({key: store.read(Scope.PRIVATE, key) for key in kept}, kept)
        # (A path of the scene's own project comes home told from it.)
        self.assertEqual(json.loads(store.read(Scope.PRIVATE, "hierarchy_baseline")), {**baseline, "scene": "room.ma"})
        self.assertEqual(SceneRecords.HELD.load(store), {"elsewhere": {"its_own": "1"}})
        self.assertIsNone(store.read(Scope.PRIVATE, "smart_bake_sessions"))

    def test_a_scene_with_no_record_gets_no_node(self):
        reading = self.land({HandoffManifest.SHOTS: ShotTransfer.encode({}, audio=[]) or {}})
        self.assertEqual(reading.text.find(MaRecords.name(Scope.PRIVATE)), [])


if __name__ == "__main__":
    unittest.main()

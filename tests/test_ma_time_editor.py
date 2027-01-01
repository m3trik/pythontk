# coding=utf-8
"""What Maya's Time Editor plays (``MaTimeEditor``), held to what Maya 2025 played of 33 small files
(``tests/fixtures/time_editor_cases.json.gz``: ``{case: {"ma": its text, "plays": {channel: its value
each half frame from 10}}}``), and what of it is only Maya's to work out."""

import gzip
import json
import math
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import pythontk as ptk

CASES = Path(__file__).parent / "fixtures" / "time_editor_cases.json.gz"
CHANNELS = {"tx": "translateX", "ty": "translateY", "rx": "rotateX", "ry": "rotateY", "rz": "rotateZ"}
#: What no reader but Maya works out, and what is said of it.
UNKNOWN = {
    "additive": {"B": "a clip that adds"}, "layer0": {"A": "layers of its own"}, "speed": {"A": "a speed curve or a time warp"},
    "match": {"B": "a clip moved as a whole"}, "group": {"A": "a group", "B": "a group"}, "fadein": {},
}  # fmt: skip


class MaTimeEditorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with gzip.open(CASES, "rt", encoding="utf-8") as said:
            cls.cases = json.load(said)

    def scene(self, case):
        text = ptk.MaText.parse(self.cases[case]["ma"].encode())
        values = ptk.MaEval(text)
        return values, text.find("hero")[0]

    @staticmethod
    def again(text):
        """*text* written, and read."""
        with tempfile.TemporaryDirectory() as folder:
            return ptk.MaText.load(text.write(str(Path(folder) / "scene.ma")))

    def test_each_case_plays_as_maya_plays_it(self):
        for case, held in self.cases.items():
            if case in UNKNOWN:
                continue
            with self.subTest(case):
                values, hero = self.scene(case)
                for step in range(0, len(held["plays"]["tx"]), 3):
                    values.go(10 + step / 2.0)
                    has = {name: values.number(hero, plug) for name, plug in CHANNELS.items()}
                    wants = {name: held["plays"][name][step] for name in CHANNELS}
                    for name in ("tx", "ty"):
                        self.assertAlmostEqual(has[name], wants[name], delta=2e-3, msg=f"{name} at {values.frame}")
                    one, two = (ptk.MaMatrix.rotation(angles) for angles in ([has[a] for a in ("rx", "ry", "rz")], [math.radians(wants[a]) for a in ("rx", "ry", "rz")]))
                    self.assertLess(max(abs(a - b) for a, b in zip(one, two)), 1e-4, f"turned at {values.frame}")

    def test_a_source_in_a_namespace_names_what_is_in_it(self):
        """A file referenced under a namespace names what its sources move as it did alone (Maya 2025), though the
        scene over it has another of that name."""
        with tempfile.TemporaryDirectory() as folder:
            part, whole = Path(folder, "part.ma"), ptk.MaText.new(linear="cm", angle="deg", time="film")
            part.write_text(self.cases["one"]["ma"], encoding="utf-8")
            whole.make("transform", "hero")
            whole.read(str(part), "part:")
        values, (hero,) = ptk.MaEval(whole), whole.find("part:hero")
        self.assertTrue(values.editor.alone(hero))
        self.assertEqual({clip.source.name.partition(":")[0] for clip in values.editor.clips}, {"part"})

    def test_what_only_maya_works_out_stands_and_is_said(self):
        for case, why in UNKNOWN.items():
            with self.subTest(case):
                values, hero = self.scene(case)
                source = values.source(hero, "translateX")
                values.go(24.0)
                self.assertEqual(values.number(hero, "translateX"), values.stored(*source))
                self.assertFalse(values.works_out(*source))
                self.assertEqual(values.editor.left(), why)
                self.assertFalse(values.editor.alone(hero))

    def test_a_composition_that_does_not_play_is_said_and_a_muted_clip_is_not(self):
        self.assertEqual(self.scene("othercomp1")[0].editor.left(), {"B": "a composition that does not play"})
        for case in ("mute", "tmute", "solo"):
            values, _hero = self.scene(case)
            self.assertEqual(([clip.laid.name for clip in values.editor.plays], values.editor.left()), (["A"], {}), case)

    def test_how_far_a_mean_of_angles_is_from_the_turn_maya_makes(self):
        values, hero = self.scene("one")
        self.assertEqual(values.editor.bends(hero), 0.0)
        values, hero = self.scene("fade")
        self.assertAlmostEqual(values.editor.bends(hero), 15.47, delta=0.01)
        values, hero = self.scene("qfade")
        self.assertTrue(values.plays_quaternion(hero))
        self.assertAlmostEqual(values.editor.bends(hero, True), 2.66, delta=0.01)

    def test_the_clips_are_strips_of_their_tracks(self):
        values, _hero = self.scene("split")
        clips = [clip.laid for clip in values.editor.clips]
        self.assertEqual([(clip.name, clip.track, clip.start, clip.first, clip.last, clip.scale) for clip in clips], [("A", "track1", 20.0, 1.0, 6.0, 2.0), ("A1", "track1", 30.0, 6.0, 11.0, 2.0)])
        strips, plays = ptk.ClipTracks.stack(clips, [{0, 1}])
        self.assertEqual((len(plays), [strip.lane for strip in strips]), (1, [0, 0]))

    def test_each_case_is_written_as_maya_writes_it(self):
        """Its clips taken out and written anew: the same clips, of as many nodes, that play the same
        (which Maya 2025 was seen to do of each)."""
        kinds = lambda text: sorted(node.type for node in text.nodes.values() if node.type.startswith(("timeEditor", "animCurve")) and not node.default)  # noqa: E731
        told = lambda values: [(replace(clip.laid, weight=0, fade=""), clip.mute, sorted(clip.gives)) for clip in values.editor.clips]  # noqa: E731
        for case, held in self.cases.items():
            values, hero = self.scene(case)
            text, clips, was, had, stands = values.scene, values.editor.clips, told(values), kinds(values.scene), values.number(hero, "translateY")
            if case in UNKNOWN or any(clip.start != clip.laid.start for clip in clips):
                continue
            with self.subTest(case):
                weights = [values.source(clip.node, "clipWeight") for clip in clips] + [values.source(values.editor.tracks, "crossfade[0].crossfadeCurve")]
                text.drop(*(node.id for node in text.nodes.values() if node.type in (ptk.MaTimeEditor.CLIP, ptk.MaTimeEditor.TRACKS, ptk.MaTimeEditor.GIVES, ptk.MaTimeEditor.PLAYS)), *(fed[0].id for fed in weights if fed))
                text.put(hero, "ty", stands)  # which a muted clip alone gives
                values.forget(wires=True)
                ptk.MaTimeEditor(values, clips).write("Scene")
                text = self.again(text)
                values, hero = ptk.MaEval(text), text.find("hero")[0]
                self.assertEqual(told(values), was)
                if case != "othercomp1":
                    self.assertEqual(kinds(text), had)
                for step in range(0, len(held["plays"]["tx"]), 3):
                    values.go(10 + step / 2.0)
                    for name in ("tx", "ty"):
                        self.assertAlmostEqual(values.number(hero, CHANNELS[name]), held["plays"][name][step], delta=2e-3, msg=f"{name} at {values.frame}")
                    one, two = (ptk.MaMatrix.rotation(angles) for angles in ([values.number(hero, CHANNELS[a]) for a in ("rx", "ry", "rz")], [math.radians(held["plays"][a][step]) for a in ("rx", "ry", "rz")]))
                    self.assertLess(max(abs(a - b) for a, b in zip(one, two)), 1e-4, f"turned at {values.frame}")

    def test_a_wire_of_a_node_every_scene_shares_names_it_from_the_root(self):
        """An import puts a file's own nodes in a namespace, and such a node (``-s``) is the scene's
        own, at the root: named without a colon, its wire is left out (Maya 2025), so the
        composition hung on no Time Editor, and a camera of Maya's own lost its keys."""
        text = self.scene("one")[0].scene
        ptk.MaTimeEditor(ptk.MaEval(text), []).write("Other")
        view = text.make("transform", "persp")
        camera, zoom = text.make("camera", "perspShape", view), text.make("animCurveTU", "zoom")
        view.shared = camera.shared = True
        text.wire(zoom, "o", camera, "fl")
        with tempfile.TemporaryDirectory() as folder:
            said = Path(text.write(str(Path(folder) / "scene.ma"))).read_text().splitlines()
        self.assertEqual(len([line for line in said if line.startswith('connectAttr ":timeEditor.cmp[')]), 2)
        self.assertIn('connectAttr "zoom.o" ":perspShape.fl";', said)
        self.assertIn('createNode camera -s -n "perspShape" -p "persp";', said)

    def test_what_plays_as_its_keys_do_is_laid_and_the_rest_stays_keys(self):
        """Three things one source moves: two whose keys its clip plays, which are one clip of two
        nodes, and one whose keys go elsewhere."""
        keys = lambda name, *values: f'createNode animCurveTL -n "{name}";\n\tsetAttr ".tan" 2;\n\tsetAttr -s {len(values)} ".ktv[0:{len(values) - 1}]" ' + " ".join(f"{t} {v}" for t, v in values) + ";\n"  # noqa: E731
        text = '//Maya ASCII 2025 scene\nrequires maya "2025";\n' + "".join(f'createNode transform -n "{name}";\n' for name in ("one", "two", "other"))
        text += 'createNode timeEditorAnimSource -n "Walk";\n\tsetAttr ".s" 1;\n\tsetAttr ".d" 10;\n' + "".join(f'\tsetAttr ".an[{i}].at" -type "string" "{name}.translateX";\n' for i, name in enumerate(("one", "two", "other")))
        text += "".join(keys(f"{name}_walk", (1, 0), (11, 10)) for name in ("one", "two", "other"))
        text += keys("one_x", (5, 0), (15, 10)) + keys("two_x", (5, 0), (15, 10)) + keys("other_x", (5, 0), (15, 7))
        text += "".join(f'connectAttr "{name}_walk.o" "Walk.an[{i}].as";\nconnectAttr "{name}_x.o" "{name}.tx";\n' for i, name in enumerate(("one", "two", "other")))
        text = ptk.MaText.parse(text.encode())
        values, laid, source = ptk.MaEval(text), ptk.LaidClip("Walk", 5.0, 1.0, 11.0, name="Walk", track="Track"), text.find("Walk")[0]
        turned = ptk.MaTimeEditor.play(values, {name: [(laid, source, False, [text.find(name)[0].id])] for name in ("one", "two", "other")}, (1, 30), "Composition1")
        self.assertEqual(turned, {"one": 0.0, "two": 0.0})
        text = self.again(text)
        values = ptk.MaEval(text)
        self.assertEqual([(clip.laid.name, clip.laid.track, clip.laid.start, len(clip.gives)) for clip in values.editor.clips], [("Walk", "Track", 5.0, 2)])
        self.assertEqual([len(text.find(name)) for name in ("one_x", "two_x", "other_x")], [0, 0, 1])
        values.go(10.0)
        self.assertEqual([round(values.number(text.find(name)[0], "translateX"), 5) for name in ("one", "two", "other")], [5.0, 5.0, 3.5])

    def test_how_far_each_node_turns_costs_what_moves_it(self):
        """Bug, fixed 2026-12-31: every channel of every clip was gone through anew for each node."""

        class Gives(dict):
            """What a clip gives, which counts how many channels are gone through."""

            met = 0

            def __iter__(self):
                Gives.met += len(self)
                return super().__iter__()

        text = ptk.MaText.new()
        nodes = [text.make("joint", f"j{at}") for at in range(40)]
        source, laid = text.make("timeEditorAnimSource", "Walk"), ptk.LaidClip("Walk", 1.0, 1.0, 11.0, name="Walk", track="Track")
        rows = [(node, plug, 0.0) for node in nodes for plug in ("translateX", "translateY")]
        held = {node.name: [(laid, source, False, [node.id])] for node in nodes}
        clip = ptk.MaTimeClip
        made = lambda *said, gives, **more: clip(*said, gives=Gives(gives), **more)  # noqa: E731
        with mock.patch.object(ptk.MaClips, "rows", lambda _values, _source: rows), mock.patch("pythontk.file_utils.ma_file.ma_time_editor.MaTimeClip", made):
            ptk.MaTimeEditor.play(ptk.MaEval(text), held, (1, 2), "Composition1")
        self.assertLess(Gives.met, 8 * len(rows))


if __name__ == "__main__":
    unittest.main()

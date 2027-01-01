# !/usr/bin/python
# coding=utf-8
"""The clips Maya's Key Stash keeps, read of a ``.ma`` and written into one.

``ma_parked`` in ``fixtures`` was made with Maya's own Key Stash: ``{"clips": [{"label",
"metadata", "objects", "curves": [{"plug", "keys", "plays"}]}]}``.
"""

import gzip
import json
import os
import shutil
import tempfile
import unittest

from pythontk import CurveKey, KeyCurve, MaEval, MaKeyStash, MaParts, MaReading, MaText, MaTextScene, Scope, StashedClip
from pythontk.file_utils.ma_file.ma_records import MaRecords

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "ma_parked")


def line(*keys):
    """A curve that goes straight between *keys*, ``(frame, value)``."""
    return KeyCurve([CurveKey(float(time), float(value), interpolation="linear") for time, value in keys])


class TestMaKeyStash(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.mkdtemp()
        cls.addClassCleanup(shutil.rmtree, cls.folder, True)
        cls.path = os.path.join(cls.folder, "parked.ma")
        with gzip.open(FIXTURE + ".ma.gz", "rb") as said, open(cls.path, "wb") as plain:
            plain.write(said.read())
        with gzip.open(FIXTURE + ".json.gz", "rt", encoding="utf-8") as said:
            cls.truth = json.load(said)["clips"]

    def scene(self, path=None):
        return MaTextScene(MaText.load(path or self.path))

    # ------------------------------------------------------------------ read
    def test_each_clip_is_read_with_the_plug_its_keys_left(self):
        clips = MaKeyStash.read(self.scene(), self.path)
        self.assertEqual([clip.label for clip in clips], [clip["label"] for clip in self.truth])
        self.assertEqual(clips[0].metadata, {"note": "kept for later"})
        for clip, want in zip(clips, self.truth):
            self.assertEqual(sorted(f"{said['node'].name}.{said['plug']}" for said in clip.curves), sorted(row["plug"] for row in want["curves"]))

    def test_a_clip_is_a_take_that_plays_nothing(self):
        """Bug: keys a person parked stayed in the file they left; nothing told of them."""
        reading = MaReading(self.path)
        live = reading.nodes.curves()
        takes = reading.nodes.takes()
        reading.nodes.parked = reading.parked()
        self.assertEqual(reading.nodes.takes()[: len(takes)], takes)
        self.assertEqual(len(reading.nodes.takes()), len(takes) + len(self.truth))
        self.assertIs(reading.nodes.curves(), live)
        names = {uid: held.node.name for uid, held in reading.nodes.nodes.items()}
        for take, want in zip(reading.nodes.takes()[len(takes) :], self.truth):
            got = {}
            for uid, moves in reading.nodes.curves(take).items():
                for prop, channels in moves.items():
                    got.update({f"{names[uid]}.{prop}{'XYZ'[axis] if prop in reading.nodes.MOVES else ''}": held for axis, held in channels.items()})
            self.assertEqual(sorted(got), sorted(row["plug"] for row in want["curves"]))
            for row in want["curves"]:
                keys, held = row["keys"], got[row["plug"]]
                self.assertEqual([round(key.time, 6) for key in held.curve.keys], [time for time, _v in keys])
                first, last = keys[0][0], keys[-1][0]
                for step, value in enumerate(row["plays"]):
                    self.assertAlmostEqual(held.curve.evaluate(first + (last - first) * step / 8.0), value, places=4, msg=row["plug"])

    def test_a_curve_or_a_node_that_is_gone_is_no_part_of_its_clip(self):
        scene = self.scene()
        text = scene.scene
        text.drop(*[uid for uid, node in text.nodes.items() if node.name in ("box_page__keyStash", "ball")])
        clips = MaKeyStash.read(scene, self.path)
        self.assertNotIn("page", [said["plug"] for said in clips[0].curves])
        self.assertEqual([clip.label for clip in clips], ["box middle", "arm swing"])

    # ------------------------------------------------------------------ written
    def made(self):
        text = MaText.new()
        ball = text.make("transform", "ball")
        live = text.make("animCurveTL", "ball_translateX")
        MaParts(text).key(live, line((1, 0.0), (20, 5.0)))
        text.wire(live, "o", ball, "translateX")
        clip = StashedClip(
            7, "kept", [], created="2026-12-01T10:00:00", source_shot_id=4, metadata={"by": "a person"},
            curves=[
                {"node": ball, "plug": "translateX", "curve": line((5, 1.0), (9, 2.0))},
                {"node": ball, "plug": "rotateZ", "curve": line((5, 30.0))},
            ],
        )  # fmt: skip
        return text, ball, live, clip

    def written(self, **options):
        text, _ball, _live, clip = self.made()
        path = os.path.join(self.folder, f"{self.id()}.ma")
        text.path = path
        MaKeyStash.write(MaTextScene(text), path, [clip], 24.0, **options)
        text.write(path)
        return self.scene(path), path

    def test_a_clip_written_is_read_as_it_was(self):
        scene, path = self.written()
        (clip,) = MaKeyStash.read(scene, path)
        self.assertEqual((clip.label, clip.created, clip.source_shot_id, clip.metadata), ("kept", "2026-12-01T10:00:00", 4, {"by": "a person"}))
        self.assertEqual(clip.objects, ["|ball"])
        got = {said["plug"]: [(key.time, round(key.value, 6)) for key in scene.key_curve(said["curve"]).keys] for said in clip.curves}
        self.assertEqual(got, {"translateX": [(5.0, 1.0), (9.0, 2.0)], "rotateZ": [(5.0, 30.0)]})

    def test_what_plays_is_not_what_is_parked(self):
        scene, _path = self.written()
        ball = scene.scene.find("ball")[0]
        self.assertEqual(scene.scene.nodes[ball.sources["translateX"][0]].name, "ball_translateX")
        self.assertNotIn("rotateZ", ball.sources)
        self.assertEqual(MaEval(scene.scene).number(ball, "rotateZ"), 0.0)

    def test_the_copies_are_kept_as_mayas_key_stash_keeps_them(self):
        """Locked, by a node that lists them, so an Optimize Scene Size leaves them be."""
        scene, path = self.written()
        with open(path, encoding="utf-8") as said:
            text = said.read()
        self.assertEqual(text.count("lockNode -l 1"), 2)
        keeper = scene.scene.find(MaKeyStash.REGISTRY)[0]
        self.assertEqual(keeper.type, "network")
        self.assertIn(MaKeyStash.MARKER, keeper.added)

    def test_a_clip_follows_its_shot_to_the_number_it_has_in_the_file(self):
        scene, path = self.written(shots={4: 2})
        self.assertEqual(MaKeyStash.read(scene, path)[0].source_shot_id, 2)
        scene, path = self.written(shots={3: 2})  # its own did not come
        self.assertIsNone(MaKeyStash.read(scene, path)[0].source_shot_id)

    def test_the_same_clips_are_the_same_file(self):
        first, second = (open(self.written()[1], encoding="utf-8").read() for _ in range(2))
        self.assertEqual(first, second)

    def test_no_clip_leaves_no_trace(self):
        text = MaText.new()
        self.assertEqual(MaKeyStash.write(MaTextScene(text), "", [], 24.0), [])
        self.assertEqual(text.find(MaKeyStash.REGISTRY), [])
        text.write(path := os.path.join(self.folder, "none.ma"))
        self.assertEqual([MaKeyStash.is_in(path), MaKeyStash.is_in(self.path), MaKeyStash.is_in(self.written()[1])], [False, True, True])

    def test_keys_beneath_a_constraint_are_the_nodes_own(self):
        """A channel a constraint takes in part is keyed on the mix, and what was parked of it
        is told by the node, as Maya's Key Stash tells it, and joins the curve beneath."""
        text, ball, live, clip = self.made()
        above = text.make("transform", "above")
        con, mix = text.make("pointConstraint", "ball_pointConstraint1", ball), text.make("pairBlend", "pairBlend1")
        text.wire(above, "t", con, "tg[0].tt")
        ball.sources.pop("translateX")
        text.wire(live, "o", mix, "inTranslateX1")
        text.wire(con, "ctx", mix, "inTranslateX2")
        text.wire(mix, "otx", ball, "tx")
        clip.curves = [{"node": ball, "plug": "translateX", "curve": line((5, 1.0), (9, 2.0))}]
        path = os.path.join(self.folder, "mixed.ma")
        MaKeyStash.write(MaTextScene(text), path, [clip], 24.0)
        text.write(path)
        scene = self.scene(path)
        (said,) = json.loads(MaRecords.of(scene, path).read(Scope.PRIVATE, "key_stash"))["clips"][0]["curves"]
        self.assertEqual((said["curve"]["name"], said["plug"]["name"], said["plug"]["attr"]), ("ball_translateX", "ball", "translateX"))
        (parked,) = MaReading(path).parked().values()
        self.assertEqual([(said["node"].name, said["plug"]) for said in parked.curves], [("ball", "translateX")])

    def test_what_a_clip_keys_of_no_transform_is_said(self):
        text, _ball, _live, clip = self.made()
        lens = text.make("camera", "camShape", text.make("transform", "cam"))
        clip.curves.append({"node": lens, "plug": "focalLength", "curve": line((5, 35.0), (9, 50.0))})
        path = os.path.join(self.folder, "lens.ma")
        MaKeyStash.write(MaTextScene(text), path, [clip], 24.0)
        text.write(path)
        reading = MaReading(path)
        (parked,) = reading.parked().values()
        self.assertEqual(sorted(said["plug"] for said in parked.curves), ["rotateZ", "translateX"])
        self.assertTrue(any("camShape.focalLength" in line for line in reading.notices), reading.notices)


if __name__ == "__main__":
    unittest.main()

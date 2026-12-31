#!/usr/bin/python
# coding=utf-8
"""Which files a scene wrote (``core_utils/engines/scene_export/writer_record.py``)
through an undo, a save, a copy and another scene. Added: 2026-12-24"""

import os
import shutil
import unittest

from pythontk import (
    PendingFiles,
    RecordSpec,
    SceneRecords,
    SceneStoreBase,
    Scope,
    TempArtifacts,
)
from pythontk.core_utils.engines.scene_export.writer_record import WriterRecord

from conftest import BaseTestCase

WRITTEN = RecordSpec(
    "drawn_images",
    Scope.PRIVATE,
    1,
    owner="Tool",
    description="image to the scene file that wrote it",
    envelope=False,
    merge=SceneRecords.Merge.OWN,
    paths=True,
    stamps=True,
)
DIGESTS = RecordSpec(
    "drawn_digests",
    Scope.PRIVATE,
    1,
    owner="Tool",
    description="image to the digest of what was drawn",
    envelope=False,
    merge=SceneRecords.Merge.OWN,
)


def scene(path=""):
    """A scene of its own: a store that holds two records' text, and its file."""

    class Store(SceneStoreBase):
        texts, file = {}, path

        @classmethod
        def read(cls, scope, key):
            return cls.texts.get(key)

        @classmethod
        def write(cls, scope, key, text):
            cls.texts = {**cls.texts, key: text} if text else {
                k: v for k, v in cls.texts.items() if k != key
            }

        @classmethod
        def scene_path(cls):
            return cls.file

        @classmethod
        def records(cls):
            return [WRITTEN, DIGESTS]

    return Store


class TestWriterRecord(BaseTestCase):
    def setUp(self):
        super().setUp()
        store = TempArtifacts("test_writer_record", policy="scoped")
        self.addCleanup(store.cleanup)
        self.folder = store.dir_path().replace("\\", "/")
        self.addCleanup(WriterRecord._session.clear)
        PendingFiles.session().discard()
        self.addCleanup(PendingFiles.session().settle)

    def _file(self, name, text="a scene"):
        path = f"{self.folder}/{name}"
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write(text)
        return path

    def _record(self, store, digests=DIGESTS):
        return WriterRecord(store, WRITTEN, digests)

    def _drawn(self, store, name, text="drawn"):
        path = self._file(name, text)
        self._record(store).stamp([path])
        return path

    def test_a_scene_wrote_what_it_stamped(self):
        store = scene(self._file("shot.ma"))
        box = self._file("maps/Box.png", "box")
        self.assertFalse(self._record(store).wrote(box))
        self._record(store).stamp([box, self._file("Crate.png")])
        writers, digests = self._record(store).entries
        self.assertEqual(writers, {"maps/box.png": "shot.ma", "crate.png": "shot.ma"})
        self.assertEqual(digests["maps/box.png"], self._record(store).digest(box))
        for path in (box, box.upper() if os.name == "nt" else box):
            self.assertTrue(self._record(store).wrote(path), path)
        self.assertFalse(self._record(store).wrote(self._file("maps/Box_1.png")))
        self.assertFalse(
            self._record(store).wrote(self._file("other/Box.png", "box")), "one name in two folders"
        )

    @unittest.skipUnless(os.name == "nt", "a junction is a folder link of Windows")
    def test_a_file_reached_by_another_way_is_the_same_file(self):
        """The project opened through a junction, or an image named through one."""
        from _winapi import CreateJunction

        image = self._file("Room/sourceimages/Box.png")
        CreateJunction(f"{self.folder}/Room", f"{self.folder}/Away")
        self.addCleanup(os.rmdir, f"{self.folder}/Away")
        ways = [f"{self.folder}/{name}/scenes/box.ma" for name in ("Room", "Away")]
        for wrote, reads in (ways, ways[::-1]):
            with self.subTest(wrote):
                WriterRecord._session.clear()
                store = scene(self._file(wrote[len(self.folder) + 1 :]))
                store.project_root = classmethod(
                    lambda cls: os.path.dirname(os.path.dirname(cls.file))
                )
                self._record(store).stamp([image.replace("/Room/", f"/{wrote.split('/')[-3]}/")])
                store.file = reads
                for path in (image, image.replace("/Room/", "/Away/"), image.upper()):
                    self.assertTrue(self._record(store).wrote(path), path)
                self.assertEqual(len(self._record(store).writers), 1)

    def test_a_file_written_over_by_another_is_not_as_it_was_written(self):
        store = scene(self._file("shot.ma"))
        box = self._drawn(store, "Box.png")
        self.assertTrue(self._record(store).is_current(box))
        self._file("Box.png", "another scene's")
        self.assertFalse(self._record(store).wrote(box))
        self.assertFalse(self._record(store).is_current(box))
        os.remove(box)
        self.assertFalse(self._record(store).wrote(box))
        self.assertFalse(self._record(store).is_current(box))
        self.assertTrue(self._record(store).is_current(self._file("New.png")), "not known")

    def test_a_copy_of_the_scene_wrote_none_of_it(self):
        store = scene(self._file("shot_v1.ma"))
        box = self._drawn(store, "Box.png")
        store.file = self._file("shot_v2.ma")  # a Save As: the records ride along
        self.assertFalse(self._record(store).wrote(box))
        self.assertTrue(self._record(store).is_current(box), "as the first one drew it")
        other = self._drawn(store, "Box_1.png")
        self.assertEqual(
            self._record(store).writers, {"box.png": "shot_v1.ma", "box_1.png": "shot_v2.ma"}
        )
        store.file = f"{self.folder}/shot_v1.ma"
        self.assertTrue(self._record(store).wrote(box))
        self.assertFalse(self._record(store).wrote(other))

    def test_an_undo_takes_the_record_back_and_not_what_was_written(self):
        """The file stays on disk: not known as the scene's, each redraw after an
        undo left one more. What it holds is not what the record says was drawn."""
        for path in ("", self._file("shot.ma")):
            with self.subTest(path=path):
                store = scene(path)
                box = self._drawn(store, "Box.png")
                before = store.texts
                self._drawn(store, "Box.png", "drawn again")
                store.texts = before
                self.assertTrue(self._record(store).wrote(box))
                self.assertFalse(self._record(store).is_current(box))
                store.texts = {}
                self.assertTrue(self._record(store).wrote(box))
                self.assertFalse(self._record(scene(self._file("b.ma"))).wrote(box))
                self._file("Box.png", "another scene's, since")
                self.assertFalse(self._record(store).wrote(box))

    def test_what_an_unsaved_scene_wrote_is_its_own_until_another_file_holds_it(self):
        store = scene()
        box = self._drawn(store, "maps/Box.png")
        self.assertEqual(self._record(store).writers, {"box.png": ""})
        self.assertTrue(self._record(store).wrote(box))
        path = self._file("shot.ma")
        SceneRecords.stamp_unsaved(store, store.writer_stamp_of(path))
        store.file = path
        WriterRecord._session.clear()
        self.assertTrue(self._record(store).wrote(box))
        self._record(store).stamp([box])
        self.assertEqual(self._record(store).writers, {"maps/box.png": "shot.ma"})

    def test_an_unsaved_scene_is_told_apart_from_the_next_whatever_an_undo_took(self):
        """Bug: it was told by the node its records are on, which the rollback of a
        preview deletes with the first of them. Fixed: 2026-12-25"""
        store = scene()
        path = self._drawn(store, "Box.png")
        author = self._record(store).author
        store.texts = {}  # the undo, the node with it
        self.assertTrue(self._record(store).wrote(path))
        self.assertEqual(self._record(store).author, author)
        PendingFiles.session().discard()  # another scene
        self.assertFalse(self._record(scene()).wrote(path))
        self.assertNotEqual(self._record(scene()).author, author)

    def test_each_scene_file_signs_as_itself_however_it_is_reached(self):
        a, b = (scene(self._file(f"{name}.ma")) for name in "ab")
        author = self._record(a).author
        self.assertRegex(author, r"^[0-9a-f]{16}$", "no path in it")
        self.assertNotEqual(self._record(b).author, author)
        if os.name == "nt":
            a.file = a.file.upper()
        self.assertEqual(self._record(a).author, author)

    def test_a_file_is_new_until_it_is_saved_with(self):
        """Bug: a name the scene wrote and no longer reads was written over, though
        a saved scene that imported it still did. Fixed: 2026-12-25"""
        store, pending = scene(self._file("shot.ma")), PendingFiles.session()

        def draw(name, text):
            path = f"{self.folder}/{name}"
            with self._record(store).writing(path):
                self._file(name, text)
            return path

        box = draw("Box.png", "one")
        self.assertTrue(self._record(store).wrote(box))
        self.assertTrue(pending.is_new(draw("Box.png", "two")), "written again")
        pending.saving(store.file)
        self.assertFalse(pending.is_new(draw("Box.png", "three")))
        theirs = self._file("Air.png", "another scene's")
        with self._record(store).writing(theirs):
            pass
        self.assertFalse(pending.is_new(theirs))
        for gone in ("held aside", "deleted"):
            with self.subTest(gone):
                pending.saving(store.file)
                os.remove(box)
                if gone == "deleted":
                    WriterRecord._session.clear()  # drawn in an earlier session
                    self._record(store).forget([box])
                crate = draw(f"{gone}.png", "one")
                os.remove(crate)
                self._record(store).forget([crate])
                for text in ("two", "three"):
                    for name in ("Box.png", f"{gone}.png"):
                        self.assertTrue(pending.is_new(draw(name, text)))
                pending.discard()
                self.assertTrue(os.path.isfile(box) and os.path.isfile(crate))

    def test_a_record_kept_for_an_action_is_read_once_and_written_through(self):
        store = scene(self._file("shot.ma"))
        box, reads = self._drawn(store, "Box.png"), []
        read = store.read.__func__
        store.read = classmethod(lambda cls, *key: reads.append(key) or read(cls, *key))
        kept = WriterRecord(store, WRITTEN, DIGESTS, keep=True)
        for _ in range(3):
            self.assertTrue(kept.wrote(box) and kept.is_current(box))
        self.assertEqual(len(reads), 2, "once a record")
        crate = self._file("Crate.png")
        kept.stamp([crate])
        self.assertTrue(kept.wrote(crate) and self._record(store).wrote(crate))
        kept.writers.clear()
        kept.forget([box])
        self.assertFalse(kept.wrote(box) or self._record(store).wrote(box))
        self.assertTrue(kept.wrote(crate))

    def test_a_scene_renamed_or_moved_with_its_project_still_wrote_it(self):
        store = scene(self._file("first/shot.ma"))
        self._drawn(store, "first/Box.png")
        WriterRecord._session.clear()
        os.rename(store.file, f"{self.folder}/first/room.ma")
        store.file = f"{self.folder}/first/room.ma"
        self.assertTrue(self._record(store).wrote(f"{self.folder}/first/Box.png"))
        shutil.move(f"{self.folder}/first", f"{self.folder}/moved")
        store.file = f"{self.folder}/moved/room.ma"
        self.assertTrue(self._record(store).wrote(f"{self.folder}/moved/Box.png"))

    def test_a_file_removed_is_forgotten(self):
        store = scene(self._file("shot.ma"))
        box, crate = self._drawn(store, "Box.png"), self._drawn(store, "Crate.png")
        self._record(store).forget([box, "never.png"])
        self.assertFalse(self._record(store).wrote(box))
        self.assertTrue(self._record(store).wrote(crate))
        self._record(store).forget([crate])
        self.assertEqual(store.texts, {}, "an empty record is cleared")

    def test_a_new_file_drops_the_entries_of_those_gone_from_its_folder(self):
        store = scene(self._file("shot.ma"))
        gone, other = self._drawn(store, "maps/Box.png"), self._drawn(store, "other/Box.png")
        os.remove(gone)
        os.remove(other)
        self._drawn(store, "other/Box.png")
        self.assertEqual(len(self._record(store).writers), 2, "none is new")
        os.remove(other)
        self._drawn(store, "maps/Crate.png")
        for entries in self._record(store).entries:
            self.assertEqual(sorted(entries), ["maps/crate.png", "other/box.png"])

    def test_the_entries_of_before_are_put_back(self):
        store = scene(self._file("shot.ma"))
        box = self._drawn(store, "Box.png")
        before = self._record(store).entries
        self._record(store).forget([box])
        self._record(store).restore(before)
        self.assertEqual(self._record(store).entries, before)

    def test_a_record_already_true_is_not_written_again(self):
        store = scene(self._file("shot.ma"))
        box = self._drawn(store, "Box.png")
        store.write = classmethod(lambda *_: self.fail("written again"))
        self._record(store).stamp([box])
        self._record(store).forget([self._file("Crate.png")])

    def test_a_record_of_names_alone_goes_by_the_name(self):
        """As the lightmaps' record does: no digests, one entry a file name."""
        store = scene(self._file("shot.ma"))
        self._record(store, None).stamp(["Lm_A.exr"])
        self.assertEqual(store.texts.keys(), {"drawn_images"})
        self.assertEqual(self._record(store, None).writers, {"lm_a.exr": "shot.ma"})
        self.assertTrue(self._record(store, None).wrote("LM_a.exr"))
        store.file = self._file("shot_v2.ma")
        self.assertFalse(self._record(store, None).wrote("lm_a.exr"))


if __name__ == "__main__":
    unittest.main()

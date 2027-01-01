#!/usr/bin/python
# coding=utf-8
"""Which image of a shadow rig a scene may write over or delete
(``core_utils/engines/lighting/shadow_images.py``): one this scene wrote, which
still holds what was written and nothing else in it reads. What every action of
the rig does with one that is not.
Added: 2026-12-24"""

import contextlib
import os
import stat
import unittest
import unittest.mock

from pythontk import ExportContext, FileUtils, MaterialFamilies, PendingFiles, ShadowRecord
from pythontk.core_utils.engines.lighting.shadow_images import ShadowImages

from test_shadow_rig_base import HORIZON, PROJECTED, Rig, ShadowSceneCase

CHANGED = {ShadowRecord.HORIZON_KEY: "of another shape"}


class TestShadowImages(ShadowSceneCase):
    def _shows(self, plane):
        """The shade *plane* shows: the texels its UVs lead to."""
        pixels = self.host.read_png(plane.image)
        height, width = pixels.shape[:2]
        (u0, v0), _, (u1, v1), _ = plane.uvs
        return int(pixels[int((1 - (v0 + v1) / 2) * height), int((u0 + u1) / 2 * width), 3])

    def _pair(self, packed, instance=False):
        """A rig, one that has nothing to do with it, and a copy of the first."""
        box, crate = self._drawn(packed)
        twin = box.copied("Box_shadow1", instance)
        self.host.scene.append(twin)
        return box, crate, twin

    def _delete(self, planes):
        doomed, previous = Rig._doomed_maps(planes), Rig._sampled_atlases()
        for plane in planes:
            self.host.scene.remove(plane)
        Rig.delete_orphaned_textures(doomed)
        Rig._repack_atlased(previous)

    # ------------------------------------------------------------ the predicate
    def test_an_image_may_be_written_by_all_three_or_not_at_all(self):
        box, crate = self._drawn(packed=False)
        path = box.image
        self.assertTrue(ShadowImages(Rig).may_write(path, [box]))
        self.assertFalse(ShadowImages(Rig).may_write(path), "its plane reads it")
        self.assertFalse(ShadowImages(Rig).may_write(path, [crate]))
        twin = box.copied("Box_shadow1")
        self.host.scene.append(twin)
        self.assertFalse(ShadowImages(Rig).may_write(path, [box]), "a copy reads it")
        self.assertTrue(ShadowImages(Rig).may_write(path, [box, twin]))
        self.host.textures = [path.upper() if os.name == "nt" else path]
        self.assertFalse(ShadowImages(Rig).may_write(path, [box, twin]), "another object")
        self.host.textures = []
        with open(path, "ab") as f:
            f.write(b"painted on")
        self.assertFalse(ShadowImages(Rig).may_write(path, [box, twin]), "not as written")

    def test_a_tile_of_an_atlas_is_its_planes_alone(self):
        box, crate, twin = self._pair(packed=True)
        images, atlas = ShadowImages(Rig), PROJECTED.atlas
        self.assertTrue(images.writable_for(crate, atlas))
        self.assertFalse(images.writable_for(box, atlas), "its copy shows the same tile")
        self.host.scene.remove(twin)
        self.assertTrue(ShadowImages(Rig).writable_for(box, atlas))
        self.assertFalse(ShadowImages(Rig).may_write(box.image, [box]), "of the whole")

    # --------------------------------------------------- two scenes, one picture
    def test_two_scenes_never_write_the_same_bytes(self):
        """Bug: a scene that came to stand in another project read its record there
        as naming that project's files, and took an equal picture for its own.
        Fixed: 2026-12-25"""

        def drawn(project, name):
            self._open(project, name)
            planes = self._rigs("Box_shadow", rig_type="horizon")
            Rig.pack_atlas()
            return self.host, planes

        def saved_there(scene):
            scene.save(f"{self.folder}/Second/scenes/shot.ma")

        def file_moved_there(scene):
            to = f"{self.folder}/Second/scenes/shot.ma"
            os.rename(scene.file, to)
            scene.file, scene.folder = to, f"{self.folder}/Second/textures"

        for name, came in ((None, saved_there), ("shot.ma", file_moved_there)):
            with self.subTest(came.__name__):
                was, self.folder = self.folder, f"{self.folder}/{came.__name__}"
                drawn("Second", "z.ma")
                theirs = self._files()
                self._another_session()
                scene, planes = drawn("First", name)
                shown = self.host.read_png(planes[0].image).tobytes()
                self._another_session()
                came(scene)
                self.assertEqual(
                    self.host.read_png(f"{self.folder}/Second/textures/Box_shadow.png").tobytes(),
                    self.host.read_png(Rig._reads(planes[0])[PROJECTED.texture]).tobytes(),
                    "one picture",
                )
                Rig.shade = 90
                Rig.refresh_silhouette()
                self._rigs("Box_shadow", rig_type="horizon")
                Rig.pack_atlas()
                self._delete(planes)
                after = self._files()
                self.assertEqual({k: after.get(k) for k in theirs}, theirs)
                self.assertTrue(shown)
                self.folder, Rig.shade = was, 200

    def test_a_name_another_scene_may_know_is_not_taken_again(self):
        """Bug: an image the scene wrote and no longer reads was written over, though
        a scene that had imported its rig still read it. Fixed: 2026-12-25"""
        names = lambda plane: {os.path.basename(p) for p in Rig._maps(plane)}  # noqa: E731
        self._open("First", "v1.ma")
        (box,) = self._rigs("Box_shadow")
        self.host.scene.remove(box)  # by hand, or an undo: its files stay
        (again,) = self._rigs("Box_shadow")
        self.assertEqual(names(again), names(box), "no saved scene read them")
        self.host.save(self.host.file)
        self.host.scene.remove(again)
        before, Rig.shade = self._files(), 90
        (third,) = self._rigs("Box_shadow")
        self.assertEqual(names(third), {"Box_1_shadow.png", "Box_1_horizon.png"})
        after = self._files()
        self.assertEqual({k: after[k] for k in before}, before)
        self.host.save(self.host.file)
        self._delete([third])
        for _pass in range(3):  # a preview's: built, taken back, its files left
            (fourth,) = self._rigs("Box_shadow")
            self.host.scene.remove(fourth)
        self.assertEqual(self._files().keys(), after.keys(), "over the names it deleted")

    def test_a_number_goes_before_what_tells_an_image_kind(self):
        """Bug: an engine that knows a map by the end of its name read
        ``Box_horizon_1.png`` as a picture and compressed it. Fixed: 2026-12-26"""
        self._open("First", "v1.ma")
        ends = {
            "Box_shadow.png": "Box_{}_shadow.png",
            "Box_horizon.png": "Box_{}_horizon.png",
            "Crate_2_Horizon.PNG": "Crate_2_{}_Horizon.PNG",
            "shadow_atlas_projected.png": "shadow_atlas_{}_projected.png",
            "shadow_atlas_horizon.png": "shadow_atlas_{}_horizon.png",
            "_shadow.png": "_{}_shadow.png",
            "blob.png": "blob_{}.png",
            "Box_shadow_plane.png": "Box_shadow_plane_{}.png",
        }
        for wanted, numbered in ends.items():
            with self.subTest(wanted):
                for name in (wanted, numbered.format(1), numbered.format(2)):
                    path = ShadowImages(Rig).free_path(wanted)
                    self.assertEqual(os.path.basename(path), name)
                    with open(path, "wb") as f:
                        f.write(b"another scene's")

    def test_a_copy_goes_by_the_name_without_the_number_it_took(self):
        """That a released version put last, too. A number of the rig's own name
        is none. Added: 2026-12-26"""
        cases = (
            ("Box_shadow", "Box_shadow_1.png", "Box_shadow.png"),
            ("Box_shadow", "Box_3_shadow.png", "Box_shadow.png"),
            ("Crate_2_shadow", "Crate_2_shadow.png", "Crate_2_shadow.png"),
            ("Crate_2_shadow", "Crate_2_1_shadow.png", "Crate_2_shadow.png"),
            ("ref:Crate_2_shadow", "Crate_2_shadow_4.png", "Crate_2_shadow.png"),
            ("ref:Crate_2_shadow", "Crate_2_shadow.png", "Crate_2_shadow.png"),
            ("Box_shadow", "blob_7.png", "blob.png"),
        )
        for plane, theirs, ours in cases:
            with self.subTest(plane=plane, theirs=theirs):
                was, self.folder = self.folder, f"{self.folder}/{plane.replace(':', '_')}{theirs}"
                self._open("First", "v1.ma")
                (box,) = self._rigs(plane)
                moved = f"{self.host.folder}/{theirs}"
                os.replace(box.image, moved)
                box.image = moved
                self._open("Second", "shot.ma", [box])
                Rig.refresh_silhouette()
                self.assertEqual(os.path.basename(box.image), ours)
                self.folder = was

    # -------------------------------------------------- closed without a save
    def test_a_scene_closed_unsaved_leaves_the_images_it_drew(self):
        """Bug: they were set aside at the close, the images of a rig pasted into
        another session, autosaved or exported by the application with them.
        Fixed: 2026-12-26"""
        for name in ("v1.ma", None):
            with self.subTest(saved=bool(name)):
                was, self.folder = self.folder, f"{self.folder}/{name}"
                self._open("First", name)
                self._rigs("Box_shadow", rig_type="horizon")
                Rig.pack_atlas()
                with self.host.undone():
                    self._rigs("Sky_shadow")
                held = self._files()
                PendingFiles.session().discard()
                self.assertEqual(self._files(), held)
                self._open("First", None)  # the next scene draws beside them
                (box,) = self._rigs("Box_shadow")
                self.assertEqual({k: self._files()[k] for k in held}, held)
                self.assertEqual(os.path.basename(box.image), "Box_1_shadow.png")
                self.folder = was

    def test_an_action_reads_the_scenes_records_once(self):
        """Each was read, and decoded, several times a plane: most of what an
        authoring publish of 20 rigs took. Added: 2026-12-25"""
        self._drawn()
        store, reads = self.host.records, []
        read = store.read.__func__
        store.read = classmethod(lambda cls, scope, key: reads.append(key) or read(cls, scope, key))
        keys = [spec.key for spec in Rig.RECORDS]
        acts = {
            "recalculate": Rig.refresh_silhouette,
            "publish": Rig.refresh_export_metadata,
            "export": lambda: Rig.export_record(ExportContext()),
            "pack": Rig.pack_atlas,
            "unpack": Rig.unpack_atlas,
            "follow source": Rig._stale_planes,
        }
        for act, run in acts.items():
            with self.subTest(act):
                reads.clear()
                run()
                self.assertEqual([key for key in keys if reads.count(key) > 1], [])
        self.assertIsNone(Rig._HELD)

    # ----------------------------------------------------------- a copied rig
    def test_a_copied_rig_is_drawn_apart_from_the_one_it_was_made_from(self):
        """Bug: Recalculate, or a mere export, of a rig copied in one scene drew
        over the images of the original. Fixed: 2026-12-24"""
        for packed in (False, True):
            for acts in ("the copy", "both", "the original", "export", "bake"):
                with self.subTest(acts, packed=packed):
                    was, self.folder = self.folder, f"{self.folder}/{acts}{packed}"
                    Rig.shades = {}
                    box, crate, twin = self._pair(packed)
                    before, reads = self._files(), {id(p): Rig._reads(p) for p in (box, crate)}
                    Rig.shades = {"Box_shadow1": 90}
                    twin.stamps.update(CHANGED)
                    if acts == "export":
                        Rig.export_record(ExportContext())
                    elif acts == "bake":
                        self.assertEqual(Rig.bake_horizon_maps(), [twin])
                    else:
                        chosen = {"both": None, "the copy": [twin], "the original": [box]}[acts]
                        Rig.refresh_silhouette(chosen)
                    after = self._files()
                    if acts != "the original":  # it is the one that moves on, then
                        self.assertEqual({k: after[k] for k in before if "atlas" not in k},
                                         {k: v for k, v in before.items() if "atlas" not in k})
                        self.assertEqual({id(p): Rig._reads(p) for p in (box, crate)}, reads)
                    shades = [200, 200, 90 if acts in ("the copy", "both") else 200]
                    self.assertEqual([self._shows(p) for p in (box, crate, twin)], shades)
                    self.assertEqual([Rig.silhouette_is_stale(p) for p in (box, crate)], [False] * 2)
                    self.folder = was

    def test_planes_that_share_a_mesh_or_a_material_are_packed_and_unpacked_apart(self):
        """Bug: an unpack of one instance moved the UVs of the other, which went
        on sampling the atlas. Fixed: 2026-12-24"""
        box, _crate, twin = self._pair(packed=False, instance=True)
        Rig.shades = {"Box_shadow1": 90}
        Rig.refresh_silhouette([twin])
        twin.mesh = box.mesh
        Rig.pack_atlas()
        self.assertEqual([self._shows(p) for p in (box, twin)], [200, 90])
        self.assertIsNot(twin.mesh, box.mesh)
        twin.mesh, twin.material = box.mesh, box.material
        twin.stamps.update(box.stamps)
        Rig.unpack_atlas([twin])
        self.assertEqual([Rig.plane_is_atlased(p) for p in (box, twin)], [True, False])
        self.assertEqual([self._shows(p) for p in (box, twin)], [200, 200])

    def test_an_image_two_planes_share_stays_with_the_last_of_them(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                was, self.folder = self.folder, f"{self.folder}/{packed}"
                box, crate, twin = self._pair(packed)
                own = Rig._maps(box)
                self._delete([twin])
                self.assertEqual([os.path.isfile(p) for p in own], [True, True])
                self.assertEqual([self._shows(p) for p in (box, crate)], [200, 200])
                self._delete([box])
                self.assertEqual([os.path.isfile(p) for p in own], [False, False])
                self._delete([crate])
                self.assertEqual(self._files(), {})
                self.folder = was

    def test_an_image_another_object_wears_is_kept(self):
        """A held material with no shadow plane, or a plain quad. Bug: it was
        drawn over, and deleted with the rig. Fixed: 2026-12-24"""
        for act in ("recalculate", "rebuild", "delete"):
            with self.subTest(act):
                was, self.folder = self.folder, f"{self.folder}/{act}"
                box, _crate = self._drawn(packed=False)
                worn = self.host.textures = Rig._maps(box)
                before, Rig.shade = {p: FileUtils.file_digest(p) for p in worn}, 90
                if act == "recalculate":
                    box.stamps.update(CHANGED)
                    Rig.refresh_silhouette([box])
                    self.assertEqual(self._shows(box), 90)
                elif act == "rebuild":
                    self.assertIsNotNone(Rig._rebuild(box, None, None))
                else:
                    self._delete([box])
                self.assertEqual({p: FileUtils.file_digest(p) for p in worn}, before)
                self.folder, Rig.shade = was, 200

    # -------------------------------------------------------------------- undo
    def test_what_an_undo_took_back_is_drawn_again(self):
        """Bug: after the undo of an action that wrote an atlas again each plane
        showed another's picture, and Recalculate raised on a tile outside of the
        atlas. Fixed: 2026-12-24"""
        for name in ("pack", "unpack all", "unpack one", "delete", "recalculate", "rebuild"):
            with self.subTest(name):
                was, self.folder = self.folder, f"{self.folder}/{name}"
                Rig.shades = {"Box_shadow": 90, "Crate_shadow": 120, "Air_shadow": 150}
                box, crate = self._drawn(packed=False)
                (air,) = self._rigs("Air_shadow", rig_type="horizon")
                Rig.pack_atlas([box, crate] if name == "pack" else None)
                planes = [box, crate, air]
                acts = {
                    "pack": Rig.pack_atlas,
                    "unpack all": Rig.unpack_atlas,
                    "unpack one": lambda: Rig.unpack_atlas([air]),
                    "delete": lambda: self._delete([air]),
                    "recalculate": Rig.refresh_silhouette,
                    "rebuild": lambda: Rig._rebuild(air, None, None),
                }
                with self.host.undone():
                    Rig.shades = {**Rig.shades, "Crate_shadow": 60}
                    acts[name]()
                    Rig.shades = {**Rig.shades, "Crate_shadow": 120}
                wrong = [p for p in planes if not os.path.isfile(p.image) or self._shows(p) != Rig.shades[p.name]]
                self.assertEqual([p for p in wrong if not Rig.silhouette_is_stale(p)], [])
                with self.assertLogs(Rig.logger, "WARNING"):
                    Rig.logger.warning("a line at least")
                    Rig.refresh_silhouette()
                self.assertEqual([self._shows(p) for p in planes], [90, 120, 150])
                self.assertFalse(any(map(Rig.silhouette_is_stale, planes)))
                self.folder = was

    def test_an_export_ships_no_map_and_no_atlas_an_undo_left_behind(self):
        """Bug: scale the target, Recalculate, undo both: the map on disk was of
        the scaled one, called current, and shipped. Fixed: 2026-12-24"""
        for packed in (False, True):
            with self.subTest(packed=packed):
                was, self.folder = self.folder, f"{self.folder}/{packed}"
                box, crate = self._drawn(packed)
                right = {p: self.host.read_png(p).tobytes() for p in Rig._reads(box).values()}
                points = [(0, 0, 0), (3, 0, 0), (0, 1, 1), (0, 0, 1)]
                with self.host.undone(), unittest.mock.patch.object(Rig, "POINTS", points):
                    Rig.shades = {"Box_shadow": 90}
                    Rig.refresh_silhouette()
                Rig.shades = {}
                self.assertNotEqual(
                    {p: self.host.read_png(p).tobytes() for p in right}, right, "written over"
                )
                with self.assertLogs(Rig.logger, "WARNING") as said:
                    Rig.export_record(ExportContext())
                self.assertIn("changed since: Box_shadow. Press Recalculate", said.output[-1])
                maps = [Rig._reads(box)[n] for n in (HORIZON.texture, HORIZON.atlas) if n in Rig._reads(box)]
                self.assertEqual({p: self.host.read_png(p).tobytes() for p in maps},
                                 {p: right[p] for p in maps})
                self.folder = was

    # ---------------------------------------------- what an export says of them
    def _said(self, act=lambda: Rig.export_record(ExportContext())):
        with self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.logger.warning("a line at least")
            act()
        return "\n".join(said.output[1:])

    def test_a_silhouette_older_than_the_map_beside_it_is_named(self):
        """Bug: an export baked the map of a changed target again and shipped it
        with the old silhouette, unsaid. Fixed: 2026-12-25"""
        for held in (False, True):
            for packed in (False, True):
                with self.subTest(held=held, packed=packed):
                    was, self.folder = self.folder, f"{self.folder}/{held}{packed}"
                    box, crate = self._drawn(packed)
                    if held:
                        self._open("First", "shot.ma", [box, crate])
                        for plane in (box, crate):
                            plane.locked = ("referenced", "source file")
                    self.assertEqual(self._said(), "")
                    box.stamps.update(CHANGED)
                    stamps = dict(box.stamps)
                    for again in ("the first", "the next"):
                        self.assertIn("changed since: Box_shadow. Press", self._said(), again)
                    if held:
                        self.assertEqual(box.stamps, stamps)
                    else:
                        self.assertTrue(Rig.silhouette_is_stale(box))
                    Rig.refresh_silhouette([box])
                    self.assertEqual(self._said(), "")
                    self.folder = was

    def test_a_map_baked_again_as_it_was_leaves_the_silhouette_current(self):
        box, _crate = self._drawn(packed=False)
        os.remove(Rig._plane_horizon_path(box))
        self.assertEqual(Rig.bake_horizon_maps(), [box])
        self.assertFalse(Rig.silhouette_is_stale(box))

    def test_an_image_drawn_over_by_the_scene_it_came_from_is_noticed(self):
        """Bug: the record of a scene that imported a rig names none of its images,
        so one that changed went unsaid. Fixed: 2026-12-25"""
        for packed in (False, True):
            for lost in (False, True):
                with self.subTest(packed=packed, lost=lost):
                    was, self.folder = self.folder, f"{self.folder}/{packed}{lost}"
                    planes = self._drawn(packed)
                    first, theirs = self.host, [p.copied(p.name) for p in planes]
                    self._another_session()
                    self._open("First", "shot.ma", theirs)
                    self.assertEqual(self._said(), "")
                    self.assertFalse(any(map(Rig.silhouette_is_stale, theirs)))
                    shot, self.host = self.host, first
                    Rig.HOST, Rig.shades = first, {"Box_shadow": 90}
                    Rig.refresh_silhouette()
                    Rig.shades = {}
                    self._another_session()
                    self.host = Rig.HOST = shot
                    theirs[0].lost = "its target is gone" if lost else None
                    # One tile of an atlas changed: which, its digest does not say.
                    named = "Box_shadow, Crate_shadow" if packed else "Box_shadow"
                    self.assertIn(f"changed since: {named}. Press", self._said())
                    self.folder = was

    def test_a_map_baked_over_for_another_shape_is_baked_again(self):
        """The plane's key says which shape its map is of, not what the file holds."""
        for packed in (False, True):
            with self.subTest(packed=packed):
                was, self.folder = self.folder, f"{self.folder}/{packed}"
                planes = self._drawn(packed)
                first, theirs = self.host, [p.copied(p.name) for p in planes]
                right = self.host.read_png(Rig._plane_horizon_path(planes[0])).tobytes()
                points = [(0, 0, 0), (3, 0, 0), (0, 1, 1), (0, 0, 1)]
                with unittest.mock.patch.object(Rig, "POINTS", points):
                    Rig.refresh_silhouette()
                self._another_session()
                self._open("First", "shot.ma", theirs)
                del first
                shipped = Rig.export_record(ExportContext()).payload["planes"][0]
                path = MaterialFamilies.packed_file(shipped["horizon"]["texture"])
                self.assertEqual(self.host.read_png(path).tobytes(), right)
                self.folder = was

    def test_the_map_an_export_bakes_for_itself_goes_by_one_name(self):
        """Of a plane another file holds, whatever names it: each export ships its map
        under the name the last did."""
        planes = self._drawn()
        self._open("First", "shot.ma", planes)
        for plane in planes:
            plane.locked = ("referenced", "source file")
            plane.stamps.update(CHANGED)
        seen = []
        for _export in range(3):
            record = Rig.export_record(ExportContext())
            PendingFiles.session().settle()  # the export
            self.host.save(self.host.file)
            seen.append([p["horizon"]["texture"] for p in record.payload["planes"]])
        self.assertEqual(seen[1:], seen[:1] * 2)
        self.assertEqual(len(set(seen[0])), 2)

    # ----------------------------------------------------------- failed writes
    @contextlib.contextmanager
    def _refusing(self, *names):
        """A block in which no image of *names* can be written."""
        save = self.host.save_png

        def refused(path, *args):
            if os.path.basename(path) in names:
                raise OSError(f"{path} was not written")
            return save(path, *args)

        with unittest.mock.patch.object(self.host, "save_png", refused):
            yield

    def _whole(self):
        """The planes and their stamps, images, UVs, and the scene's records."""
        planes = [(p.name, dict(p.stamps), p.image, list(p.uvs)) for p in self.host.scene]
        return planes, dict(self.host.records.texts), self._files()

    def test_an_image_that_cannot_be_written_costs_no_other_plane(self):
        box, crate = self._drawn()
        stamps = {n: v for n, v in box.stamps.items() if n in ShadowRecord.BEARING}
        Rig.shade, Rig.bearing = 90, ((1.0, 0.0, 0.0), 10.0)
        with self._refusing("Box_shadow.png"), self.assertLogs(Rig.logger, "WARNING") as said:
            self.assertEqual(Rig.refresh_silhouette(), [crate])
        self.assertIn("Not recalculated: Box_shadow: ", said.output[0])
        self.assertIn("/Box_shadow.png was not written", said.output[0])
        self.assertEqual([self._shows(p) for p in (box, crate)], [200, 90])
        self.assertEqual({n: box.stamps[n] for n in stamps}, stamps, "as before")
        self.assertTrue(Rig.silhouette_is_stale(box))

    def test_an_atlas_that_cannot_be_written_is_drawn_by_the_next_redraw(self):
        box, crate = self._drawn()
        Rig.shade = 90
        with self._refusing(PROJECTED.file), self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.refresh_silhouette([box])
        self.assertIn("The shadow atlas was not written: ", said.output[0])
        self.assertEqual([Rig.silhouette_is_stale(p) for p in (box, crate)], [True, True])
        Rig.refresh_silhouette([box])
        self.assertEqual([self._shows(p) for p in (box, crate)], [90, 200])
        whole = self._whole()
        with self._refusing(PROJECTED.file, HORIZON.file), self.assertLogs(Rig.logger, "WARNING"):
            self.assertEqual(Rig.pack_atlas(), {})
        self.assertEqual(self._whole(), whole)

    def test_a_tile_with_no_image_is_said_to_be_missing_from_an_atlas_drawn_whole(self):
        """The warning said the tile was left as it was, and it is empty."""
        box, crate = self._drawn()
        with self._refusing(PROJECTED.file), self.assertLogs(Rig.logger, "WARNING"):
            Rig.refresh_silhouette([crate])
        os.remove(ShadowImages(Rig).folder + "/Box_shadow.png")
        with self.assertLogs(Rig.logger, "WARNING") as said:
            Rig.refresh_silhouette([crate])
        self.assertIn("Packed tiles not drawn, ", said.output[0])
        self.assertIn("Box_shadow (", said.output[0])
        self.assertEqual([self._shows(p) for p in (box, crate)], [0, 200])
        self.assertTrue(Rig.silhouette_is_stale(box), "so Recalculate draws it")

    def test_nothing_changes_where_nothing_can_be_written(self):
        """A read-only file, and a scene with no project. Bug: a Rebuild deleted
        the rig, then raised. Fixed: 2026-12-24"""
        for packed in (False, True):
            for refused in ("file", "folder", "project"):
                with self.subTest(refused, packed=packed):
                    was, self.folder = self.folder, f"{self.folder}/{refused}{packed}"
                    box, crate = self._drawn(packed)
                    box.stamps.update(CHANGED)
                    whole, home = self._whole(), self.host.folder
                    if refused == "file":
                        os.chmod(Rig._plane_texture_path(box), stat.S_IREAD)
                    elif refused == "project":
                        self.host.folder = None
                    patched = unittest.mock.patch.object(
                        FileUtils,
                        "describe_unwritable",
                        return_value="the folder is not writable" if refused == "folder" else "",
                    )
                    for act in (
                        lambda: Rig._rebuild(box, None, None),
                        lambda: Rig.refresh_silhouette([box]),
                    ):
                        with patched, self.assertLogs(Rig.logger, "WARNING") as said:
                            self.assertFalse(act())
                        self.assertEqual(len(said.output), 1, said.output)
                        self.assertEqual(self._whole(), whole)
                    os.chmod(f"{home}/Box_shadow.png", stat.S_IWRITE | stat.S_IREAD)
                    self.folder = was

    def test_a_rebuild_that_fails_leaves_the_rig_as_it_was(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                was, self.folder = self.folder, f"{self.folder}/{packed}"
                box, _crate = self._drawn(packed)
                whole, self.host.fails, Rig.shade = self._whole(), RuntimeError("no plug-in"), 90
                with self.assertRaisesRegex(RuntimeError, "no plug-in"):
                    Rig._rebuild(box, None, None)
                self.assertEqual(self._whole(), whole)
                self.assertFalse(Rig._REPLACED)
                self.host.fails = None
                rebuilt = Rig._rebuild(box, None, None).shadow_plane
                self.assertEqual((rebuilt.name, self._shows(rebuilt)), ("Box_shadow", 90))
                self.assertEqual(self._files().keys(), whole[2].keys(), "over its own")
                self.folder, Rig.shade = was, 200

    def test_a_rebuild_keeps_the_name_of_a_plane_renamed_since(self):
        """What an engine finds it by. Bug: it was named after its target again.
        Fixed: 2026-12-24"""
        for name in ("Table_shadow", "Under the table"):
            with self.subTest(name):
                (box,) = self._rigs("Box_shadow")
                box.name = name
                self.assertEqual(Rig._rebuild(box, None, None).shadow_plane.name, name)
                self.host.scene.clear()

    def test_a_rebuild_draws_over_the_images_the_saved_scene_reads(self):
        """Whatever number their names took, before the end or behind it, and
        whatever the plane is called by now. Bug: the new images took another name
        and the old ones were deleted, so a scene closed without a save opened with
        no shadow. Fixed: 2026-12-26"""
        spelled = {
            ("Box_shadow.png", "Box_horizon.png"): "Box_shadow",
            ("Box_1_shadow.png", "Box_2_horizon.png"): "Box_shadow",
            ("Box_shadow_1.png", "Box_horizon_4.png"): "Box_shadow",
            ("Crate_1_shadow.png", "Crate_1_horizon.png"): "Table_shadow",
            ("Box_3_shadow.png", "Box_3_horizon.png"): "Box_shadow.001",
        }
        for names, plane in spelled.items():
            for packed in (False, True):
                with self.subTest(names, plane=plane, packed=packed):
                    was, self.folder = self.folder, f"{self.folder}/{names[0]}{packed}"
                    box, crate = self._drawn(packed)
                    own = {}
                    for tile, name in zip((PROJECTED, HORIZON), names):
                        drawn = Rig._reads(box)[tile.texture]
                        own[tile.texture] = path = f"{self.host.folder}/{name}"
                        if path != drawn:
                            with Rig._written().writing(path):
                                os.replace(drawn, path)
                        box.stamps[tile.texture] = name
                    if not packed:
                        box.image = own[PROJECTED.texture]
                    box.name = plane
                    self.host.save(self.host.file)
                    saved, Rig.shade = self._files(), 90
                    rebuilt = Rig._rebuild(box, None, None).shadow_plane
                    self.assertEqual(self._files().keys(), saved.keys())
                    reads = Rig._reads(rebuilt)
                    self.assertEqual({name: reads[name] for name in own}, own)
                    self.assertEqual([self._shows(p) for p in (rebuilt, crate)], [90, 200])
                    self.folder, Rig.shade = was, 200

    def test_a_rig_packed_alone_is_rebuilt_into_the_atlas_it_was_in(self):
        """Bug: with no other plane in it the atlas was nobody's by then, so each
        Rebuild and save packed another beside it. Fixed: 2026-12-26"""
        self._open("First", "v1.ma")
        (plane,) = self._rigs("Box_shadow", rig_type="horizon")
        Rig.pack_atlas()
        self.host.save(self.host.file)
        files, reads = self._files().keys(), Rig._reads(plane)
        rebuilt = Rig._rebuild(plane, None, None).shadow_plane
        self.assertEqual(self._files().keys(), files)
        self.assertEqual(Rig._reads(rebuilt), reads)
        self.assertFalse(Rig._REPLACED)

    # --------------------------------------------------------- one write a file
    def test_an_action_writes_each_atlas_once(self):
        """Each packed plane drawn read and wrote both whole atlases.
        Fixed: 2026-12-24"""
        self._open("First", "v1.ma")
        planes = self._rigs(*(f"Box{i}_shadow" for i in range(4)), rig_type="horizon")
        acts = {
            "pack": Rig.pack_atlas,
            "recalculate": Rig.refresh_silhouette,
            "bake": Rig.bake_horizon_maps,
            "rebuild": lambda: Rig._rebuild(planes[1], None, None),
            "unpack one": lambda: Rig.unpack_atlas([planes[0]]),
        }
        for name, act in acts.items():
            with self.subTest(name):
                for plane in planes:
                    plane.stamps.update(CHANGED)
                with unittest.mock.patch.object(
                    self.host, "save_png", wraps=self.host.save_png
                ) as saved:
                    act()
                wrote = [os.path.basename(call.args[0]) for call in saved.call_args_list]
                atlases = [HORIZON.file] if name == "bake" else [HORIZON.file, PROJECTED.file]
                self.assertEqual(sorted(n for n in wrote if "atlas" in n), atlases)
                self.assertEqual(len(set(wrote)), len(wrote), "nor any image twice")

    # ------------------------------------------------------------------ places
    def test_a_project_renamed_under_absolute_paths_finds_its_images(self):
        for packed in (False, True):
            with self.subTest(packed=packed):
                was, self.folder = self.folder, f"{self.folder}/{packed}"
                planes = self._drawn(packed)
                self._another_session()
                os.rename(f"{self.folder}/First", f"{self.folder}/Moved")
                self.host.file = f"{self.folder}/Moved/scenes/v1.ma"
                home = self.host.folder = f"{self.folder}/Moved/textures"
                for plane in planes:
                    self.assertEqual({os.path.dirname(p) for p in Rig._reads(plane).values()}, {home})
                before, Rig.shade = self._files(), 90
                with self.assertNoLogs(Rig.logger, "WARNING"):
                    self.assertEqual(Rig.refresh_silhouette(), planes)
                self.assertEqual(self._files().keys(), before.keys(), "over its own")
                self.assertEqual([self._shows(p) for p in planes], [90, 90])
                self.folder, Rig.shade = was, 200

    def test_a_project_folder_copied_leaves_the_first_as_it_is(self):
        import shutil

        planes = self._drawn()
        shutil.copytree(f"{self.folder}/First", f"{self.folder}/Second")
        self._another_session()
        self.host.file = f"{self.folder}/Second/scenes/v1.ma"
        self.host.folder = f"{self.folder}/Second/textures"
        before, Rig.shade = self._files(), 90
        Rig.refresh_silhouette()
        after = self._files()
        first = {k: v for k, v in before.items() if k.startswith("First/")}
        self.assertEqual({k: after[k] for k in first}, first)
        self.assertEqual([self._shows(p) for p in planes], [90, 90])


if __name__ == "__main__":
    unittest.main()

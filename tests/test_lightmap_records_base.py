#!/usr/bin/python
# coding=utf-8
"""The Lightmap Baker's scene record
(``core_utils/engines/lighting/lightmap_records.py``) over a scene of plain objects:
what a commit writes and a revert takes back, whose map is whose, what a re-bake sets
aside and when, the save that brings staged maps home, legacy markers, where the maps are
found, and the rows a texture path editor shows. The hosts' suites hold the same rules to
real scenes.
Added: 2026-12-26"""

import json
import os
import shutil
import unittest
import unittest.mock

from pythontk import (
    ExportContext,
    LightmapRecordsBase,
    LightmapRowsMixin,
    LoggingMixin,
    PendingFiles,
    PureLightmapHost,
    SceneRecords,
    SceneStoreBase,
    TempArtifacts,
)

from conftest import BaseTestCase


class Obj:
    """One object of a :class:`SceneHost`'s scene."""

    def __init__(self, name, parent=None, sets=("map1", "lightmap"), module=None):
        self.name, self.parent, self.sets, self.module = name, parent, list(sets), module
        self.marker = self.legacy = None
        self.rects = []  # what its lightmap UVs were put through
        self.x = 0.0


class SceneHost(PureLightmapHost):
    """A scene of :class:`Obj` by the names a file gives them (a linked one's may be
    another than its own), saved as *file* (``""`` while unsaved)."""

    def __init__(self, file=""):
        self.file, self.scene = file, {}
        self.folders, self.searched = {}, []  # module folder records; texture folders
        self.copied = []
        host = self

        class Records(SceneStoreBase):
            texts, watched = {}, False

            @classmethod
            def read(cls, scope, key):
                return cls.texts.get((scope, key))

            @classmethod
            def write(cls, scope, key, text):
                cls.texts[scope, key] = text

            @classmethod
            def values(cls, scope):
                return {k: t for (at, k), t in cls.texts.items() if at is scope and t}

            @classmethod
            def ensure_path_rebase(cls):
                cls.watched = True
                return True

            @classmethod
            def scene_path(cls):
                return host.file

            @classmethod
            def scene_project_root(cls):
                return cls.project_root()

        self.records = Records

    def add(self, *names, **kwargs):
        found = [self.scene.setdefault(n, Obj(n, **kwargs)) for n in names]
        return found[0] if len(found) == 1 else found

    def store(self):
        return self.records

    def publish(self, spec, record, taken_back=()):
        spec.save(self.records, record.payload if record else None)
        return self.records.read(spec.scope, spec.key)

    def node(self, obj):
        return self.scene.get(obj) if isinstance(obj, str) else obj

    def name(self, node):
        return node.name

    def names(self):
        return list(self.scene)

    def hierarchy(self, node):
        written = next(name for name, o in self.scene.items() if o is node)
        return [*(self.hierarchy(node.parent) if node.parent else ()), written]

    def _under(self, objects):
        objects = list(objects)
        roots = [o for o in self.scene.values() if o in objects or o.name in objects]
        return [o for o in self.scene.values() if o in roots or o.parent in roots]

    def beneath(self, items, objects):
        held = self._under(objects)
        held = [*held, *(o.name for o in held)]
        return [i for i in items if i in held]

    def referenced(self, items):
        nodes = {i: self.node(i) for i in items}
        return {i: False for i, o in nodes.items() if o.module}

    def markers(self, objects=None):
        held = self.scene.values() if objects is None else self._under(objects)
        texts = ((o, o.marker or o.legacy) for o in sorted(held, key=lambda o: o.name))
        return [(o, text) for o, text in texts if text is not None]

    def marker(self, obj):
        node = self.node(obj)
        if node is None or not (node.marker or node.legacy):
            return None
        return (node, node.marker) if node.marker else ((node, "shape"), node.legacy)

    def write_marker(self, holder, text):
        if isinstance(holder, tuple):  # the old home
            holder[0].legacy = text
        else:
            holder.marker, holder.legacy = text, None

    def unmark(self, node):
        node.marker = node.legacy = None
        return [node.name]

    def uv_sets(self, node):
        return node.sets

    def lightmap_set(self, node):
        return next((s for s in node.sets if s == "lightmap"), None)

    def scale_uvs(self, node, uv_set, rect, invert=False):
        if uv_set not in node.sets:
            raise RuntimeError(f"no UV set {uv_set!r}")
        node.rects.append((uv_set, list(rect), invert))

    def states(self, names):
        return {
            n: {
                "matrix": [1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, self.scene[n].x, 0, 0, 1.0],
                "bbox": [[0.0] * 3, [1.0] * 3],
                "geometry": None,
                "layout": None,
                "materials": "",
                "group": "",
                "rendered": True,
            }
            for n in names
        }

    def modules(self, node):
        return [node.module] if node.module else []

    def module_folders(self, module):
        return self.folders.get(module, {})

    def texture_dirs(self):
        return self.searched

    def saved_project(self, target):
        return self.records.project_root_of(target)

    def keep_retiring(self, paths):
        self.kept = list(paths)


class Editor(LightmapRowsMixin):
    """A texture path editor over *records*."""

    def __init__(self, records):
        self.records, self.said = records, []

    def _lightmap_records(self):
        return self.records

    def _log(self, message, level="info", items=None):
        self.said.append((level, message))


class LightmapRecordsCase(BaseTestCase):
    def setUp(self):
        super().setUp()
        store = TempArtifacts("test_lightmap_records_base", policy="scoped")
        self.addCleanup(store.cleanup)
        self.base = store.dir_path()
        self.addCleanup(setattr, PendingFiles, "_session", PendingFiles._session)
        PendingFiles._session = PendingFiles()
        self.addCleanup(PendingFiles._session.settle)
        self.root = self.tmp("scene")
        self.host = SceneHost(self.touch("scene", "room.scn"))

        class Records(LightmapRecordsBase, LoggingMixin):
            HOST = self.host

        Records.logger.setLevel("ERROR")
        self.records = Records

    def tmp(self, *parts):
        path = os.path.join(self.base, *parts)
        os.makedirs(path, exist_ok=True)
        return path

    def touch(self, *parts, text="x"):
        path = os.path.join(self.tmp(*parts[:-1]), parts[-1])
        with open(path, "w") as f:
            f.write(text)
        return path

    def bake(self, name, *objects, folder="maps", text=None, **kwargs):
        path = self.touch("scene", folder, name, text=text or name)
        self.records.commit(dict.fromkeys(objects, path), **kwargs)
        return path

    def save(self, target=None):
        """The scene saved, as a host's save runs the hooks."""
        origin, self.host.file = self.host.file, target or self.host.file
        PendingFiles.session().saving(self.host.file, saved_from=origin)
        if target:
            self.touch(os.path.relpath(target, self.base))


class TestCommitAndRevert(LightmapRecordsCase):
    def test_a_commit_marks_records_and_publishes(self):
        self.host.add("a", "b")
        path = self.bake("Room_LightMap.exr", "a", "b", scale_offsets={"b": [0.5, 0.5, 0.5, 0]})
        info = json.loads(self.host.scene["b"].marker)
        self.assertEqual(
            info,
            {
                "map": "Room_LightMap.exr",
                "uv_set": "lightmap",
                "intensity": 1.0,
                "scaleOffset": [0.5, 0.5, 0.5, 0.0],
                "mode": "separated",
            },
            "no folder rides the marker",
        )
        self.assertEqual(self.records._folder_hints(), {"room_lightmap.exr": "maps"})
        self.assertTrue(self.records.wrote("Room_LightMap.exr"))
        entries = SceneRecords.LIGHTMAPS.load(self.host.records)["objects"]
        self.assertEqual([e["name"] for e in entries], ["a", "b"])
        self.assertEqual(self.records.lightmap_info("a")["path"], path.replace("\\", "/"))
        self.assertEqual(sorted(self.records.bake_state()["objects"]), ["a", "b"])

    def test_a_marker_that_is_no_dict_reads_as_none(self):
        self.host.add("a").marker = "[1, 2]"
        self.assertEqual(self.records._marker_info("a"), {})
        self.assertEqual(self.records.lightmap_info("a"), {})
        self.assertEqual(self.records.baked_objects(), [], "it holds no bake")
        self.assertEqual(self.records.baked_objects(unmarked=True), ["a"], "a revert would take it")

    def test_a_twin_of_one_name_reads_its_own_map(self):
        """A linked object may share its name with one of the scene's own."""
        self.host.add("a")
        self.bake("own.exr", "a")
        twin = self.host.scene["a_linked"] = Obj("a")
        self.bake("room.exr", "a_linked")
        for obj, name in ((twin, "room.exr"), (self.host.node("a"), "own.exr")):
            with self.subTest(name):
                info = self.records.lightmap_info(obj)
                self.assertEqual((info["map"], os.path.basename(info["path"])), (name, name))

    def test_a_revert_of_some_keeps_the_rest_and_of_all_the_nothing(self):
        self.host.add("a", "b")
        self.bake("Room_LightMap.exr", "a", "b")
        self.records.commit_probe(self.touch("scene", "maps", "Room_Probe.exr"), [0, 0, 0])
        self.assertEqual(self.records.revert(["a"]), ["a"])
        self.assertEqual(self.records.baked_objects(), ["b"])
        self.assertIsNotNone(self.records.probe())
        self.assertEqual(self.records.revert(), ["b"])
        self.assertIsNone(self.records.probe())
        self.assertEqual(self.records.bake_state()["serial"], 0)
        self.assertEqual(self.records._folder_hints(), {})
        self.assertTrue(self.records.wrote("Room_LightMap.exr"), "still its own to bake over")

    def test_one_that_is_gone_is_skipped(self):
        self.host.add("a")
        self.assertEqual(list(self.records.commit({"a": "x/M.exr", "gone": "x/M.exr"})), ["a"])

    def test_a_set_off_the_second_slot_withholds_the_record(self):
        self.host.add("a", sets=("map1", "extra", "lightmap"))
        self.bake("Room_LightMap.exr", "a")
        ctx = ExportContext()
        self.assertIsNone(self.records.export_record(ctx))
        self.assertIn(SceneRecords.LIGHTMAPS.key, ctx.withheld)

    def test_a_name_is_every_objects_that_has_it(self):
        """An export set names objects, and a linked one may share a name with one of
        the scene's own: one scoped by it alone went without its lightmap, and the
        record gave it the name of the other."""
        self.host.add("Body")
        self.host.scene["Body_L_lib"] = Obj("Body", module="lib")
        self.bake("Room_LightMap.exr", "Body", "Body_L_lib")
        for asked in ("Body", ["Body"]):
            with self.subTest(asked=asked):
                self.assertEqual(len(self.records._marker_records(asked)), 2)
        entries = self.records.export_record(ExportContext(scope=["Body"])).payload["objects"]
        self.assertEqual([e["name"] for e in entries], ["Body", "Body_L_lib"])
        self.assertEqual([e["hierarchy"] for e in entries], [["Body"], ["Body_L_lib"]])

    def test_the_record_names_where_each_object_sits(self):
        parent = self.host.add("grp")
        self.host.add("grp_a", parent=parent)
        self.bake("Room_LightMap.exr", "grp_a")
        entry = self.records.export_record(ExportContext()).payload["objects"][0]
        self.assertEqual(entry["hierarchy"], ["grp", "grp_a"])
        self.assertIsNone(self.records.export_record(ExportContext(scope=[])))


class TestLegacyMarkers(LightmapRecordsCase):
    def mark(self, name, **info):
        self.host.add(name).legacy = json.dumps({"map": "Old.exr", "uv_set": "lightmap", **info})

    def test_the_rect_is_folded_and_the_marker_moves(self):
        rect = [0.5, 0.5, 0.25, 0.0]
        self.mark("a", uvRect=rect, dir="maps")
        self.assertEqual(self.records.migrate_legacy(), ["a"])
        info = json.loads(self.host.scene["a"].marker)
        self.assertEqual(info["scaleOffset"], rect)
        self.assertFalse({"uvRect", "dir"} & set(info))
        self.assertIsNone(self.host.scene["a"].legacy)
        self.assertEqual(self.host.scene["a"].rects, [("lightmap", rect, True)])
        self.assertEqual(self.records._folder_hints(), {"old.exr": "maps"})
        self.assertEqual(self.records.migrate_legacy(), [], "once for good")

    def test_a_rect_of_a_set_that_is_gone_is_dropped(self):
        self.mark("a", uvRect=[0.5, 0.5, 0, 0], uv_set="renamed")
        self.records.migrate_legacy()
        info = json.loads(self.host.scene["a"].marker)
        self.assertNotIn("uvRect", info)
        self.assertNotIn("scaleOffset", info)
        self.assertEqual(self.host.scene["a"].rects, [])

    def test_another_files_marker_is_read_past(self):
        folder = self.tmp("scene", "maps").replace("\\", "/")
        obj = self.host.add("m:a", module="m")
        obj.marker = json.dumps({"map": "Old.exr", "dir": folder})
        self.assertEqual(self.records.migrate_folder_hints(), [])
        path = self.touch("scene", "maps", "Old.exr")
        self.assertEqual(self.records.lightmap_info("m:a")["path"], path.replace("\\", "/"))
        self.host.folders["m"] = {"old.exr": "nowhere"}
        self.assertEqual(self.records._folder_hint({"map": "Old.exr"}, {}, obj), "nowhere")

    def test_a_revert_undoes_the_remap(self):
        self.mark("a", uvRect=[0.5, 0.5, 0, 0])
        self.assertEqual(self.records.revert(), ["a"])
        self.assertEqual(self.host.scene["a"].rects, [("lightmap", [0.5, 0.5, 0, 0], True)])


class TestWhoseMap(LightmapRecordsCase):
    def test_what_another_scene_wrote_is_foreign_while_it_is_there(self):
        other = self.touch("scene", "other.scn")
        self.host.add("a")
        self.bake("Room_LightMap.exr", "a")
        self.assertEqual(self.records.claims(), {"room_lightmap.exr": {"a"}})
        self.records._save_writers({"room_lightmap.exr": "other.scn"})
        self.assertEqual(self.records.foreign_writer("Room_LightMap.exr"), "other.scn")
        self.assertIn(self.records.FOREIGN, self.records.claims()["room_lightmap.exr"])
        os.remove(other)
        self.assertIsNone(self.records.foreign_writer("Room_LightMap.exr"))

    def test_a_file_nobody_here_reads_or_wrote_is_a_strangers(self):
        self.host.add("a")
        own = self.bake("Room_LightMap.exr", "a")
        other = self.touch("scene", "maps", "Room_LightMap_1.exr")
        found = self.records.strangers(os.path.dirname(own), "Room_LightMap")
        self.assertEqual([os.path.basename(p) for p in found], [os.path.basename(other)])

    def test_a_map_another_files_object_reads_is_foreign_unless_written_here(self):
        self.host.add("a", module="m")
        self.bake("Room_LightMap.exr", "a", written=False)
        self.assertIn(self.records.FOREIGN, self.records.claims()["room_lightmap.exr"])
        self.bake("Room_LightMap.exr", "a")
        self.assertNotIn(self.records.FOREIGN, self.records.claims()["room_lightmap.exr"])


class TestTheSave(LightmapRecordsCase):
    def stage(self, name, *objects):
        home = os.path.join(self.tmp("scene", "maps"), name)
        path = self.records._stage(home)
        with open(path, "w") as f:
            f.write("new")
        self.records.commit(dict.fromkeys(objects, path))
        return home

    def test_a_staged_map_goes_home_with_the_save(self):
        self.host.add("a")
        home = self.stage("Room_LightMap.exr", "a")
        self.assertFalse(os.path.exists(home))
        self.assertTrue(self.host.records.watched, "the store was told to run the save's hooks")
        self.save()
        self.assertTrue(os.path.isfile(home))
        self.assertEqual(self.records._folder_hints(), {"room_lightmap.exr": "maps"})

    def test_a_superseded_map_waits_for_the_save(self):
        self.host.add("a")
        old = self.bake("Old_LightMap.exr", "a")
        with self.records.superseding(["a"]) as retired:
            self.bake("New_LightMap.exr", "a")
        self.assertEqual([os.path.basename(p) for p in retired], ["Old_LightMap.exr"])
        self.assertTrue(os.path.isfile(old))
        with unittest.mock.patch(
            "pythontk.file_utils.file_dependencies.FileDependencies.remove_superseded",
            return_value=[old],
        ) as remove:
            self.save()
        self.assertEqual(
            [os.path.normpath(p) for p in remove.call_args[0][0]],
            [os.path.normpath(p) for p in retired],
        )

    def test_a_save_as_leaves_the_source_its_maps(self):
        self.host.add("a")
        home = self.bake("Room_LightMap.exr", "a", text="old")
        self.save()
        self.stage("Room_LightMap.exr", "a")
        self.save(os.path.join(self.root, "copy.scn"))
        with open(home) as f:
            self.assertEqual(f.read(), "old")
        info = self.records._marker_info("a")
        self.assertEqual(info["map"], "Room_LightMap_1.exr")
        self.assertTrue(self.records.wrote("Room_LightMap_1.exr"))
        self.assertEqual(self.records.foreign_writer("Room_LightMap.exr"), "room.scn")


class TestWhereTheMapsAre(LightmapRecordsCase):
    def test_a_moved_map_is_healed_and_two_files_of_its_name_are_not(self):
        self.host.add("a")
        old = self.bake("Room_LightMap.exr", "a")
        moved = self.tmp("scene", "moved")
        shutil.move(old, moved)
        self.host.searched = [moved]
        self.assertEqual(self.records.lightmap_dependencies()[0]["found_by"], "search")
        report = self.records.heal_lightmap_paths()
        self.assertEqual([h[0] for h in report["healed"]], ["Room_LightMap.exr"])
        self.assertEqual(self.records._folder_hints(), {"room_lightmap.exr": "moved"})
        shutil.move(os.path.join(moved, "Room_LightMap.exr"), self.tmp("scene", "elsewhere"))
        self.touch("scene", "moved", "Room_LightMap.exr", text="another")
        self.records.repath_lightmaps({"room_lightmap.exr": self.tmp("scene", "gone")})
        self.host.searched = [moved, self.tmp("scene", "elsewhere")]
        report = self.records.heal_lightmap_paths()
        self.assertEqual(report["healed"], [])
        self.assertEqual(len(report["missing"][0]["candidates"]), 2)

    def test_the_folder_most_objects_were_baked_into_leads(self):
        self.host.add("a", "b", "c")
        self.bake("One.exr", "a", folder="z_one")
        self.bake("Two.exr", "b", "c", folder="z_two")
        self.host.searched = [self.tmp("scene", "textures")]
        folders = [os.path.basename(d) for d in self.records.search_dirs()]
        self.assertEqual(folders, ["z_two", "z_one", "textures"])

    def test_a_rename_follows_everywhere_and_is_refused_when_locked(self):
        obj = self.host.add("a")
        self.bake("Room_LightMap.exr", "a")
        self.assertEqual(self.records.rename_lightmap("room_lightmap.exr", "Hall.exr"), 1)
        self.assertEqual(self.records._marker_info("a")["map"], "Hall.exr")
        self.assertEqual(list(self.records._folder_hints()), ["hall.exr"])
        self.assertEqual(list(self.records._writers()), ["hall.exr"])
        self.assertEqual(self.records.bake_state()["objects"]["a"]["map"], "hall.exr")
        obj.module = "m"
        with self.assertRaises(ValueError):
            self.records.rename_lightmap("Hall.exr", "Room.exr")

    def test_the_probe_follows_its_file(self):
        self.host.add("a")
        self.bake("Room_LightMap.exr", "a")
        self.records.commit_probe(self.touch("scene", "maps", "Room_Probe.exr"), [0, 1, 2])
        self.assertEqual(
            sorted(d["map"] for d in self.records.lightmap_dependencies(["a"])),
            ["Room_LightMap.exr", "Room_Probe.exr"],
        )
        self.assertEqual(self.records.rename_lightmap("Room_Probe.exr", "Hall_Probe.exr"), 1)
        self.assertEqual(self.records.probe()["map"], "Hall_Probe.exr")


class TestSceneState(LightmapRecordsCase):
    def test_roles_scope_and_what_was_never_tracked(self):
        self.host.add("a", "b", "c")
        self.bake("Room_LightMap.exr", "a")
        self.host.excluded = lambda: {"b"}
        self.host.isolated = lambda: [(["b", "c"], ["a"])]
        state = self.records.scene_state()
        self.assertEqual(
            {n: s["role"] for n, s in state.items()},
            {"a": "baked", "b": "excluded", "c": "isolated"},
        )
        self.assertEqual(state["c"]["carriers"], ["a"])
        self.assertNotIn("carriers", state["b"])
        self.assertEqual(list(self.records.scene_state(["c"])), ["c"])
        self.host.moving = lambda names: {"a"}
        self.assertNotIn("a", self.records.scene_state())

    def test_a_marker_brought_in_is_untracked_until_it_is_tracked(self):
        self.host.add("a").marker = json.dumps({"map": "Room.exr", "uv_set": "lightmap"})
        self.assertEqual(self.records.untracked(), ["a"])
        self.assertEqual(self.records.track(["a"]), ["a"])
        self.assertEqual(self.records.untracked(), [])


class TestEditorRows(LightmapRecordsCase):
    def setUp(self):
        super().setUp()
        self.editor = Editor(self.records)
        self.host.add("a", "b")
        self.map = self.bake("Room_LightMap.exr", "a", "b")
        self.rows = self.records.lightmap_dependencies()

    def test_a_collect_plans_lands_and_repoints(self):
        dest = self.tmp("scene", "collected")
        planned = self.editor._lightmap_entries(self.rows, "", dest, "copy")
        self.assertEqual([r["kind"] for r in planned], ["lightmap"])
        self.assertEqual(os.listdir(dest), [], "a plan copies nothing")
        shutil.copy(self.map, dest)
        self.assertEqual(self.editor._repoint_lightmaps(planned), 2)
        self.assertEqual(self.records._folder_hints(), {"room_lightmap.exr": "collected"})
        self.assertEqual(self.editor._lightmap_entries([], "", dest, "copy"), [])

    def test_each_reader_of_a_moved_map_is_counted(self):
        moved = self.tmp("scene", "moved")
        self.assertEqual(self.records.repath_lightmaps({"room_lightmap.exr": moved}), 2)
        self.assertEqual(self.records.repath_lightmaps({"room_lightmap.exr": moved}), 0)

    def test_a_folder_is_respelled_repathed_and_refused_when_blank(self):
        self.assertEqual(self.editor.normalize_lightmaps(self.rows, relative=False), 2)
        self.assertTrue(os.path.isabs(self.records._folder_hints()["room_lightmap.exr"]))
        self.assertTrue(self.editor.repath_lightmap(self.rows[0], self.tmp("scene", "new")))
        self.assertEqual(self.records._folder_hints(), {"room_lightmap.exr": "new"})
        self.assertFalse(self.editor.repath_lightmap(self.rows[0], " ".strip()))
        self.assertEqual(self.editor.said[-1][0], "warning")

    def test_a_revert_leaves_what_another_file_marks(self):
        self.host.scene["b"].module = "m"
        self.assertEqual(self.editor.lightmap_revert_scope(self.rows), (["a"], ["b"]))
        self.assertEqual(self.editor.revert_lightmaps(["a"]), ["a"])


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.SceneTasksBase: the Scene Exporter's tasks and checks that
name no host, over a scene of plain values (``{texture node: the file it reads}``).
The hosts' suites cover the reads each adds and the files they write."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import pythontk as ptk


class _Logger:
    """A plain logger: no links, no groups, no success level."""

    def __init__(self):
        self.said = []

    def __getattr__(self, level):
        if level in ("debug", "info", "warning", "error"):
            return lambda message, **_: self.said.append((level, message))
        raise AttributeError(level)

    def isEnabledFor(self, _level):
        return True

    def at(self, level):
        return [m for held, m in self.said if held == level]


class _Scene(ptk.SceneTasksBase):
    """Texture nodes are names, and what each reads is a dict."""

    def __init__(self, reads, locked=(), tiled=()):
        super().__init__(_Logger())
        self.reads = dict(reads)
        self.locked = set(locked)
        self.tiled = set(tiled)
        self.resets = 0
        self.asked = []
        self.named = []  # what each node read whenever the materials were named apart

    def _reset_run(self):
        self.resets += 1

    def _name_materials_apart(self):
        self.named.append(dict(self.reads))

    def _export_texture_sources(self, include_tiled=False, say=True):
        self.asked.append(say)
        sources = {}
        for node, path in self.reads.items():
            if node in self.tiled and not include_tiled:
                continue
            entry = sources.setdefault(path, {"path": path, "users": [], "tiled": node in self.tiled})
            entry["users"].append(node)
        return sources

    def _point_texture(self, node, path, scope):
        if node in self.locked:
            return False
        if scope is not None:
            scope.callback(self.reads.__setitem__, node, self.reads[node])
        self.reads[node] = path
        return True

    def _texture_user_names(self, nodes):
        return ", ".join(sorted(nodes))


class _Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="scene_tasks_")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.staged = []
        scratch = mock.patch.object(ptk.SceneTasksBase, "_texture_staging_dir", self._scratch)
        scratch.start()
        self.addCleanup(scratch.stop)

    def _scratch(self, tag):
        path = os.path.join(self.dir, f"stage_{tag}_{len(self.staged)}")
        os.makedirs(path)
        self.staged.append(path)
        return path

    def _map(self, name, color):
        from PIL import Image

        path = os.path.join(self.dir, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.new("RGB", (8, 8), color).save(path)
        return path


class NameTexturesApart(_Case):
    def setUp(self):
        super().setUp()
        self.old = self._map("rock/rock_Normal.png", (128, 128, 255))
        self.worn = self._map("rock_worn/rock_Normal.png", (90, 128, 255))

    def test_each_file_ships_under_its_own_name_and_the_scene_gets_its_paths_back(self):
        scene = _Scene({"a": self.old, "b": self.worn, "c": self.worn})
        before = dict(scene.reads)
        scene.name_textures_apart()
        self.assertEqual(scene.reads["a"], self.old)
        self.assertEqual(os.path.basename(scene.reads["b"]), "rock_worn_rock_Normal.png")
        self.assertEqual(scene.reads["c"], scene.reads["b"])
        with open(scene.reads["b"], "rb") as held, open(self.worn, "rb") as own:
            self.assertEqual(held.read(), own.read())
        self.assertIn("1 texture(s) share a file name", scene.logger.at("info")[0])
        scene.run_deferred_restores()
        self.assertEqual(scene.reads, before)
        self.assertFalse(os.path.exists(self.staged[0]))

    def test_the_optimizers_notes_are_not_asked_for(self):
        """It runs on every export, and what the optimizer skips is no news of a pass that only reads the names."""
        scene = _Scene({"a": self.old, "b": self.worn})
        scene.name_textures_apart()
        self.assertEqual(scene.asked, [False])

    def test_the_hosts_materials_are_named_apart_first_and_only_where_the_step_runs(self):
        """A material's copy brings its own readers of a map, which the maps' names must see.
        Added: 2026-12-26"""
        scene = _Scene({"a": self.old, "b": self.worn})
        before = dict(scene.reads)
        scene.name_textures_apart(False)
        self.assertEqual(scene.named, [])
        scene.name_textures_apart()
        self.assertEqual(scene.named, [before])
        self.assertNotEqual(scene.reads, before)

    def test_one_name_one_file_stages_nothing(self):
        scene = _Scene({"a": self.old, "b": self.old})
        scene.name_textures_apart()
        self.assertEqual((self.staged, scene.logger.said), ([], []))

    def test_what_a_copy_stands_for_can_be_asked_while_the_write_reads_it(self):
        """Bug: a shadow rig's other maps were looked for beside the staged copy of its
        silhouette, so its plane was left out of the file. Fixed: 2026-12-26"""
        stood_for = ptk.FileDependencies.stood_for
        shades = {"rock": 80, "rock_worn": 90, "rock_tall": 100}  # masks of three channels: each is optimized
        scene = _Scene({name: self._map(f"{name}/rock_Roughness.png", (v, v, v)) for name, v in shades.items()})
        scene.begin_run(ptk.ExportRun())
        before = dict(scene.reads)
        # Named apart first, then optimized: a copy of a copy.
        scene.optimize_textures(True)
        worn = dict(scene.reads)
        self.assertFalse(set(worn.values()) & set(before.values()), "all are staged")
        self.assertEqual({node: os.path.normpath(stood_for(path)) for node, path in worn.items()}, before)
        scene.run_deferred_restores()
        self.assertEqual({path: stood_for(path) for path in worn.values()}, {path: path for path in worn.values()})

    def test_a_node_that_declines_is_not_said_to_ship_under_its_own_name(self):
        scene = _Scene({"a": self.old, "b": self.worn}, locked=["b"])
        scene.name_textures_apart()
        self.assertEqual(scene.logger.at("info"), [])
        self.assertFalse(os.path.exists(self.staged[0]), "its copy has no reader left")

    def test_a_repoint_that_fails_gives_back_those_that_took(self):
        """A run that stops between two repoints left the first node on a scratch copy."""
        third = self._map("rock_new/rock_Normal.png", (60, 128, 255))
        scene = _Scene({"a": self.old, "b": self.worn, "c": third})
        before, point = dict(scene.reads), scene._point_texture
        calls = []

        def failing(node, path, scope):
            calls.append(node)
            if len(calls) == 2:
                raise RuntimeError("no such node")
            return point(node, path, scope)

        scene._point_texture = failing
        with self.assertRaises(RuntimeError):
            scene.name_textures_apart()
        self.assertEqual(scene.reads, before)
        self.assertFalse(os.path.exists(self.staged[0]))

    def test_a_copy_that_cannot_be_written_stops_the_export_and_leaves_no_folder(self):
        scene = _Scene({"a": self.old, "b": self.worn})
        with mock.patch.object(shutil, "copy2", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                scene.name_textures_apart()
        self.assertEqual(scene.reads["b"], self.worn)
        self.assertFalse(os.path.exists(self.staged[0]))

    def test_a_tiled_set_is_left_as_it_is(self):
        scene = _Scene({"a": self.old, "b": self.worn}, tiled=["b"])
        scene.name_textures_apart()
        self.assertEqual(self.staged, [])


class OptimizeTextures(_Case):
    def setUp(self):
        super().setUp()
        from PIL import Image

        self.rough = os.path.join(self.dir, "rock_Roughness.png")
        Image.new("RGB", (64, 64), (80, 80, 80)).save(self.rough)  # a mask of three channels

    def _run(self, **modes):
        scene = _Scene({"a": self.rough, "b": self.rough})
        scene.begin_run(ptk.ExportRun(**modes))
        scene.optimize_textures(True)
        return scene

    def test_the_write_reads_the_staged_copy_and_the_scene_gets_its_path_back(self):
        from PIL import Image

        scene = self._run()
        self.assertNotEqual(scene.reads["a"], self.rough)
        self.assertEqual(scene.reads["a"], scene.reads["b"])
        with Image.open(scene.reads["a"]) as held:
            self.assertEqual(held.mode, "L")
        self.assertEqual(scene.check_texture_optimization(True), (True, []))
        scene.run_deferred_restores()
        self.assertEqual(set(scene.reads.values()), {self.rough})
        self.assertFalse(os.path.exists(self.staged[-1]))
        self.assertEqual(scene.kept_edits, [])

    def test_the_check_names_what_the_pass_left(self):
        scene = _Scene({"a": self.rough})
        passed, messages = scene.check_texture_optimization(True)
        self.assertFalse(passed)
        self.assertIn("a -> rock_Roughness.png", messages[1])

    def test_in_place_it_stages_nothing_and_keeps_its_edit(self):
        scene = self._run(texture_write_back=True)
        self.assertEqual(self.staged, [])
        self.assertEqual(set(scene.reads.values()), {self.rough})
        self.assertEqual(scene.kept_edits, ["texture files optimized in place"])
        self.assertTrue(os.path.isdir(os.path.join(self.dir, "original_textures")))


class TheRun(_Case):
    def test_begin_run_clears_every_marker_and_asks_the_host_to(self):
        scene = _Scene({})
        scene._require_range_coverage(1, 5)
        scene._info_once("said")
        scene._scene_snapshot = object()
        run = ptk.ExportRun(output_format="glb")
        scene.begin_run(run)
        self.assertIs(scene.run, run)
        self.assertEqual((scene._scene_snapshot, scene._required_range_coverage, scene.resets), (None, None, 1))
        scene._info_once("said")
        self.assertEqual(scene.logger.at("info"), ["said", "said"])

    def test_a_note_is_said_once_a_run(self):
        scene = _Scene({})
        for _ in range(3):
            scene._info_once("2 tiled image(s) skipped")
        self.assertEqual(len(scene.logger.said), 1)

    def test_a_claimed_span_is_never_clipped(self):
        scene = _Scene({})
        self.assertEqual(scene._covering_range((5, 9), "keys"), ((5, 9), "keys"))
        self.assertEqual(scene._covering_range(None, "keys"), (None, "keys"))
        scene._require_range_coverage(4, 6)
        scene._require_range_coverage(8, 12)
        self.assertEqual(scene._covering_range(None, "keys"), ((4, 12), "required coverage"))
        self.assertEqual(scene._covering_range((0, 20), "keys"), ((0, 20), "keys"))
        self.assertEqual(
            scene._covering_range((5, 9), "keys"),
            ((4, 12), "keys, widened to cover the required span"),
        )

    def test_the_files_a_format_writes(self):
        out = os.path.join(self.dir, "room.fbx")
        for held, names in (("fbx", ["room.fbx"]), ("glb", ["room.glb"]), ("fbx_glb", ["room.fbx", "room.glb"])):
            scene = _Scene({})
            scene.begin_run(ptk.ExportRun(export_path=out, output_format=held))
            self.assertEqual([os.path.basename(p) for p in scene._deliverable_paths()], names)
            self.assertEqual(scene.check_output_writable(), (True, []))

    def test_a_file_that_cannot_be_replaced_is_named(self):
        out = os.path.join(self.dir, "room.fbx")
        scene = _Scene({})
        scene.begin_run(ptk.ExportRun(export_path=out))
        with mock.patch.object(ptk.FileUtils, "describe_unwritable", return_value="in use by viewer.exe"):
            passed, messages = scene.check_output_writable()
        self.assertFalse(passed)
        self.assertIn("room.fbx: in use by viewer.exe", messages[1])

    def test_a_long_list_says_how_many_more(self):
        listed = _Scene({})._truncate_obj_entries([str(n) for n in range(30)])
        self.assertEqual((len(listed), listed[-1]), (26, "... and 5 more (omitted)"))

    def test_a_note_links_the_panel_its_caller_declares_and_none_by_default(self):
        """The panels are a product's: the shell names none of them. Added: 2026-12-09"""
        shots = ptk.SceneRecords.SHOTS.key
        scene = _Scene({})
        self.assertEqual(scene._note_link(shots), "")
        scene.NOTE_PANELS = {shots: ("Open Panel", "panel")}
        self.assertEqual(scene._note_link(shots), "Open Panel")  # a plain logger names it as text

    def test_each_host_hook_is_declared_and_left_to_the_host(self):
        """Declared on the shell, bound by none of it: a default there would
        stand ahead of a host's mixin in the method order and shadow it. Added: 2026-12-09"""
        hooks = {
            "_reset_run",
            "_export_texture_sources",
            "_point_texture",
            "_texture_user_names",
            "_name_materials_apart",
            "_material_entries",
            "_glb_options",
            "_publish_records",
            "lod_omitted",
            "_bake_range_from_shots",
            "_bake_range_from_keys",
            "_bake_range_from_scene",
            "task_definitions",
            "check_definitions",
        }
        self.assertEqual(hooks - set(ptk.SceneTasksBase.__annotations__), set())
        self.assertEqual({hook for hook in hooks if hasattr(ptk.SceneTasksBase, hook)}, set())


class TheBakeRange(_Case):
    """What the Bake Range row measures, over a host that only reads. Added: 2026-12-23"""

    def _scene(self, shots=None, keys=None, whole=(1, 48)):
        scene = _Scene({})
        scene._bake_range_from_shots = lambda: shots
        scene._bake_range_from_keys = lambda: keys
        scene._bake_range_from_scene = lambda: whole
        return scene

    def test_each_mode_reads_its_source_and_says_which(self):
        shots, keys = (10, 90), (0, 100)
        for mode, scene, told in (
            ("auto", self._scene(shots, keys), (shots, "shot union")),
            ("auto", self._scene(None, keys), (keys, "keyframe extent (no shots declared)")),
            ("keys", self._scene(shots, keys), (keys, "keyframe extent")),
            ("scene", self._scene(shots, keys), ((1, 48), "scene range")),
        ):
            with self.subTest(mode=mode, told=told):
                self.assertEqual(scene._bake_range_for_mode(mode), told)

    def test_the_range_set_is_whole_frames_over_every_claimed_span(self):
        scene = self._scene(keys=(-0.5, 100.6))
        self.assertEqual(scene._bake_range_to_set("keys"), (-1, 101, "keyframe extent"))
        scene._require_range_coverage(4, 120.2)
        self.assertEqual(
            scene._bake_range_to_set("keys"),
            (-1, 121, "keyframe extent, widened to cover the required span"),
        )

    def test_with_nothing_to_measure_none_is_set_but_what_a_task_claimed(self):
        scene = self._scene()
        self.assertIsNone(scene._bake_range_to_set("auto"))
        self.assertIn("Nothing to measure", scene.logger.at("debug")[0])
        scene._require_range_coverage(4, 12)
        self.assertEqual(scene._bake_range_to_set("auto"), (4, 12, "required coverage"))


class _Snapshot:
    """A publish's outcome, as far as the run reads it."""

    def __init__(self, lost=()):
        self.lost = dict.fromkeys(lost, "why")


class TheRecords(_Case):
    """The run's one publish, over a host that only publishes. Added: 2026-12-23"""

    def _scene(self, publish):
        scene = _Scene({})
        scene.lod_omitted = lambda: frozenset({"rock_LOD1"})
        scene._publish_records = publish
        return scene

    def test_the_context_states_what_the_run_decided(self):
        stated = {}
        scene = self._scene(lambda **said: stated.update(said))
        scene.begin_run(ptk.ExportRun(exclude_audio=True))
        self.assertIsNone(scene._publish_scene_records())
        self.assertEqual(
            stated,
            {
                "rendering": scene.run.rendering,
                "omit": frozenset({"rock_LOD1"}),
                "excluded": scene.run.excluded_records,
                "reported": True,
            },
        )
        self.assertTrue(stated["excluded"])

    def test_a_run_puts_nothing_back_for_it_wrote_nothing(self):
        """Bug: the run stored its narrowed records in the scene and put the whole ones
        back at its end, so a run cut short there lost them. Added: 2026-12-26"""
        snapshot = _Snapshot()
        scene = self._scene(lambda **_said: snapshot)
        with mock.patch.object(scene, "stage_deferred_restore") as staged:
            self.assertIs(scene._publish_scene_records(), snapshot)
        self.assertEqual((staged.call_args_list, scene.logger.said), ([], []))

    def test_a_record_the_write_lost_is_the_results_to_name(self):
        """With the data node off the file states no record by choice. Added: 2026-12-25"""
        key = ptk.SceneRecords.SHADOWS.key
        scene = self._scene(lambda **_said: _Snapshot(lost=[key]))
        self.assertEqual(scene.lost_records, [], "nothing published yet")
        scene._scene_snapshot = scene._publish_scene_records()
        self.assertEqual((scene.lost_records, scene.logger.at("info")), ([key], []))
        scene.run = ptk.ExportRun(plain=True)
        self.assertEqual(scene.lost_records, [])

    def test_the_file_states_the_records_where_it_holds_a_data_node(self):
        """Bug: a set naming a grouped module's data node shipped it with no record, for
        the scene's own was in no set. Added: 2026-12-26"""
        for nodes, task, held in (
            (["|Module|data_export", "|Cube"], False, True),
            (["|MOD:data_export"], False, True),
            (["|Cube"], False, False),
            (["|Cube"], True, True),
            (None, False, False),  # no set named
        ):
            with self.subTest(nodes=nodes, task=task):
                scene = self._scene(None)
                self.assertEqual(scene.shipped_records, {}, "nothing published yet")
                snapshot = scene._scene_snapshot = _Snapshot()
                snapshot.ctx, snapshot.written = ptk.ExportContext(nodes=nodes), {"shadows": "{}"}
                scene._data_node_ships = task
                self.assertEqual(scene.shipped_records, snapshot.written if held else {})

    @staticmethod
    def _refuses(**_said):
        raise ValueError("no carrier")

    def test_a_publish_that_fails_stops_the_run_in_the_hand_offs_words(self):
        """Bug: it warned, and the file shipped the records of an earlier
        publish. Added: 2026-12-24"""
        scene = self._scene(self._refuses)
        for publish in (scene._publish_scene_records, scene.ensure_scene_records_published):
            with self.subTest(publish=publish.__name__):
                with self.assertRaises(RuntimeError) as stopped:
                    publish()
                self.assertEqual(
                    str(stopped.exception),
                    "The scene's records could not be published, so nothing was "
                    "written: ValueError: no carrier",
                )
                self.assertIsInstance(stopped.exception.__cause__, ValueError)

    def test_with_the_data_node_off_it_goes_on_and_says_so(self):
        """The file holds none of the records, so none ships stale."""
        scene = self._scene(self._refuses)
        scene.begin_run(ptk.ExportRun(plain=True))
        self.assertIsNone(scene._publish_scene_records())
        self.assertEqual(
            scene.logger.at("warning"),
            ["Scene records not published. The file holds none of them, the data node being off."],
        )

    def test_a_cancel_in_a_publish_is_a_cancel(self):
        def publish(**_said):
            raise ptk.OperationCancelled("canceled")

        with self.assertRaises(ptk.OperationCancelled):
            self._scene(publish)._publish_scene_records()


class Glb(_Case):
    def test_the_host_hands_the_build_what_it_adds(self):
        scene = _Scene({})
        scene._glb_options = lambda: {"lightmap_dirs": ["maps"]}
        with mock.patch.object(ptk.GlbPipeline, "build", return_value={"glb": "room.glb", "lightmap_manifest": {"v": 4}}) as build:
            self.assertEqual(scene.create_glb("room.fbx"), "room.glb")
        self.assertEqual(build.call_args.kwargs["lightmap_dirs"], ["maps"])
        self.assertEqual(scene._glb_lightmap_manifest, {"v": 4})
        self.assertEqual(scene.logger.at("info"), ["GLB created: room.glb"])

    def test_a_build_that_fails_says_so_and_gives_none(self):
        scene = _Scene({})
        scene._glb_options = dict
        with mock.patch.object(ptk.GlbPipeline, "build", side_effect=RuntimeError("no converter")):
            self.assertIsNone(scene.create_glb(os.path.join(self.dir, "room.fbx")))
        self.assertEqual(scene.logger.at("error"), ["GLB build failed: no converter"])


if __name__ == "__main__":
    unittest.main()

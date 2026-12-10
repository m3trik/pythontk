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

    def _reset_run(self):
        self.resets += 1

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

    def test_one_name_one_file_stages_nothing(self):
        scene = _Scene({"a": self.old, "b": self.old})
        scene.name_textures_apart()
        self.assertEqual((self.staged, scene.logger.said), ([], []))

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
            "_material_entries",
            "_glb_options",
            "_publish_scene_records",
            "task_definitions",
            "check_definitions",
        }
        self.assertEqual(hooks - set(ptk.SceneTasksBase.__annotations__), set())
        self.assertEqual({hook for hook in hooks if hasattr(ptk.SceneTasksBase, hook)}, set())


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

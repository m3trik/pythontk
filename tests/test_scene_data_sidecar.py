# !/usr/bin/python
# coding=utf-8
"""Tests for :class:`pythontk.SceneDataSidecarBase` -- the host-agnostic sidecar.

The DCC suites (mayatk / blendertk ``test_scene_data_sidecar``) drive the same
code through their host adapters; these pin the base contract on plain path
strings, and the adapter seam (``SidecarHost``) over fake hosts.
"""

import json
import os
import shutil
import unittest

from pythontk.core_utils.engines.scene_export.scene_data_sidecar import (
    PureSidecarHost,
    SceneDataSidecarBase as SD,
    SidecarHost,
)
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords
from pythontk.core_utils.test_sandbox import TestSandbox

HERE = os.path.dirname(os.path.abspath(__file__))


class _ChainHost(PureSidecarHost):
    """A fake host whose export ships every node's parent chain (Maya's rule)
    and whose paths carry a leading ``|`` and namespaces."""

    ships_parent_chain = True

    @staticmethod
    def clean_path(path):
        return "|".join(p.split(":")[-1] for p in path.lstrip("|").split("|"))


class _Closing(SD):
    """The shared sidecar bound to the fake chain-shipping host."""

    HOST = _ChainHost()


class SidecarCase(unittest.TestCase):
    def setUp(self):
        # The records live in a per-user store under the config root: never
        # the developer's own.
        sandbox = TestSandbox.user_config()
        sandbox.__enter__()
        self.addCleanup(sandbox.__exit__, None, None, None)
        self.dir = os.path.join(HERE, "temp_tests", "scene_data_sidecar")
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.export = os.path.join(self.dir, "asset_v003.fbx")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)


class TestPaths(SidecarCase):
    def test_one_sidecar_per_stem_and_per_series(self):
        self.assertEqual(
            os.path.basename(SD.manifest_path_for(self.export)),
            ".asset_v003.scene_data.json",
        )
        self.assertEqual(
            os.path.basename(SD.manifest_path_for(self.export, base_stem=True)),
            ".asset.scene_data.json",
        )
        self.assertEqual(SD.base_stem("arch_v2_proxy.fbx"), "arch_v2_proxy")


class TestManifestIO(SidecarCase):
    def test_write_then_read_round_trips_paths_and_data(self):
        data = {SceneRecords.SHOTS.key: {"x": 1}}
        written = SD.write_manifest(self.export, {"A|B", "A"}, data=data)
        self.assertEqual(written, SD.manifest_path_for(self.export))
        self.assertEqual(SD.read_manifest(self.export), {"A", "A|B"})
        self.assertEqual(SD.read_data(self.export), data)
        with open(written, encoding="utf-8") as fh:
            payload = json.load(fh)
        self.assertEqual(payload["format"], SD.FORMAT_VERSION)
        self.assertEqual(payload["hierarchy"]["object_count"], 2)
        self.assertFalse(os.path.exists(written + ".tmp"))

    def test_a_rewrite_lands_whole_and_keeps_names_readable(self):
        SD.write_manifest(self.export, {"A"})
        written = SD.write_manifest(self.export, {"Café|B"})  # over a hidden file
        with open(written, encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn("Café|B", text)  # not escaped: read by eye
        self.assertEqual(SD.read_manifest(self.export), {"Café|B"})
        self.assertEqual(
            [n for n in os.listdir(self.dir) if n.endswith(".tmp")], [], "stray tmp"
        )

    def test_a_failed_write_returns_none_and_leaves_nothing(self):
        from unittest import mock

        from pythontk.file_utils._file_utils import FileUtils

        with mock.patch.object(
            FileUtils, "atomic_write_text", side_effect=OSError("disk full")
        ):
            self.assertIsNone(SD.write_manifest(self.export, {"A"}))
        self.assertEqual(os.listdir(self.dir), [])
        self.assertIsNone(SD.read_manifest(self.export))

    def test_a_record_of_another_shape_reads_as_one_that_does_not_parse(self):
        """A manifest that is no object, or whose paths are no list of names,
        is unreadable like one that does not parse -- no baseline, else the
        ``.prev`` backup: every reader indexed it as a manifest and raised.
        Added: 2026-12-04"""
        manifest = SD.manifest_path_for(self.export)
        os.makedirs(os.path.dirname(manifest), exist_ok=True)
        texts = (
            "{not json",
            "[]",
            "0",
            '"x"',
            '{"format": 3, "hierarchy": {"paths": null}}',
            '{"format": 3, "hierarchy": {"paths": [[1]]}}',
            '{"paths": [1]}',
        )
        for text in texts:
            with self.subTest(text=text):
                with open(manifest, "w", encoding="utf-8") as fh:
                    fh.write(text)
                self.assertIsNone(SD.read_manifest(self.export))
                self.assertIsNone(SD.read_data(self.export))
                self.assertEqual(SD.compare(self.export, {"A"}), (True, [], []))
                with open(manifest + ".prev", "w", encoding="utf-8") as fh:
                    json.dump({"format": 3, "hierarchy": {"paths": ["B"]}}, fh)
                self.assertEqual(SD.read_manifest(self.export), {"B"})
                os.remove(manifest + ".prev")

    def test_a_write_sweeps_the_v2_companions(self):
        # Where a v2 writer left them: beside the deliverable.
        prev = os.path.join(self.dir, ".asset_v003.scene_data.json.prev")
        for stale in (prev, SD.diff_report_path_for(self.export)):
            with open(stale, "w") as fh:
                fh.write("{}")
        SD.write_manifest(self.export, {"A"})
        self.assertEqual(os.listdir(self.dir), [])
        self.assertFalse(os.path.exists(SD.manifest_path_for(self.export) + ".prev"))

    def test_a_v1_name_migrates_to_the_current_one(self):
        legacy = os.path.join(self.dir, ".asset_v003.hierarchy.json")
        with open(legacy, "w", encoding="utf-8") as fh:
            json.dump({"paths": ["A"], "object_count": 1, "hash": "h"}, fh)
        self.assertEqual(
            SD.migrate_legacy(self.export), SD.manifest_path_for(self.export)
        )
        self.assertFalse(os.path.exists(legacy))
        self.assertEqual(SD.read_manifest(self.export), {"A"})

    def test_the_newest_version_becomes_the_series_sidecar(self):
        for n in (2, 10):
            path = os.path.join(self.dir, ".asset_v%d.scene_data.json" % n)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"format": 3, "hierarchy": {"paths": ["v%d" % n]}}, fh)
        SD.migrate_legacy(self.export, base_stem=True)
        self.assertEqual(SD.read_manifest(self.export, base_stem=True), {"v10"})


class TestNothingBesideTheDeliverable(SidecarCase):
    """The record is the exporter's own -- the next export's history of this
    deliverable -- so it lives in a per-user store keyed by the export folder,
    never beside the file (the user's rule, 2026-10-05: zero sidecar files).
    """

    def test_a_written_record_leaves_the_export_folder_empty(self):
        written = SD.write_manifest(self.export, {"A"}, data={"shots": {"x": 1}})
        self.assertEqual(os.listdir(self.dir), [])
        self.assertNotEqual(os.path.dirname(written), self.dir)
        self.assertEqual(SD.read_manifest(self.export), {"A"})
        self.assertEqual(SD.read_data(self.export), {"shots": {"x": 1}})

    def test_a_record_left_beside_moves_into_the_store(self):
        beside = os.path.join(self.dir, ".asset_v003.scene_data.json")
        with open(beside, "w", encoding="utf-8") as fh:
            json.dump({"format": 3, "hierarchy": {"paths": ["A"]}}, fh)
        # A reader takes nothing from the folder (a shared one is not ours).
        self.assertEqual(SD.read_manifest(self.export), {"A"})
        self.assertTrue(os.path.exists(beside))
        SD.migrate_legacy(self.export)
        self.assertEqual(os.listdir(self.dir), [])
        self.assertEqual(SD.read_manifest(self.export), {"A"})

    def test_a_locked_record_is_reported_once_per_migration(self):
        """A record the folder will not give up stays readable in place, and a
        versioned migration says so once -- it used to try the move twice."""
        from unittest import mock

        beside = os.path.join(self.dir, ".asset.scene_data.json")
        with open(beside, "w", encoding="utf-8") as fh:
            json.dump({"format": 3, "hierarchy": {"paths": ["A"]}}, fh)
        module = "pythontk.core_utils.engines.scene_export.scene_data_sidecar"
        locked = mock.patch(f"{module}.shutil.move", side_effect=PermissionError())
        with locked, self.assertLogs(module, "WARNING") as logs:
            SD.migrate_legacy(self.export, base_stem=True)
        self.assertEqual(len(logs.output), 1, logs.output)
        self.assertTrue(os.path.exists(beside))
        self.assertEqual(SD.read_manifest(self.export, base_stem=True), {"A"})

    def test_each_export_folder_keeps_its_own_records(self):
        other = os.path.join(self.dir, "other", "asset_v003.fbx")
        os.makedirs(os.path.dirname(other))
        SD.write_manifest(self.export, {"A"})
        SD.write_manifest(other, {"B"})
        self.assertEqual(SD.read_manifest(self.export), {"A"})
        self.assertEqual(SD.read_manifest(other), {"B"})


class TestCompare(SidecarCase):
    def test_no_baseline_passes(self):
        self.assertEqual(SD.compare(self.export, {"A"}), (True, [], []))

    def test_the_set_diff_by_default(self):
        SD.write_manifest(self.export, {"A|B"})
        self.assertEqual(
            SD.compare(self.export, {"A", "A|B", "C"}), (False, [], ["A", "C"])
        )

    def test_a_closing_host_reads_a_leaves_only_record_as_its_group(self):
        SD.write_manifest(self.export, {"A|B"})
        self.assertEqual(_Closing.compare(self.export, {"A", "A|B"}), (True, [], []))


class TestHostAdapter(unittest.TestCase):
    """Every scene read goes through ``HOST``, a short fixed interface."""

    def test_the_pure_host_records_exactly_the_given_paths(self):
        self.assertIsInstance(SD.HOST, PureSidecarHost)
        self.assertEqual(SD.build_full_path_set(["A|B", "A|B", "C"]), {"A|B", "C"})
        self.assertEqual(SD.build_clean_path_set(["|A|B"]), {"|A|B"})

    def test_the_pure_host_answers_the_whole_protocol(self):
        members = {n for n in vars(SidecarHost) if not n.startswith("_")}
        members |= set(SidecarHost.__annotations__)
        self.assertEqual(
            [m for m in sorted(members) if not hasattr(PureSidecarHost, m)], []
        )

    def test_the_full_build_goes_through_the_host(self):
        class _Host(PureSidecarHost):
            @staticmethod
            def expand_to_descendants(objects):
                return [o + "|child" for o in objects] + list(objects)

            @staticmethod
            def drop_intermediate(nodes):
                return [n for n in nodes if not n.endswith("Orig")]

        class Bound(SD):
            HOST = _Host()

        self.assertEqual(
            Bound.build_full_path_set(["A", "AOrig"]), {"A", "A|child", "AOrig|child"}
        )
        # The binding is configuration: the base's own methods serve it.
        self.assertEqual({n for n in vars(Bound) if not n.startswith("__")}, {"HOST"})

    def test_a_chain_shipping_host_cleans_then_closes(self):
        # Maya's spelling and rule: the leading bar and namespaces go, and the
        # set is closed under ancestors -- what exportSelected writes.
        self.assertEqual(
            _Closing.build_clean_path_set(["|ns:G|ns:SUB|ns:C", "|X"]),
            {"G", "G|SUB", "G|SUB|C", "X"},
        )
        self.assertEqual(_Closing._close(["A|B"]), {"A", "A|B"})
        self.assertEqual(SD._close(["A|B"]), {"A|B"})

    def test_with_ancestors_closes_a_set(self):
        self.assertEqual(SD.with_ancestors({"A|B|C"}), {"A", "A|B", "A|B|C"})


class TestReport(unittest.TestCase):
    def test_reparenting_is_detected_and_reported(self):
        missing, extra = ["B", "B|c"], ["G|B", "G|B|c"]
        self.assertEqual(SD.detect_reparenting(missing, extra), [("B", "G", 2)])
        report = SD.format_diff_report(missing, extra)
        self.assertIn("Reparented: 'B' moved under 'G' (2 nodes)", report)
        self.assertIn("  - B|c", report)
        self.assertIn("  + G|B|c", report)

    def test_top_level_rollup(self):
        self.assertEqual(SD.get_top_level(["A", "A|B", "C|D"]), ["A", "C|D"])
        self.assertEqual(SD.count_descendants("A", {"A", "A|B", "AB"}), 2)


class TestRootExport(unittest.TestCase):
    def test_the_root_serves_the_class(self):
        import pythontk as ptk

        self.assertIs(ptk.SceneDataSidecarBase, SD)


if __name__ == "__main__":
    unittest.main(verbosity=2)

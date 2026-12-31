#!/usr/bin/python
# coding=utf-8
"""The Lightmap Baker's workflow (``core_utils/engines/lighting/lightmap_baker.py``) over
a scene of plain objects and a renderer that writes flat pictures: what a bake is of and
says, how each re-bake packs, lights and places a map, which atlas is written in place,
which file name a map takes, and Combine. The hosts' suites hold the same rules to real
renders.
Added: 2026-12-26"""

import ast
import contextlib
import os
import sys
import unittest
import unittest.mock

import numpy as np
from PIL import Image

from pythontk import BakeBaseline, LightmapBakerBase, LoggingMixin

from test_lightmap_records_base import LightmapRecordsCase, SceneHost


class BakeHost(SceneHost):
    """A scene a bake can be asked for."""

    def __init__(self, file=""):
        super().__init__(file)
        self.steps, self.selection = [], []
        self.left_out, self.animated, self.materials = set(), set(), {}

    @contextlib.contextmanager
    def undo_step(self, label, own=True):
        self.steps.append(label)
        yield

    def selected(self):
        return self.selection

    def meshes_under(self, objects=None):
        return [o.name for o in self._under(self.selection if objects is None else objects)]

    def excluded(self):
        return self.left_out

    def moving(self, names):
        return self.animated & set(names)

    def primary_material(self, obj):
        return self.materials.get(self.node(obj).name, "mat")

    def output_dir(self, subdir):
        return os.path.join(os.path.dirname(self.file), "textures", subdir)

    def read_map(self, path):
        return np.asarray(Image.open(path), dtype=np.float32)[..., :3] / 255.0

    def write_map(self, path, texels):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        flat = (np.clip(texels, 0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(flat).save(path, format="PNG")


class Baker(LightmapBakerBase, LoggingMixin):
    """A renderer of flat pictures: every object's light is its :attr:`level`."""

    PRESET_INT_KEYS = ("resolution",)

    def __init__(self, resolution=64, device=None, **switches):
        super().__init__()
        self.resolution, self.device = resolution, device
        self.include_scene_lights = self.include_environment = True
        self.include_hidden_lights = self.beside_textures = self._keep_folders = False
        self.reflection_probe, self._rule = False, None
        self.calls, self.lights, self.level = [], {"sun": {"power": 1.0}}, {}
        self.dark, self.fail_probe = (), False  # dark: the scopes preflight refuses
        for key, value in switches.items():
            setattr(self, key, value)

    # -- the render
    def preflight(self, objects=None):
        rule = self._rule or {}
        return "no light" if tuple(rule.get("scope") or ()) in self.dark else None

    @contextlib.contextmanager
    def _lighting(self, scope=None):
        yield

    def _lighting_state(self, scope=None):
        return BakeBaseline.lighting_state(self.lights, None, {}, rule=self._light_rule(self.lights))

    def _light_audit(self, plan=None):
        return "sun"

    def _picture(self, name, path):
        self.RECORDS.HOST.write_map(path, np.full((64, 64, 3), self.level.get(name, 0.5)))
        return path

    def bake_separated(self, objects, output_dir=None, prefix="", suffix="", on_progress=None):
        self.calls.append(("per_object", list(objects), self._rule))
        folders = self._bake_folders(objects, output_dir)
        packed = {}
        for i, name in enumerate(objects):
            if on_progress and on_progress(i, len(objects), name) is False:
                break
            packed[name] = (self._picture(name, os.path.join(self.work, f"{name}{suffix}.exr")), None)
        placed = self._place_unpacked(packed, output_dir, folders, claims=self.RECORDS.claims())
        return {n: p for n, (p, _r) in placed.items()}

    def _bake_atlas(self, targets, output_dir=None, suffix="", intensity=1.0, **kwargs):
        self.calls.append(("atlas", list(targets), self._rule))
        done = self._AtlasBake()
        folders = self._bake_folders(targets, output_dir)
        placing = self._in_place_plan(targets, intensity=intensity, folders=folders)
        done.in_place, done.repacked = placing.placed, placing.repack
        for atlas in placing.in_place:
            done.packed.update(self._write_in_place(atlas, {}, placing))
        fresh = [t for t in [*targets, *placing.expand] if t not in done.packed]
        plan = self.atlas_plan(fresh)
        used = set()
        for key, entries in plan.items():
            path = self._unique_atlas_path(
                self.RECORDS._pending().folder(folders.get(entries[0][0]) or output_dir),
                f"{key}{suffix}",
                used,
                claims=self.RECORDS.claims(),
                owners=[n for n, _r in entries],
            )
            self._picture(key, path)
            done.packed.update({n: (path, rect) for n, rect in entries})
        done.cells = self._plan_cells(plan, done.packed)
        return done

    def _pack_in_place(self, atlas, tiles, placing, intensity, regions, dest=None):
        for name in placing.in_place[atlas]:
            self._picture(name, dest)
        return {n: (dest, placing.rects[n]) for n in placing.in_place[atlas]}

    def bake_probe(self, maps, room=()):
        self.calls.append(("probe", sorted(maps), self._rule))
        if self.fail_probe:
            raise RuntimeError("held open")
        return "probe.exr"

    def _apply_intensity(self, paths, intensity):
        self.calls.append(("intensity", len(set(paths)), intensity))

    @classmethod
    def map_levels(cls, paths):
        return {p: (float(cls.RECORDS.HOST.read_map(p).mean()) * 2, 0.0) for p in paths}

    # -- which meshes, which atlas
    @staticmethod
    def _unrendered(names):
        return []

    def _out_of_bake(self, ids=None):
        return []

    @classmethod
    def _atlas_keys(cls, names):
        return {n: cls.RECORDS.HOST.primary_material(n).split(".")[0] for n in names}

    @classmethod
    def _materials_of(cls, names):
        return [cls.RECORDS.HOST.primary_material(n) for n in names]

    def _merge_duplicates(self, names):
        self.calls.append(("merge", sorted(names), None))

    # -- an atlas: side by side, one row
    def atlas_plan(self, names):
        groups = {}
        for name, key in self._atlas_keys(sorted(names)).items():
            groups.setdefault(key, []).append(name)
        return {
            key: [(n, [1 / len(held), 1.0, i / len(held), 0.0]) for i, n in enumerate(held)]
            for key, held in groups.items()
        }

    def pack_atlas(self, tiles, output_dir=None, plan=None, claims=None):
        out = {}
        for key, entries in plan.items():
            path = self._unique_atlas_path(output_dir, key, set(), claims=claims, owners=list(tiles))
            sheet = np.zeros((self.resolution, self.resolution, 3), np.float32)
            for name, (sx, _sy, ox, _oy) in entries:
                tile = self.RECORDS.HOST.read_map(tiles[name])
                a = int(ox * self.resolution)
                sheet[:, a : a + int(sx * self.resolution)] = tile.mean()
                out[name] = (path, [sx, 1.0, ox, 0.0])
            self.RECORDS.HOST.write_map(path, sheet)
        return out

    extent = (1.0, 1.0)

    def _atlas_extent(self, name):
        return self.extent

    def _lightmap_uv_bbox(self, name):
        return None

    @contextlib.contextmanager
    def _at_resolution(self, size):
        was, self.resolution = self.resolution, size
        try:
            yield
        finally:
            self.resolution = was

    def _write_tile(self, path, texels, obj):
        self.RECORDS.HOST.write_map(path, texels)

    def _map_dims(self, path):
        return Image.open(path).size

    def _texture_homes(self, names):
        return {}


class LightmapBakerCase(LightmapRecordsCase):
    def setUp(self):
        super().setUp()
        self.host = BakeHost(self.host.file)
        self.records.HOST = self.host

        class Bound(Baker):
            RECORDS = self.records
            work = self.tmp("work")

        Bound.logger.setLevel("CRITICAL")
        self.Baker = Bound
        self.out = self.tmp("scene", "maps")

    def baked(self, *names, baker=None, packing="atlas", **kwargs):
        baker = baker or self.Baker()
        result = baker.bake(list(names), packing=packing, output_dir=self.out, **kwargs)
        self.assertIsNone(result.refused)
        return result

    def map_of(self, name):
        return self.records.lightmap_info(name)["map"]


class TestWhatABakeIsOf(LightmapBakerCase):
    def test_each_mesh_left_out_is_reported_apart(self):
        self.host.add("a", "b", "door", "gone")
        self.host.left_out, self.host.animated = {"b"}, {"door"}
        self.Baker._unrendered = staticmethod(lambda names: [n for n in names if n == "gone"])
        result = self.baked("a", "b", "door", "gone")
        self.assertEqual((result.excluded, result.moving, result.hidden), (["b"], ["door"], ["gone"]))
        self.assertEqual(list(result.maps), ["a"])
        self.assertEqual(self.Baker.bake_targets(["a", "b", "door"]), ["a"])

    def test_nothing_to_bake_says_why(self):
        said = self.Baker._nothing_to_bake
        self.assertEqual(said([], ["a"]), "Nothing to bake: the object is in the Exclude set.")
        self.assertEqual(
            said([], ["a", "b"], ["c"]),
            "Nothing to bake: 2 in the Exclude set, 1 moved by the animation.",
        )
        self.assertIn("Show them to bake them.", said(["a", "b"], []))
        baker = self.Baker()
        self.assertIn("no mesh among", baker.bake([]).refused)
        self.host.add("a")
        self.host.left_out = {"a"}
        self.assertIn("Exclude set", baker.bake(["a"]).refused)
        self.assertEqual(baker.calls, [], "and nothing renders")

    def test_none_is_the_selection(self):
        self.host.add("a", "b")
        self.host.selection = ["b"]
        baker = self.Baker()
        self.assertEqual(list(baker.bake(output_dir=self.out).maps), ["b"])
        self.assertEqual(baker.rebake_report().targets, ("b",))

    def test_what_moves_since_its_bake_loses_its_map(self):
        self.host.add("a", "door")
        self.baked("a", "door")
        self.host.animated = {"door"}
        self.baked("a", "door")
        self.assertEqual(self.records.baked_objects(), ["a"])

    def test_a_measurement_records_nothing(self):
        self.host.add("a", "door")
        self.baked("door")
        self.host.animated = {"door"}
        result = self.baked("a", "door", baker=self.Baker(record=False), packing="per_object")
        self.assertEqual(os.path.dirname(result.maps["a"]), self.out)
        self.assertEqual(self.records.baked_objects(), ["door"])


class TestTheBake(LightmapBakerCase):
    def test_a_bad_packing_is_refused_before_anything(self):
        with self.assertRaisesRegex(ValueError, "'atlas' or 'per_object'"):
            self.Baker().bake(["a"], packing="grid")
        with self.assertRaisesRegex(ValueError, "None, 'atlas'"):
            self.Baker().rebake_changed(packing="grid")

    def test_it_is_one_undo_step_that_records_each_cell(self):
        self.host.add("a", "b")
        result = self.baked("a", "b")
        self.assertEqual(self.host.steps[0], "Bake Lightmaps")
        self.assertEqual(result.rects["b"], [0.5, 1.0, 0.5, 0.0])
        self.assertEqual(len(result.files), 1)
        self.assertEqual(result.folders, [self.out], "a staged map's folder is its home")
        entry = self.records.bake_state()["objects"]["b"]
        self.assertEqual((entry["packing"], entry["cell"]), ("atlas", [0.5, 1.0, 0.5, 0.0]))

    def test_intensity_scales_the_maps_an_atlas_bake_did_not(self):
        self.host.add("a")
        baker = self.Baker()
        self.baked("a", baker=baker, intensity=2.0)
        self.assertNotIn("intensity", [c[0] for c in baker.calls])
        self.baked("a", baker=baker, intensity=2.0, packing="per_object")
        self.assertIn(("intensity", 1, 2.0), baker.calls)

    def test_a_cancel_keeps_what_is_done_and_takes_no_probe(self):
        self.host.add("a", "b")
        baker = self.Baker(reflection_probe=True)
        result = self.baked(
            "a", "b", baker=baker, packing="per_object", on_progress=lambda i, _n, _o: i < 1
        )
        self.assertTrue(result.cancelled)
        self.assertEqual((list(result.maps), result.unbaked), (["a"], ["b"]))
        self.assertIsNone(result.probe)

    def test_a_probe_that_fails_costs_only_the_probe(self):
        self.host.add("a")
        baker = self.Baker(reflection_probe=True, fail_probe=True)
        result = self.baked("a", baker=baker)
        self.assertEqual((list(result.maps), result.probe), (["a"], None))

    def test_the_verdict_names_the_dial_and_where_the_log_is(self):
        self.host.add("a")
        baker = self.Baker()
        baker.level = {"mat": 0.01}
        baker.LOG_NAME, baker.LIGHT_DIAL = "the console", "power"
        self.assertEqual(
            self.baked("a", baker=baker).verdict,
            "bake is essentially UNLIT — check light power (see the console).",
        )
        with unittest.mock.patch.object(self.Baker, "map_levels", return_value={"a": (90.0, 0.5)}):
            self.assertIn("BLOWN OUT", baker.bake_verdict(["a"]))
            self.assertEqual(baker.peak_level(["a"]), ("a", 90.0, 0.5))
        with unittest.mock.patch.object(self.Baker, "map_levels", side_effect=OSError):
            self.assertIsNone(baker.bake_verdict(["a"]), "a check never loses a bake")

    def test_a_preset_builds_a_baker_and_an_override_wins(self):
        store = unittest.mock.Mock()
        store.exists.side_effect = lambda name: name == "mobile"
        store.load.return_value = {"resolution": 128, "denoise": 1, "packing": "atlas"}
        with unittest.mock.patch.object(
            self.Baker, "preset_store", staticmethod(lambda: store), create=True
        ):
            baker = self.Baker.from_preset("mobile", device="GPU")
            self.assertEqual((baker.resolution, baker.device, baker.denoise), (128, "GPU", True))
            self.assertFalse(hasattr(baker, "packing"))
            self.assertEqual(self.Baker.from_preset("mobile", resolution=32).resolution, 32)
            with self.assertRaisesRegex(ValueError, "Unknown lightmap preset"):
                self.Baker.from_preset("quest")


class TestRebake(LightmapBakerCase):
    def test_only_what_changed_bakes_and_an_unchanged_scene_nothing(self):
        self.host.add("a", "b")
        self.host.materials = {"a": "red", "b": "blue"}
        self.baked("a", "b")
        baker = self.Baker()
        self.assertFalse(baker.rebake_changed(reach=0))
        self.host.scene["a"].x = 50.0
        result = baker.rebake_changed(reach=0)
        self.assertEqual((list(result.maps), result.report.targets), (["a"], ("a",)))

    def test_each_goes_back_the_way_it_was_baked(self):
        self.host.add("a", "b", "c")
        self.baked("a")
        self.baked("b", "c", packing="per_object")
        baker = self.Baker(reflection_probe=True)
        result = baker.rebake(["a", "b", "c"])
        self.assertEqual(
            [c[:2] for c in baker.calls],
            [("atlas", ["a"]), ("per_object", ["b", "c"]), ("probe", ["b", "c"])],
            "atlases first, one probe, last",
        )
        self.assertEqual(sorted(result.maps), ["a", "b", "c"])
        self.assertEqual(self.host.steps[-3:], ["Re-bake Lightmaps", "Bake Lightmaps", "Bake Lightmaps"])

    def test_a_map_goes_back_to_its_folder_unless_told_to_move(self):
        self.host.add("a")
        self.baked("a", packing="per_object")
        self.save()
        elsewhere = self.tmp("scene", "other")
        baker = self.Baker()
        self.assertEqual(baker.rebake(["a"], output_dir=elsewhere).folders, [self.out])
        self.assertEqual(
            baker.rebake(["a"], output_dir=elsewhere, relocate=True).folders, [elsewhere]
        )

    def test_a_map_outside_the_project_is_kept_there_only_when_it_is_this_scene_s(self):
        self.host.add("a")
        far = self.touch("far", "Mine.exr")
        self.records.commit({"a": far})
        baker = self.Baker()
        with baker._keeping_folders():
            home = baker._homes(["a"])["a"]
            self.assertEqual(os.path.normpath(home), os.path.normpath(os.path.dirname(far)))
            self.records._save_writers({})
            self.assertEqual(baker._homes(["a"]), {}, "another scene's folder is not written")
        self.assertIsNone(baker._homes(["a"]))

    def test_each_is_lit_by_the_rule_it_was_baked_by(self):
        self.host.add("a", "b")
        self.baked("a", baker=self.Baker(include_scene_lights=False), packing="per_object")
        self.baked("b", packing="per_object")
        baker = self.Baker(include_environment=False)
        baker.rebake(["a", "b"])
        rules = {tuple(c[1]): c[2] for c in baker.calls}
        self.assertEqual(rules[("a",)]["scope"], ["sun"])
        self.assertTrue(rules[("b",)]["include_scene_lights"])
        self.assertTrue(rules[("b",)]["include_environment"], "whatever this baker's switches say")
        self.assertFalse(baker.include_environment, "handed back")
        self.assertIsNone(baker._rule)

    def test_a_way_refused_costs_only_its_own(self):
        self.host.add("a", "b")
        self.baked("a", baker=self.Baker(include_scene_lights=False), packing="per_object")
        self.baked("b", packing="per_object")
        baker = self.Baker(reflection_probe=True)
        baker.dark = (("sun",),)
        result = baker.rebake(["a", "b"])
        self.assertEqual((list(result.maps), result.unbaked, result.refused), (["b"], ["a"], None))
        self.assertEqual(result.probe, "probe.exr")
        self.assertIsNone(baker.rebake(["a"]).probe)

    def test_none_baked_yet_is_said(self):
        self.host.add("a")
        self.assertIn("Bake them first", self.Baker().rebake(["a"]).refused)

    def test_the_manage_rows_name_reader_writer_and_folder(self):
        self.host.add("a")
        self.baked("a")
        (row,) = self.Baker().bake_maps()
        self.assertEqual((row["map"], row["objects"], row["writer"]), ("mat_Lightmap.exr", ["a"], None))
        self.assertEqual(self.Baker().map_folders(["a"]), {self.out: ["mat_Lightmap.exr"]})
        self.assertEqual(self.Baker().map_folders([]), {})


class TestInPlace(LightmapBakerCase):
    def setUp(self):
        super().setUp()
        self.host.add("a", "b", "c")
        self.baked("a", "b", "c")
        self.save()

    def why(self, *targets, baker=None, **kwargs):
        plan = (baker or self.Baker())._in_place_plan(list(targets), **kwargs)
        return (plan.placed, next(iter(plan.repack.values()), None), sorted(plan.expand))

    def test_one_that_still_fits_goes_into_its_cell(self):
        self.assertEqual(self.why("a"), (["a"], None, []))
        result = self.baked("a")
        self.assertEqual(result.in_place, ["a"])
        self.assertEqual(result.rects["a"], self.records.lightmap_info("a")["scaleOffset"])

    def test_every_reader_is_laid_out_afresh(self):
        self.assertIn("laid out afresh", self.why("a", "b", "c")[1])

    def test_why_one_re_packs_its_whole_group(self):
        baker = self.Baker()
        self.assertIn("this bake 128 px", self.why("a", baker=self.Baker(resolution=128))[1])
        self.assertIn("another folder", self.why("a", folders={"a": self.tmp("scene", "x")})[1])
        self.assertIn("it holds intensity 1, this bake 2", self.why("a", intensity=2.0)[1])
        baker.extent = (2.0, 1.0)
        placed, why, joins = self.why("a", baker=baker)
        self.assertEqual(why, "a: its cell no longer fits (+100% area); its 2 other members re-bake with it")
        self.assertEqual((placed, joins), ([], ["b", "c"]))
        self.assertEqual(self.why("a", baker=baker, expand=False)[2], [])
        self.host.add("d")
        self.assertIn("d is new to it", self.why("d")[1])

    def test_one_baked_before_cells_were_recorded(self):
        self.records._data_nodes().texts.pop(
            next(k for k in self.host.records.texts if "bake_state" in str(k[1]))
        )
        self.assertIn("3 of its 3 readers have no recorded cell", self.why("a")[1])

    def test_a_copy_writes_its_source_s_atlas_into_its_own(self):
        source = self.records.lightmap_info("a")["path"]
        before = self.host.read_map(source).copy()
        self.save(os.path.join(self.root, "copy.scn"))
        baker = self.Baker()
        baker.level = {"a": 0.9}
        self.host.scene["a"].x = 9.0
        report = baker.stale_report(reach=0)
        self.assertEqual(report.forked, {"mat_Lightmap.exr": "room.scn"})
        self.assertEqual(baker.rebake_changed(reach=0).in_place, ["a"])
        self.assertEqual({self.map_of(n) for n in "abc"}, {"mat_Lightmap_1.exr"})
        self.save()
        np.testing.assert_array_equal(self.host.read_map(source), before)


class TestWhereAMapLands(LightmapBakerCase):
    def place(self, name, owner="a", claims=None, **attrs):
        baker = self.Baker(**attrs)
        source = self.touch("work", name)
        out = baker._place_unpacked({owner: (source, None)}, self.out, claims=claims)
        return os.path.basename(out[owner][0]) if out else None

    def test_a_name_another_object_reads_is_not_taken(self):
        self.assertEqual(self.place("M.exr"), "M.exr")
        self.assertEqual(self.place("M.exr", claims={"m.exr": {"a"}}), "M.exr", "its own")
        self.assertEqual(self.place("M.exr", claims={"m.exr": {"a", "b"}}), "M_1.exr")
        self.assertEqual(self.place("M.exr"), "M_2.exr", "nor a file nobody here reads")

    def test_a_held_file_sends_it_to_the_next_name_and_says_so(self):
        real = self.Baker._move_into_place

        def held(source, destination):
            if destination.endswith("M.exr"):
                raise OSError(13, "held")
            real(source, destination)

        with unittest.mock.patch.object(self.Baker, "_move_into_place", staticmethod(held)):
            with unittest.mock.patch.object(self.Baker.logger, "warning") as said:
                self.assertEqual(self.place("M.exr"), "M_1.exr")
        self.assertIn("another file's map", said.call_args[0][0])
        with unittest.mock.patch.object(
            self.Baker, "_move_into_place", staticmethod(unittest.mock.Mock(side_effect=OSError))
        ):
            self.assertIsNone(self.place("N.exr"), "left out: it keeps the map it had")

    def test_a_recorded_bake_waits_for_the_save(self):
        self.host.add("a")
        path = self.baked("a").maps["a"]
        self.assertEqual(os.listdir(self.out), [])
        self.assertTrue(os.path.isfile(path))
        self.save()
        self.assertEqual(os.listdir(self.out), ["mat_Lightmap.exr"])

    def test_cells_and_regions(self):
        baker = self.Baker(resolution=8)
        mask = baker._cells_mask([[0.5, 0.5, 0.5, 0.0]])
        self.assertEqual((int(mask.sum()), bool(mask[-1, -1])), (16, True))
        self.assertFalse(baker._cells_mask([]).any())
        self.assertEqual(baker.plan_sizes({"m": [("a", [0.5, 1.0, 0, 0])]}), {"a": (4, 8)})
        rect = baker._onto_layout([0.5, 0.5, 0, 0], "a", {"a": (0.0, 0.0, 0.5, 0.5)})
        self.assertEqual([round(v, 6) for v in rect], [1.0, 1.0, 0.0, 0.0])
        self.assertEqual(baker._onto_layout([1, 1, 0, 0], "b", {"a": (0, 0, 1, 1)}), [1, 1, 0, 0])


class TestCombine(LightmapBakerCase):
    """One material and its duplicate, each baked to a map of its own."""

    def setUp(self):
        super().setUp()
        self.host.add("a", "b")
        self.host.materials = {"a": "red", "b": "blue"}
        baker = self.Baker()
        baker.level = {"red": 0.2, "blue": 0.8}
        self.baked("a", "b", baker=baker)
        self.save()
        self.host.materials = {"a": "red", "b": "red.001"}
        self.baker = self.Baker()

    def test_a_split_packs_into_one_atlas(self):
        lit = self.records.bake_state()["objects"]["a"]["lighting"]
        self.assertEqual(self.baker.combine_sizes(), [(64, 0.5), (128, 1.0)])
        result = self.baker.combine()
        self.assertEqual({self.map_of("a"), self.map_of("b")}, {"red.exr"})
        image = self.host.read_map(result.maps["a"])
        self.assertEqual(image.shape[:2], (128, 128))
        np.testing.assert_allclose((image[:, :64].mean(), image[:, 64:].mean()), (0.2, 0.8), atol=0.01)
        self.assertIn(("merge", ["a", "b"], None), self.baker.calls)
        self.assertEqual(self.host.steps[-1], "Combine Lightmaps")
        self.assertEqual(self.records.bake_state()["objects"]["a"]["lighting"], lit, "not re-lit")
        self.assertIn("no map is split", self.baker.combine().refused)

    def test_only_the_maps_named(self):
        self.assertIn("no map is split", self.baker.combine(["other.exr"]).refused)
        self.assertTrue(self.baker.combine(["RED_Lightmap.exr"], merge_materials=False).maps)
        self.assertEqual(self.baker.calls, [])

    def test_a_cancel_writes_and_merges_nothing(self):
        result = self.baker.combine(on_progress=lambda *_a: False)
        self.assertTrue(result.cancelled)
        self.assertEqual(self.baker.calls, [])
        self.assertEqual(self.map_of("a"), "red_Lightmap.exr")

    def test_the_report_names_the_split_and_its_materials(self):
        report = self.baker.stale_report(reach=0)
        self.assertEqual(sorted(report.split), ["blue_Lightmap.exr", "red_Lightmap.exr"])
        self.assertEqual(report.split_materials["red_Lightmap.exr"], ("red", "red.001"))


class HostMembers(unittest.TestCase):
    def test_what_the_rules_use_of_a_host_is_listed(self):
        """:attr:`LightmapBakerBase.HOST_MEMBERS` is what each host's own test holds."""
        path = sys.modules[LightmapBakerBase.__module__].__file__
        with open(path, encoding="utf-8") as fh:
            tree = ast.parse(fh.read())
        bases = {c.__name__ for c in LightmapBakerBase.__mro__}
        named = [
            node
            for part in tree.body
            if isinstance(part, ast.ClassDef) and part.name in bases
            for node in ast.walk(part)
            if isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", "cls")
        ]
        used = {n.attr for n in named} | set(LightmapBakerBase._RULE_SWITCHES)
        own = {n.attr for n in named if isinstance(n.ctx, ast.Store)} | {"logger"}
        of_a_host = {n for n in used - own if not hasattr(LightmapBakerBase, n)}
        of_a_host |= own.intersection(LightmapBakerBase.HOST_MEMBERS)
        self.assertEqual(of_a_host, set(LightmapBakerBase.HOST_MEMBERS))


if __name__ == "__main__":
    unittest.main()

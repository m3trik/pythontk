# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.geo_utils.uv.texture_combine (TextureCombineBase -- a combine's steps and record).

The plan and the pack are pinned in ``test_uv_combine``, the way back in
``test_combine_map``; this pins what the two host libraries share past them: what is
gathered and refused, the order of the steps, what a failure puts back, what is recorded,
which file a run may write over, and which lightmap a combine keeps, renames or re-packs.

A scene of plain arrays stands in for the host, its pictures real ones the real transfer
paints, so that the law is measured on them: **no face shows anything else after a
restore**. Each library's ``test_texture_combine.py`` pins its own adapter.
"""

import contextlib
import copy
import hashlib
import itertools
import json
import os
import random
import shutil
import types
import unittest
from unittest import mock

import numpy as np
import pythontk as ptk
from PIL import Image

from pythontk.geo_utils.uv._combine_map import CombineMap
from test_combine_map import SPOTS, _look, _paint, _read

SIZE = 256


def _shelf(meshes, **_options):
    """A packer double: each mesh in a cell of a grid, one scale throughout. The
    engine is ``test_uv_pack``'s; a crowded machine makes it wait seconds a pack."""
    side = int(np.ceil(np.sqrt(len(meshes))))
    points = [np.asarray(uvs, dtype=np.float64) for uvs, _triangles in meshes]
    scale = 0.8 / side / max(np.ptp(uvs, axis=0).max() for uvs in points)
    cells = [np.array(divmod(i, side)[::-1]) + 0.1 for i in range(len(points))]
    return types.SimpleNamespace(
        uvs=[(uvs - uvs.min(axis=0)) * scale + c / side for uvs, c in zip(points, cells)],
        written=[np.ones(len(uvs), dtype=bool) for uvs in points],
        utilization=0.5,
    )


def _digest(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


class _Written(dict):
    """A scene's record of the files it wrote, by path."""

    def wrote(self, path):
        return self.get(os.path.normcase(os.path.abspath(path))) == _digest(path)

    def stamp(self, paths):
        self.update({os.path.normcase(os.path.abspath(path)): _digest(path) for path in paths})


class _Engine:
    """A texture-transfer engine double over a :class:`_Scene`: the real maps, and a
    material a picture, named as the hosts' engines name theirs."""

    def __init__(self, scene):
        self.scene = scene

    def shader_types(self):
        return self.scene.types

    def run(self, jobs, **options):
        scene = self.scene
        scene.log.append("run")
        scene.runs.append((jobs, options))
        in_place = options["assign_from"] == "in_place"
        reads = {p for job in jobs.values() for s in job["sources"] for p in s["maps"].values()}
        named = {}
        for label, job in jobs.items():
            base = options.get("output_name") or label
            if options.get("output_name") and len(jobs) > 1:
                base = f"{base}_{label}"
            name, k = base, 0
            while name in named or not self._free(name, job, options, reads):
                k += 1
                name = f"{base}_{k}"
            named[name] = job
        written = ptk.UvTransfer.transfer_materials(
            named,
            output_dir=options["output_dir"],
            size=options["size"],
            supersample=options["supersample"],
            padding=options["padding"],
        )
        if scene.run_error:
            raise scene.run_error
        results = {}
        for label, (name, maps) in zip(jobs, written.items()):
            if in_place:
                for name in jobs[label]["in_place"]:
                    scene.materials[name]["maps"].update(maps)
            else:
                if name in scene.materials:
                    options["replace"](name)
                scene.materials[name] = {"maps": dict(maps), "output": True}
            for each in jobs[label]["in_place"] if in_place else [name]:
                if jobs[label].get("number"):
                    scene.materials[each]["number"] = jobs[label]["number"]
            results[label] = {"material": name, "maps": maps}
        return results

    def _free(self, name, job, options, reads):
        scene, path = self.scene, f"{options['output_dir']}/{name}_BaseColor.png"
        if options["assign_from"] != "in_place" and name in scene.materials:
            wearers = {t for on in scene.wearing([name]).values() for t in on}
            if (
                "output" not in scene.materials[name]
                or name in options["keep"]
                or wearers - set(job["owners"])
            ):
                return False
        if path in {p for paths in (job.get("paths") or {}).values() for p in paths}:
            return True
        return not os.path.isfile(path) or (path not in reads and options["writable"](path))


class _Scene(ptk.PureTextureCombineHost):
    """Meshes of polygons shown by named objects, and what the materials read."""

    def __init__(self, folder):
        self.dir = folder
        self.meshes, self.objects, self.own, self.materials = {}, {}, {}, {}
        #: The record, and what released versions kept of theirs.
        self.sets, self.released = [], {}
        self.files = _Written()
        self.log, self.undo, self.runs = [], [], []
        self.types = {"standard": "Standard"}
        self.run_error = None
        self.in_edit = False
        self.shut = {}  # what is locked, and why
        self.unloaded = set()  # materials worn where nothing is loaded
        self.selection = []
        self.follows = {}  # {the key of a mesh: that of the one it is drawn from}
        #: The materials that tile their maps, the files painted on, those a light reads.
        self.tiled, self.dirty, self.lights = set(), set(), set()
        self.drops = False  # a material nothing uses, when it is saved
        self.fakes = set()
        self.lightmaps = None

    def add(self, name, islands, worn="matA", key=None):
        """An object *name* showing a mesh of one quad per ``(u, v, size)`` island; *worn*
        one material, or one a face."""
        quad = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=np.float64)
        uvs = np.concatenate([quad * s + (u, v) for u, v, s in islands]).astype(np.float32)
        worn = [worn] * len(islands) if isinstance(worn, str) else worn
        self.show(name, _read(uvs, list(np.arange(4 * len(islands)).reshape(-1, 4)), worn), key)
        return name

    def show(self, name, read, key=None):
        """*name* shows the mesh *read* from now on."""
        self.objects[name] = key or f"id-{name}"
        self.meshes[self.objects[name]] = {**read, "tri_area": np.ones(len(read["tri_face"]))}

    def mesh(self, name):
        return self.meshes[self.objects[name]]

    def uvs(self, name):
        return self.mesh(name)["uvs"]

    def copy(self, name, new):
        """*new* shows a copy of *name*'s mesh."""
        self.show(new, copy.deepcopy(self.mesh(name)))
        if name in self.own:
            self.own[new] = copy.deepcopy(self.own[name])

    def polygons(self, name, polygons, worn=None):
        """*name*'s mesh is made of *polygons* of its UV points from now on."""
        self.show(name, _read(self.uvs(name), polygons, worn or self.worn(name)), self.objects[name])

    def join(self, name, *others):
        """*others* joined to *name*."""
        parts = [(self.mesh(each), self.worn(each)) for each in (name, *others)]
        starts = np.cumsum([0, *(len(mesh["uvs"]) for mesh, _worn in parts)])
        self.show(
            name,
            _read(
                np.concatenate([mesh["uvs"] for mesh, _worn in parts]),
                [p + start for (mesh, _w), start in zip(parts, starts) for p in mesh["polygons"]],
                [material for _mesh, worn in parts for material in worn],
            ),
            self.objects[name],
        )
        for each in others:
            del self.objects[each]

    def holder(self, name):
        """What holds *name*'s face materials: its mesh, or itself."""
        return self.own.get(name) or self.mesh(name)

    def wear(self, name, *materials):
        """*name* shows its mesh in *materials* of its own, one a face."""
        held = list(dict.fromkeys(materials))
        faces = np.array([held.index(material) for material in materials])
        self.own[name] = {"materials": held, "face_material": faces}

    def paint(self, name, material, faces=slice(None)):
        """The *faces* of *name* wear *material*, or none (``""``)."""
        held = self.holder(name)
        if material and material not in held["materials"]:
            held["materials"] = [*held["materials"], material]
        held["face_material"][faces] = held["materials"].index(material) if material else -1

    def unwear(self, material):
        """What a deleted *material* leaves on the faces that wore it: nothing."""
        for held in (*self.meshes.values(), *self.own.values()):
            if material in held["materials"]:
                held["face_material"][held["face_material"] == held["materials"].index(material)] = -1
        self.materials.pop(material, None)

    def save(self):
        """The file saved and opened: a material nothing uses is gone."""
        used = self.fakes.union(*map(self.worn, self.objects))
        self.materials = {m: held for m, held in self.materials.items() if m in used}

    def worn(self, name):
        held = self.holder(name)
        return [held["materials"][i] if i >= 0 else "" for i in held["face_material"].tolist()]

    def shows(self):
        """``{(object, face): what each spot of the face shows}``, ``None`` for a face whose
        material reads no picture."""
        pictures, out = {}, {}
        for name in self.objects:
            mesh, worn = self.mesh(name), self.worn(name)
            tri, face, _island = CombineMap.triangles(mesh)
            for at, f in zip(tri, face.tolist()):
                path = (self.materials.get(worn[f]) or {"maps": {}})["maps"].get("baseColor")
                if path and path not in pictures:
                    pictures[path] = np.asarray(Image.open(path).convert("RGB")).astype(float)
                look = _look(pictures[path], SPOTS @ mesh["uvs"][at]) if path else None
                out.setdefault((name, f), []).append(look)
        return out

    # -- the seam
    def resolve_meshes(self, objects):
        objects = self.selection if objects is None else objects
        keys = [self.objects[o] for o in objects if o in self.objects]
        return [n for n, k in self.objects.items() if k in keys]

    def sharing(self, transform):
        key = self.objects.get(transform)
        return [n for n, k in self.objects.items() if k == key] if key else []

    def keyed(self, key):
        shown = [n for n, k in self.objects.items() if k == key]
        return [shown] if shown else []

    def locked(self, transform):
        return self.shut.get(transform, "")

    def layout(self, transform, uv_set):
        mesh = self.mesh(transform)
        return mesh["uvs"].copy(), mesh["uv_ids"].copy()

    def read_mesh(self, transform, uv_set=None):
        read = copy.deepcopy(self.mesh(transform))
        if not len(read["uvs"]):
            raise ValueError(f"{transform}: no UVs")
        return read

    def read_faces(self, components):
        out = {}
        for component in components:
            node, _, ids = component.partition(".f[")
            lo, hi = ids.rstrip("]").split(":")
            if node in self.objects:
                out.setdefault(node, []).extend(range(int(lo), int(hi) + 1))
        return out

    def differing(self, transforms):
        apart = [t for t in transforms[1:] if self.own.keys() & {t, transforms[0]}]
        looks = [self.holder(t) for t in apart]
        return {t: (list(h["materials"]), h["face_material"].copy()) for t, h in zip(apart, looks)}

    def numbered(self):
        return {m: held["number"] for m, held in self.materials.items() if "number" in held}

    def readers(self, paths):
        key, out = ptk.TextureCombineBase._path_key, {}
        for path in paths:
            for material, held in self.materials.items():
                if key(path) in map(key, held["maps"].values()):
                    out.setdefault(path, []).append(material)
        return out

    def wearing(self, materials):
        out = {}
        for material in materials:
            on = [name for name in self.objects if material in self.worn(name)]
            if on:
                out[material] = on
        return out

    def away(self, materials):
        return [material for material in materials if material in self.unloaded]

    def source_spec(self, material):
        held = self.materials.get(material) or {"maps": {}}
        return {"name": material, "maps": dict(held["maps"]), "constants": {}, "id": id(held)}

    def same_material(self, source):
        return id(self.materials[source["name"]]) == source.get("id")

    def has_material(self, material):
        return material in self.materials

    def rename_material(self, material, name):
        self.materials[name] = self.materials.pop(material)
        for held in (*self.meshes.values(), *self.own.values()):
            held["materials"] = [name if m == material else m for m in held["materials"]]
        return name

    def delete_material(self, material):
        self.unwear(material)

    def assign_faces(self, transforms, faces, own=False):
        self._edit()
        for transform in transforms:
            if own and transform not in self.own:
                held = self.holder(transform)
                self.own[transform] = {k: copy.copy(held[k]) for k in ("materials", "face_material")}
        for held in {id(h): h for h in map(self.holder, transforms)}.values():
            for material, ids in faces.items():
                if material not in held["materials"]:
                    held["materials"] = [*held["materials"], material]
                held["face_material"][ids] = held["materials"].index(material)

    def placed(self, material):
        return sorted(self.materials[material]["maps"].values()) if material in self.tiled else []

    def unsaved(self, paths):
        return [path for path in paths if path in self.dirty]

    def busy(self, path):
        return path in self.lights

    def kept(self, material):
        return material in self.fakes

    def keep(self, materials):
        kept = [m for m in materials if self.drops and m in self.materials and m not in self.fakes]
        self.fakes.update(kept)
        return kept

    def release(self, materials):
        self.fakes.difference_update(materials)

    def _edit(self):
        """An edit is made in the state :meth:`editing` holds, and in no other."""
        if not self.in_edit:
            raise AssertionError("edited outside editing()")

    def write_layout(self, transform, uv_set, layout):
        self._edit()
        self.log.append("write")
        mesh, (uvs, ids) = self.mesh(transform), layout
        np.testing.assert_array_equal(ids, mesh["uv_ids"])
        was = mesh["uvs"]
        mesh["uvs"] = np.asarray(uvs).astype(np.float32).astype(np.float64)
        for key, source in self.follows.items():
            if source == self.objects[transform]:  # what is written to one runs on
                self.meshes[key]["uvs"] = self.meshes[key]["uvs"] + mesh["uvs"] - was

    @contextlib.contextmanager
    def editing(self, objects):
        was, self.in_edit = self.in_edit, True
        try:
            yield
        finally:
            self.in_edit = was

    @contextlib.contextmanager
    def undo_chunk(self, name):
        self.undo.append(name)
        yield

    def require_packer(self):
        self.log.append("packer")

    def texture_transfer(self, level):
        return _Engine(self)

    def load_records(self, released=False):
        return copy.deepcopy(self.released if released else self.sets)

    def save_records(self, data, released=False):
        self._edit()
        data = json.loads(json.dumps(data))  # what a scene can keep
        if released:
            self.released = data
        else:
            self.sets = data

    def written(self):
        return self.files

    def lightmap_records(self):
        return self.lightmaps

    def pending_files(self):
        return self.lightmaps.pending

    def lightmap_uvs(self, transform, uv_set):
        return self.lightmaps.uvs.get(transform)

    def read_lightmap(self, path):
        return self.lightmaps.images.get(os.path.basename(path))

    def write_lightmap(self, staging, crop, source):
        path = staging.path(extension=os.path.splitext(source)[1])
        self.lightmaps.crops[path] = crop
        return path

    def pack_lightmaps(self, crops, regions, output_dir, resolution):
        self.lightmaps.packs.append((crops, regions, output_dir, resolution))
        packed = {o: (f"{output_dir}/kit_Lightmap.exr", [1, 1, 0, 0]) for o in crops}
        return packed, lambda maps, scale_offsets: self.lightmaps.commits.append(
            (maps, scale_offsets)
        )


class _Case(unittest.TestCase):
    def setUp(self):
        packer = mock.patch.object(ptk.UvPack, "pack_islands", staticmethod(_shelf))
        packer.start()
        self.addCleanup(packer.stop)
        self.artifacts = ptk.TempArtifacts("texture_combine_test", policy="scoped")
        self.addCleanup(self.artifacts.cleanup)
        self.dir = self.artifacts.dir_path().replace("\\", "/")
        self.scene = scene = _Scene(self.dir)
        self.Combine = type("Combine", (ptk.TextureCombineBase,), {"HOST": scene})
        self.engine = self.Combine(log_level="ERROR")
        for name, path in _paint(self.dir).items():
            scene.materials[f"mat{name}"] = {"maps": {"baseColor": path}}

    def _kit(self):
        """Two materials; A2 is a stacked copy of A1 (the same UVs)."""
        self.scene.add("A1", [(0.1, 0.1, 0.3)])
        self.scene.add("A2", [(0.1, 0.1, 0.3)])
        self.scene.add("B", [(0.1, 0.1, 0.3), (0.6, 0.6, 0.25)], "matB")
        return ["A1", "A2", "B"]

    def _combine(self, objects, **options):
        options = {
            "name": "kit",
            "map_size": SIZE,
            "padding": 4,
            "output_dir": self.dir,
            "sizing": "density",
            **options,
        }
        return self.engine.combine(objects, **options)

    def _look(self):
        """What the scene holds of each object: its UVs and what each face wears."""
        return {name: (self.scene.uvs(name).copy(), self.scene.worn(name)) for name in self.scene.objects}

    def _assert_look(self, look, objects=None):
        """*objects* are as *look* has them, their UVs to a thousandth of a texel."""
        for name in objects or look:
            np.testing.assert_allclose(self.scene.uvs(name), look[name][0], atol=1e-6, err_msg=name)
            self.assertEqual(self.scene.worn(name), look[name][1], name)

    @contextlib.contextmanager
    def _law(self):
        """A block after which no face shows anything else."""
        before = self.scene.shows()
        yield
        for (name, face), looks in self.scene.shows().items():
            for now, was in zip(looks, before[name, face]):
                self.assertEqual(now is None, was is None, (name, face))
                if was is not None:
                    self.assertLess(np.abs(now - was).max(), 24, (name, face, self.scene.worn(name)[face]))


class TestPureHost(unittest.TestCase):
    def test_with_no_scene_there_is_nothing_to_combine(self):
        self.assertIsInstance(ptk.PureTextureCombineHost(), ptk.TextureCombineHost)
        self.assertEqual(ptk.TextureCombineBase.names(), [])
        self.assertIsNone(ptk.TextureCombineBase.owner(["a"]))
        engine = ptk.TextureCombineBase()
        with self.assertRaisesRegex(ValueError, "no meshes to combine"):
            engine.gather(["a"])
        with self.assertRaisesRegex(ValueError, "no combine named 'kit' in this scene"):
            engine.restore("kit")
        self.assertIsNone(engine.consolidate_lightmaps(["a"], "kit")["how"])


class TestGatherAndPlan(_Case):
    def test_objects_that_share_a_mesh_are_read_once(self):
        self._kit()
        self.scene.objects["A1_copy"] = self.scene.objects["A1"]
        inputs = self.engine.gather(["A1", "B"])
        self.assertEqual(inputs.transforms, ["A1", "B", "A1_copy"])
        self.assertEqual(inputs.shapes["A1"]["transforms"], ["A1", "A1_copy"])
        self.assertEqual([s.key for s in inputs.shells], [("A1", 0), ("B", 0), ("B", 1)])
        self.assertEqual(set(inputs.sources), {"matA", "matB"})
        self.assertEqual(inputs.sources["matA"]["resolution"], SIZE)

    def test_a_locked_mesh_is_refused_with_all_it_would_change(self):
        """Told after the first was written, a person had half a combine."""
        kit = self._kit()
        inputs = self.engine.gather(kit)
        self.scene.shut = {"B": "the shape of B is locked"}
        before = self._look()
        for given in (None, inputs):  # locked since the panel's plan, too
            with self.assertRaisesRegex(ValueError, "the shape of B is locked"):
                self._combine(kit, inputs=given)
        self._combine(["A1", "A2"])
        packed = self._look()
        with self.assertRaisesRegex(ValueError, "the shape of B is locked"):
            self.engine.update("kit", objects=kit)
        self._assert_look(packed)
        self.scene.shut = {"A1": "the shape of A1 is locked"}
        self.assertEqual(self.engine.skipped("kit"), ["the shape of A1 is locked"])
        self.assertEqual(self.engine.restore("kit"), ["A2"])
        self.scene.shut = {}
        self.assertEqual(self.engine.restore("kit"), ["A1"])
        self._assert_look(before)

    def test_uv_sets_of_two_names_are_refused_in_the_hosts_words(self):
        self._kit()
        self.scene.mesh("B")["uv_set"] = "other"
        said = r"UV sets are named differently \(map1, other\)"
        with self.assertRaisesRegex(ValueError, said):
            self.engine.gather(["A1", "B"])
        self._combine(["A1", "A2"])
        packed = self._look()
        with self.assertRaisesRegex(ValueError, said):  # before it puts one back
            self.engine.update("kit", objects=["A1", "A2", "B"])
        self._assert_look(packed)

    def test_the_most_specific_row_sets_an_islands_scale(self):
        inputs = self.engine.gather(self._kit())
        self.engine.apply_rows(
            inputs,
            [
                {"kind": "faces", "target": "B.f[1:1]", "scale": 3.0},
                {"kind": "mesh", "target": ["B"], "scale": 2.0},
                {"kind": "material", "target": ["matA", "matB"], "scale": 0.5},
            ],
        )
        self.assertEqual([s.scale for s in inputs.shells], [0.5, 0.5, 2.0, 3.0])
        rows = [{"kind": "material", "target": "matB", "scale": 4.0}]
        self._combine(["A1", "A2", "B"], inputs=inputs, rows=rows)  # those it is given
        self.assertEqual([s.scale for s in inputs.shells], [1.0, 1.0, 4.0, 4.0])
        self.engine.apply_rows(inputs)  # the rows are gone: so are their scales
        self.assertEqual([s.scale for s in inputs.shells], [1.0] * 4)

    def test_material_faces_are_ranges_on_every_object(self):
        inputs = ptk.CombineInputs(
            shapes={
                "id": {
                    "materials": ["matX", "matY", "matUnworn"],
                    "face_material": np.array([1, 0, 1, 1]),
                    "transforms": ["a", "b"],
                }
            }
        )
        self.assertEqual(
            self.Combine.material_faces(inputs, "matY"),
            ["a.f[0:0]", "a.f[2:3]", "b.f[0:0]", "b.f[2:3]"],
        )
        self.assertEqual(self.Combine.material_faces(inputs, "matUnworn"), [])
        self.assertEqual(self.Combine.material_faces(inputs, "other"), [])


class TestCombine(_Case):
    def test_a_combine_changes_no_face_and_leaves_one_material(self):
        kit = self._kit()
        self.scene.drops = True
        with self._law():
            result = self._combine(kit)
        self.assertEqual(self.scene.log, ["packer", "run", "write", "write", "write"])
        self.assertEqual(self.scene.undo, ["Texture Combine: kit"])
        np.testing.assert_allclose(self.scene.uvs("A1"), self.scene.uvs("A2"))
        self.assertEqual(result["material"], "kit")
        self.assertEqual(result["maps"], {"baseColor": f"{self.dir}/kit_BaseColor.png"})
        self.assertEqual(result["meshes"], 3)
        self.assertEqual({m for name in kit for m in self.scene.worn(name)}, {"kit"})
        self.assertEqual(self.Combine.names(), ["kit"])
        self.assertEqual(self.Combine.members("kit"), kit)
        self.assertEqual(self.Combine.owner(["A2"]), "kit")
        self.assertEqual(self.Combine.entry("kit")["kept"], ["matA", "matB"])

    def test_what_was_asked_is_recorded_and_not_what_it_came_to(self):
        """Auto spacing stays Auto, which another atlas size reads its own gutter from;
        lightmaps left alone stay so in an update."""
        with mock.patch.object(ptk.UvCombine, "pack", side_effect=ptk.UvCombine.pack) as pack:
            self._combine(self._kit(), padding=7)
            self.assertEqual(self.Combine.entry("kit")["settings"]["padding"], 7)
            self.engine.update("kit", padding=None, map_size=512)
        auto = round(ptk.MathUtils.calculate_uv_padding(512))
        self.assertEqual([call.kwargs["padding"] for call in pack.call_args_list], [7, auto])
        self.assertIsNone(self.Combine.entry("kit")["settings"]["padding"])
        self.engine.restore("kit")
        asked = []
        self.engine.consolidate_lightmaps = lambda *args: asked.append(args) or {"how": None}
        result = self._combine(["A1", "A2", "B"], lightmaps=False)
        self.assertEqual((asked, result["lightmaps"]), ([], {}))
        self.engine.update("kit")
        self.assertEqual(asked, [])
        self.engine.update("kit", lightmaps=True)
        self.assertEqual(asked, [(["A1", "A2", "B"], "kit")])

    def test_objects_that_show_one_mesh_in_two_materials_get_a_picture_each(self):
        self.scene.add("A", [(0.1, 0.1, 0.3), (0.5, 0.5, 0.3), (0.1, 0.6, 0.3)])
        self.scene.objects["B"] = self.scene.objects["A"]
        self.scene.wear("B", "matB", "matA", "matA")
        before = self._look()
        with self._law():
            result = self._combine(["A"])
        self.assertEqual(list(result["results"]), ["kit_matA", "kit_matB"])  # most faces first
        self.assertEqual(result["material"], "kit_matA")
        self.assertEqual(self.scene.worn("B"), ["kit_matB", "kit_matA", "kit_matA"])
        with self._law():
            self.engine.restore("kit")
        self._assert_look(before)

    def test_the_transfer_is_asked_for_only_what_was_given(self):
        kit = self._kit()
        self._combine(kit)
        self.assertNotIn("assign_shader_type", self.scene.runs[0][1])
        self.engine.restore("kit")
        self._combine(kit, assign_shader_type="standard")
        self.assertEqual(self.scene.runs[1][1]["assign_shader_type"], "standard")
        self.scene.types = {}
        with self.assertRaisesRegex(ValueError, "'standard'"):
            self.engine.update("kit", assign_shader_type="standard")
        self.assertEqual(len(self.scene.runs), 2)

    def test_what_fails_leaves_the_scene_as_it_was(self):
        kit, write = self._kit(), self.scene.write_layout
        before = self._look()

        def torn(transform, uv_set, layout):
            if transform == "B" and not np.allclose(layout[0], before["B"][0]):
                write(transform, uv_set, (np.zeros_like(layout[0]), layout[1]))
                raise RuntimeError("torn")
            write(transform, uv_set, layout)

        for name, error in (("run_error", RuntimeError("torn")), ("write_layout", torn)):
            with self.subTest(name), mock.patch.object(self.scene, name, error):
                with self.assertRaisesRegex(RuntimeError, "torn"):
                    self._combine(kit)
                self._assert_look(before)
                self.assertEqual(self.Combine.names(), [])

    def test_a_face_with_no_uvs_or_no_material_is_left_alone(self):
        self.scene.add("A", [(0.1, 0.1, 0.3), (0.5, 0.5, 0.3), (0.1, 0.6, 0.3)], ["matA", "", "matB"])
        self.scene.mesh("A")["uv_ids"][8:] = -1
        before = self._look()
        with self._law():
            self._combine(["A"])
        self.assertEqual(self.scene.worn("A"), ["kit", "", "matB"])
        np.testing.assert_array_equal(self.scene.uvs("A")[4:], before["A"][0][4:])
        self.engine.restore("kit")
        self._assert_look(before)

    def test_what_cannot_be_combined_is_refused_before_anything_changes(self):
        self._kit()
        self.scene.materials["matNone"] = {"maps": {}}
        self.scene.add("plain", [(0, 0, 1)], "matNone")
        with self.assertRaisesRegex(ValueError, "no source material carries"):
            self._combine(["plain"])
        self._combine(["A1", "B"])
        with self.assertRaisesRegex(ValueError, "a combine named 'kit' exists"):
            self._combine(["A2"])
        with self.assertRaisesRegex(ValueError, "1 of these meshes are already in the combine 'kit'"):
            self._combine(["A1", "A2"], name="other")
        self.assertEqual(self.scene.undo, ["Texture Combine: kit"])

    def test_a_source_map_that_cannot_be_read_is_refused_before_anything_changes(self):
        kit = self._kit()
        path = self.scene.materials["matB"]["maps"]["baseColor"]
        self._combine(["A1"], name="one")
        for act in (lambda: self._combine(["B"]), lambda: self.engine.update("one", objects=kit)):
            os.rename(path, f"{path}.away")
            look, log = self._look(), list(self.scene.log)
            with self.assertRaisesRegex(ValueError, "^matB reads .*, not on disk$"):
                act()
            self._assert_look(look)
            self.assertEqual(self.scene.log, log)
            os.rename(f"{path}.away", path)
        scene = self.scene
        for held, item, why in (
            (scene.dirty, path, "painted on and not saved"),
            (scene.tiled, "matB", "tiled or moved by a node"),
        ):
            held.add(item)
            with self.assertRaisesRegex(ValueError, f"^matB reads .*, {why}$"):
                self._combine(["B"])
            held.clear()

    def test_a_source_that_is_the_lesser_one_of_its_island_is_read_too(self):
        """An island is its dominant material's; what else its faces wear is painted as well."""
        points = [(0.1 + 0.2 * (i // 2), 0.1 + 0.2 * (i % 2)) for i in range(8)]
        quads = [np.array([2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1]) for i in range(3)]
        path = self.scene.materials["matB"]["maps"]["baseColor"]
        strip = _read(np.array(points, dtype=np.float32), quads, ["matA", "matB", "matA"])
        for act in (lambda: self._combine(["strip"]), lambda: self.engine.update("kit")):
            self.scene.show("strip", strip) if not self.scene.sets else None
            look = self._look()
            os.rename(path, f"{path}.away")
            with self.assertRaisesRegex(ValueError, "^matB reads .*, not on disk$"):
                act()
            os.rename(f"{path}.away", path)
            self.scene.tiled = {"matB"}
            with self.assertRaisesRegex(ValueError, "^matB reads .*, tiled or moved by a node$"):
                act()
            self.scene.tiled = set()
            self._assert_look(look)
            if not self.scene.sets:
                self._combine(["strip"])
        # What no face of an island wears is not the combine's to read.
        self.engine.restore("kit")
        self.scene.mesh("strip")["materials"].append("matC")
        self.scene.tiled = {"matC"}
        with self._law():
            self._combine(["strip"])
        self.assertEqual([spec["name"] for spec in self.Combine.entry("kit")["sources"]], ["matA", "matB"])

    def test_what_is_painted_on_a_picture_is_not_lost(self):
        """In the scene, and in no file yet: the run that would read it anew is refused."""
        self._combine(self._kit())
        look = self._look()
        self.scene.dirty = {f"{self.dir}/kit_BaseColor.png"}
        for act in (self.engine.update, self.engine.recombine):
            with self.assertRaisesRegex(ValueError, "^kit_BaseColor.png: painted on and not saved -- save it first$"):
                act("kit")
            self._assert_look(look)

    def test_what_a_restored_combine_left_is_replaced_by_the_next(self):
        """Its material and its maps, unless they are something's still."""
        kit = self._kit()
        for _again in range(3):
            self.assertEqual(self._combine(kit)["material"], "kit")
            self.engine.restore("kit")
        self.assertEqual([each for each in os.listdir(self.dir) if each.startswith("kit")], ["kit_BaseColor.png"])
        self.scene.add("other", [(0.2, 0.2, 0.3)], "kit")
        held = _digest(f"{self.dir}/kit_BaseColor.png")
        self.assertEqual(self._combine(["other"], name="big")["material"], "big")  # kit is its source
        self.assertEqual(self._combine(kit)["material"], "kit_1")
        self.assertEqual(_digest(f"{self.dir}/kit_BaseColor.png"), held)

    def test_a_blank_name_is_the_meshes_common_name(self):
        self.scene.add("chair_leg", [(0.1, 0.1, 0.3)])
        self.scene.add("chair_seat", [(0.5, 0.1, 0.3)])
        self.assertEqual(self._combine(["chair_leg", "chair_seat"], name=" ")["name"], "chair")
        self.assertEqual(self.engine.default_name([]), "combined")
        self.assertEqual(self.engine.default_name([], fallback="transfer"), "transfer")


class TestFiles(_Case):
    """Which file, and which material, a run may take the place of."""

    def test_a_picture_no_scene_is_known_to_have_written_is_stepped_past(self):
        with open(f"{self.dir}/kit_BaseColor.png", "wb") as f:
            f.write(b"another scene's")
        result = self._combine(self._kit())
        self.assertEqual(result["maps"], {"baseColor": f"{self.dir}/kit_1_BaseColor.png"})
        with open(f"{self.dir}/kit_BaseColor.png", "rb") as f:
            self.assertEqual(f.read(), b"another scene's")

    def test_an_update_writes_over_its_own_pictures(self):
        self._combine(self._kit())
        result = self.engine.update("kit", map_size=128)
        self.assertEqual(result["maps"], {"baseColor": f"{self.dir}/kit_BaseColor.png"})
        self.assertEqual(Image.open(result["maps"]["baseColor"]).size, (128, 128))
        self.assertEqual(result["left"], [])

    def test_an_update_leaves_a_picture_something_still_shows(self):
        """A part it left, a reference not loaded, another combine made of it, and a file
        another scene wrote over: each has the update write beside it."""

        def unwrapped():
            self.scene.uvs("B")[:4] *= 0.7

        def referenced():
            self.scene.unloaded = {"kit"}

        def combined():
            self.scene.add("D", [(0.1, 0.1, 0.2)], "matC")
            other = {**copy.deepcopy(self.scene.sets[0]), "id": "x", "name": "two"}
            layout = other["layouts"][0]
            layout["number"] = "other"
            layout["pictures"][0].update(material="two", maps={})
            layout["sources"][0].update(name="kit", maps=self.scene.materials["kit"]["maps"])
            self.scene.sets.append(other)

        def lit():
            self.scene.lights.add(f"{self.dir}/kit_BaseColor.png")

        def a_persons():
            maps = {**self.scene.materials["kit"]["maps"], "roughness": self.scene.materials["matC"]["maps"]["baseColor"]}
            self.scene.materials["mine"] = {"maps": maps}

        def anothers():
            with open(f"{self.dir}/kit_BaseColor.png", "ab") as f:
                f.write(b"another scene's")

        for change in (unwrapped, referenced, combined, lit, a_persons, anothers):
            with self.subTest(change.__name__):
                self.setUp()
                self._combine(self._kit())
                change()
                before = _digest(f"{self.dir}/kit_BaseColor.png")
                result = self.engine.update("kit", map_size=128)
                self.assertEqual(result["maps"], {"baseColor": f"{self.dir}/kit_1_BaseColor.png"})
                self.assertEqual(_digest(f"{self.dir}/kit_BaseColor.png"), before)
                self.assertIn("kit", self.scene.materials)

    def test_an_update_that_fails_puts_its_pictures_back_too(self):
        self._combine(self._kit())
        before, digest = self._look(), _digest(f"{self.dir}/kit_BaseColor.png")
        sets = copy.deepcopy(self.scene.sets)
        self.scene.run_error = KeyboardInterrupt()
        for act in (lambda: self.engine.update("kit", map_size=128), lambda: self.engine.recombine("kit")):
            with self.assertRaises(KeyboardInterrupt):
                act()
            self._assert_look(before)
            self.assertEqual(_digest(f"{self.dir}/kit_BaseColor.png"), digest)
            self.assertEqual(self.scene.sets, sets)

    def test_an_update_that_fails_after_its_picture_leaves_the_set_as_it_was(self):
        self._combine(self._kit())
        shown, sets = copy.deepcopy(self.scene.materials), copy.deepcopy(self.scene.sets)
        for act in ("write_layout", "assign_faces", "save_records"):
            real, look, torn = getattr(self.scene, act), self._look(), []

            def once(*args, **options):
                if not torn:
                    torn.append(act)
                    raise RuntimeError("torn")
                return real(*args, **options)

            with self.subTest(act), mock.patch.object(self.scene, act, once):
                with self._law(), self.assertRaisesRegex(RuntimeError, "torn"):
                    self.engine.update("kit", map_size=128)
                self.assertEqual((self.scene.materials, self.scene.sets), (shown, sets))
                self._assert_look(look)
        # Its pictures are the scene's to write over still.
        self.assertEqual(self.engine.update("kit")["material"], "kit")
        self.assertEqual([m for m in self.scene.materials if m.startswith("kit")], ["kit"])
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "A2", "B"])

    def test_a_run_stopped_once_it_is_recorded_leaves_one_set_whole(self):
        """The old one or the new, wherever a person stops it."""
        for act, objects in itertools.product(("save_records", "delete_material"), (None, ["A2", "B"])):
            with self.subTest(act, objects=objects):
                self.setUp()
                kit = self._kit()
                before = self._look()
                self._combine(kit)
                real, torn = getattr(self.scene, act), []

                def stopped(*args, **options):
                    real(*args, **options)
                    if not torn:
                        torn.append(act)
                        raise KeyboardInterrupt

                with self._law():
                    with mock.patch.object(self.scene, act, stopped):
                        with self.assertRaises(KeyboardInterrupt):
                            self.engine.update("kit", map_size=128, objects=objects)
                    self.assertEqual(self.engine.skipped("kit"), [])
                    self.engine.update("kit")
                    self.engine.restore("kit")
                self._assert_look(before)
                self.assertEqual(self.Combine.names(), [])

    def test_no_run_takes_the_place_of_what_another_combine_restores_to(self):
        self._kit()
        self._combine(["A1"], name="one")
        self.scene.materials["matA"]["output"] = True  # it could be an earlier run's
        result = self._combine(["B"], name="matA")
        self.assertEqual(result["material"], "matA_1")
        self.assertIn("matA", self.scene.materials)


class TestRestore(_Case):
    def test_every_mesh_goes_back(self):
        kit = self._kit()
        before = self._look()
        self._combine(kit)
        with self._law():
            self.assertEqual(self.engine.restore("kit"), kit)
        self._assert_look(before)
        self.assertEqual(self.Combine.names(), [])
        self.assertEqual(self.scene.undo[-1], "Restore Combine: kit")

    def test_a_mesh_is_never_asked_which_one_it_is(self):
        """Renamed, exchanged, copied, joined, parted: each goes back all the same."""
        kit = self._kit()
        self.scene.add("C", [(0.3, 0.3, 0.4), (0.1, 0.7, 0.2)], ["matC", "matA"])
        before = self._look()
        self._combine([*kit, "C"])
        self.scene.objects["B"], self.scene.objects["C"] = self.scene.objects["C"], self.scene.objects["B"]
        self.scene.copy("C", "copy")
        self.scene.objects["renamed"] = self.scene.objects.pop("A2")
        self.scene.join("A1", "copy")
        self.scene.polygons("B", self.scene.mesh("B")["polygons"][1:], self.scene.worn("B")[1:])
        self.assertEqual(self.engine.skipped("kit"), [])
        with self._law():
            self.engine.restore("kit")
        self._assert_look({"C": before["B"], "renamed": before["A2"]})
        self.assertEqual(self.scene.worn("A1"), ["matA", "matB", "matB"])
        np.testing.assert_allclose(self.scene.uvs("A1"), np.concatenate([before["A1"][0], before["B"][0]]), atol=1e-6)
        self.assertEqual(self.scene.worn("B"), ["matA"])
        self.assertEqual(self.Combine.names(), [])

    def test_what_does_not_go_back_is_left_and_named_and_stays_recorded(self):
        kit = self._kit()
        before = self._look()
        self._combine(kit)
        self.scene.uvs("B")[:4] = self.scene.uvs("B")[:4] * 0.5 + 0.3  # unwrapped again
        self.scene.paint("A2", "matC")  # the person's: no part of the combine any more
        packed = self._look()
        said = self.engine.skipped("kit")
        self.assertEqual(said, [f"B: 1 of its faces {CombineMap.NO_PIECE}"])
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "B"])
        self._assert_look(before, ["A1"])
        self._assert_look(packed, ["A2"])
        np.testing.assert_allclose(self.scene.uvs("B")[:4], packed["B"][0][:4], atol=1e-7)
        self.assertEqual(self.scene.worn("B"), ["kit", "matB"])
        self.assertEqual(self.Combine.names(), ["kit"])
        self.assertEqual(self.engine.skipped("kit"), said)
        self.scene.uvs("B")[:4] = (packed["B"][0][:4] - 0.3) / 0.5  # undone by hand
        self.engine.restore("kit")
        np.testing.assert_allclose(self.scene.uvs("B"), before["B"][0], atol=1e-5)
        self.assertEqual(self.Combine.names(), [])

    def test_a_layout_a_part_of_the_scene_not_loaded_may_show_stays(self):
        self._combine(self._kit())
        self.scene.unloaded = {"kit"}
        self.engine.restore("kit")
        self.assertEqual(self.Combine.names(), ["kit"])
        self.assertTrue(self.engine.forget("kit"))
        self.assertFalse(self.engine.forget("kit"))
        self.assertEqual(self.Combine.names(), [])

    def test_a_material_worn_elsewhere_too_is_named(self):
        """A restore kept the set in the list and did not say why."""
        self._combine(self._kit())
        self.assertEqual(self.engine.skipped("kit"), [])
        self.scene.unloaded = {"kit"}
        self.assertEqual(self.engine.skipped("kit"), [self.Combine.ELSEWHERE.format("kit")])
        self.engine.restore("kit")
        self.assertEqual(self.engine.skipped("kit"), [self.Combine.ELSEWHERE.format("kit")])

    def test_a_leftover_a_person_keeps_is_written_beside(self):
        kit = self._kit()
        self._combine(kit)
        self.engine.restore("kit")
        self.scene.fakes.add("kit")
        held = copy.deepcopy(self.scene.materials["kit"])
        painted = open(held["maps"]["baseColor"], "rb").read()
        made = self._combine(kit)
        self.assertNotEqual(made["material"], "kit")
        self.assertEqual(self.scene.materials["kit"], held)
        self.assertEqual(open(held["maps"]["baseColor"], "rb").read(), painted)

    def test_a_restore_that_keeps_the_record_keeps_all_of_it(self):
        self._combine(self._kit())
        sets = copy.deepcopy(self.scene.sets)
        self.engine.restore("kit", forget=False)
        self.assertEqual(self.scene.sets, sets)

    def test_a_mesh_home_from_another_file_is_told_by_its_picture(self):
        kit = self._kit()
        before = self._look()
        self._combine(kit)
        self.scene.materials["home"] = {"maps": dict(self.scene.materials["kit"]["maps"])}  # no number
        self.scene.copy("B", "back")
        self.scene.paint("back", "home")
        self.assertIn("back", self.Combine.members("kit"))
        self.assertEqual(self.Combine.owner(["back"]), "kit")
        with self._law():
            self.engine.restore("kit")
        np.testing.assert_allclose(self.scene.uvs("back"), before["B"][0], atol=1e-6)
        self.assertEqual(self.scene.worn("back"), ["matB", "matB"])

    def test_one_from_before_an_update_is_left_and_named(self):
        """The file it reads holds the newer layout."""
        self._combine(self._kit())
        read = dict(self.scene.materials["kit"]["maps"])
        self.scene.copy("B", "back")
        held = self.scene.objects.pop("back")
        self.engine.update("kit", rows=[{"kind": "mesh", "target": "A1", "scale": 0.5}])
        self.scene.objects["back"] = held
        self.scene.materials["home"] = {"maps": read}
        self.scene.paint("back", "home")
        packed = self.scene.uvs("back").copy()
        self.assertEqual(self.engine.skipped("kit"), [f"back {ptk.TextureCombineBase.UNSURE.format('home')}"])
        self.engine.restore("kit")
        np.testing.assert_array_equal(self.scene.uvs("back"), packed)
        self.assertEqual(self.scene.worn("back"), ["home", "home"])
        self.assertEqual(self.Combine.names(), ["kit"])

    def test_one_of_a_layout_the_scene_has_no_list_of_is_left_and_named(self):
        """Its picture is this set's, painted by another scene for its own layout."""
        self._combine(self._kit())
        self.scene.materials["kit"]["number"] = "another scene's.0"
        packed = self.scene.uvs("B").copy()
        self.assertEqual(self.Combine.owner(["A1"]), "kit")
        said = [f"{o} {ptk.TextureCombineBase.UNSURE.format('kit')}" for o in ("A1", "A2", "B")]
        self.assertEqual(self.engine.skipped("kit"), said)
        self.assertEqual(self.engine.restore("kit"), [])
        np.testing.assert_array_equal(self.scene.uvs("B"), packed)
        self.assertEqual(self.Combine.names(), ["kit"])

    def test_one_of_a_layout_that_is_recorded_no_more_is_left_and_named(self):
        """Home from a save older than the updates, which wrote beside the picture it shows."""
        materials = self.scene.materials
        self._combine(self._kit())
        self.scene.copy("B", "back")
        held, old = self.scene.objects.pop("back"), copy.deepcopy(materials["kit"])
        for _save_as in range(2):
            self.scene.files.clear()
            self.engine.update("kit")
        self.assertNotEqual(self.Combine.entry("kit")["pictures"][0]["maps"], old["maps"])
        self.scene.objects["back"], materials["home"] = held, old
        self.scene.paint("back", "home")
        look, said = self._look(), [f"back {ptk.TextureCombineBase.UNSURE.format('home')}"]
        self.assertEqual(self.engine.skipped("kit"), said)
        self.assertIn("back", self.Combine.members("kit"))
        for _again in range(3):
            self.assertEqual(self.engine.update("kit")["left"], said)
            self.assertEqual(len(self.scene.sets[0]["layouts"]), 1)  # none of them is its
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "A2", "B"])
        self._assert_look(look, ["back"])
        self.assertEqual((self.Combine.names(), self.engine.skipped("kit")), (["kit"], said))
        self.assertIn("home", materials)
        # Of a set the scene was told to forget it is none.
        self.Combine.forget("kit")
        self._combine(["A1", "B"])
        self.assertEqual(self.engine.skipped("kit"), [])

    def test_an_island_whose_source_is_gone_is_left(self):
        self._combine(self._kit())
        del self.scene.materials["matB"]
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "A2"])
        self.assertEqual(self.scene.worn("B"), ["kit", "kit"])
        gone = "B: 2 of its faces show matB, which is gone from the scene, or reads other maps now"
        self.assertEqual(self.engine.skipped("kit"), [gone])

    def test_a_source_is_the_material_that_shows_its_maps(self):
        """Whatever it is called: renamed, or another under its name (an import's)."""
        materials = self.scene.materials
        for act in (self.engine.restore, self.engine.update):
            self._combine(self._kit())
            materials["brick"] = materials.pop("matA")
            materials["matA"] = {"maps": dict(materials["matC"]["maps"])}
            with self._law():
                act("kit")
                if "kit" in self.Combine.names():
                    self.engine.restore("kit")
            self.assertEqual(self.scene.worn("A1"), ["brick"])
            self.assertEqual(self.Combine.names(), [])
            materials["matA"] = materials.pop("brick")

    def test_a_source_two_others_show_is_left(self):
        self._combine(self._kit())
        materials = self.scene.materials
        materials["one"] = materials.pop("matB")
        materials["two"] = {"maps": dict(materials["one"]["maps"])}
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "A2"])
        self.assertIn("show matB, which is gone", self.engine.skipped("kit")[0])

    def test_a_source_whose_files_moved_is_that_source_still(self):
        """A project moved: each map is a file of its name and size elsewhere."""
        self._combine(self._kit())
        maps = self.scene.materials["matB"]["maps"]
        maps["baseColor"] = shutil.move(maps["baseColor"], self.artifacts.dir_path()).replace("\\", "/")
        with self._law():
            self.engine.restore("kit")
        self.assertEqual(self.Combine.names(), [])

    def test_a_mesh_drawn_from_another_is_written_whatever_comes_first(self):
        """What is written to one runs on into it."""
        self._kit()
        self.scene.copy("B", "drawn")
        before = self._look()
        self.scene.follows = {"id-drawn": "id-B"}
        for order in (["B", "drawn"], ["drawn", "B"]):
            self._combine(order)
            np.testing.assert_allclose(self.scene.uvs("drawn"), self.scene.uvs("B"), atol=1e-6)
            self.engine.restore("kit")
            self._assert_look(before)

    def test_a_source_nothing_wears_is_kept_for_the_combines_that_need_it(self):
        self._kit()
        self.scene.drops = True
        self._combine(["A1"], name="one")
        self._combine(["A2", "B"], name="two")
        self.engine.restore("one")
        self.scene.paint("A1", "matC")
        self.scene.save()
        self.assertIn("matA", self.scene.materials)
        self.engine.restore("two")
        self.assertEqual(self.scene.fakes, set())


class TestUpdate(_Case):
    def test_an_update_keeps_the_settings_it_is_not_given(self):
        kit = self._kit()
        before = self._look()
        self._combine(kit, rotate=False)
        with self._law():
            self.engine.update("kit", supersample=1)
        settings = self.Combine.entry("kit")["settings"]
        self.assertEqual((settings["rotate"], settings["supersample"]), (False, 1))
        self.assertEqual(self.scene.undo[-1], "Update Combine: kit")
        with self.assertRaises(TypeError):
            self.engine.update("kit", mapsize=1)
        with self._law():
            self.engine.restore("kit")
        self._assert_look(before)

    def test_a_layout_nothing_shows_any_more_is_not_recorded(self):
        self._combine(self._kit())
        for _again in range(3):
            self.engine.update("kit")
            self.assertEqual(len(self.Combine.entry("kit")["layouts"]), 1)

    def test_updates_in_a_row_do_not_move_the_originals(self):
        kit = self._kit()
        before = self._look()
        self._combine(kit)
        for scale in (0.5, 2.0, 0.7, 1.0) * 2:
            self.engine.update("kit", rows=[{"kind": "mesh", "target": "B", "scale": scale}])
        self.engine.restore("kit")
        self._assert_look(before)

    def test_a_typed_scale_is_kept_by_the_piece_it_sized(self):
        kit = self._kit()
        rows = [
            {"kind": "mesh", "target": ["A1"], "scale": 0.5},
            {"kind": "faces", "target": ["B.f[1:1]"], "scale": 2.0},
        ]
        self._combine(kit, rows=rows)
        width = {name: np.ptp(self.scene.uvs(name)[:4, 0]) for name in kit}
        for old in kit:
            self.scene.objects[f"new_{old}"] = self.scene.objects.pop(old)
        self.scene.add("A1", [(0.1, 0.1, 0.1)], key="id-other")  # takes the name
        self.engine.update("kit")
        for name in kit:
            self.assertAlmostEqual(np.ptp(self.scene.uvs(f"new_{name}")[:4, 0]), width[name], 5)
        self.assertEqual([row["scale"] for row in self.Combine.entry("kit")["rows"]], [0.5, 2.0])
        inputs = self.engine.inputs_for("kit")
        self.engine.apply_rows(inputs, self.Combine.entry("kit")["rows"])
        self.assertEqual([shell.scale for shell in inputs.shells], [0.5, 0.5, 1.0, 2.0])

    def test_the_inputs_are_as_they_were_before(self):
        kit = self._kit()
        before = self.engine.gather(kit)
        self._combine(kit)
        inputs = self.engine.inputs_for("kit")
        self.assertEqual(inputs.transforms, kit)
        for now, was in zip(inputs.shells, before.shells):
            self.assertEqual((now.key, now.group), (was.key, was.group))
            np.testing.assert_allclose(now.uvs, was.uvs, atol=1e-6)
        self.assertEqual(self.engine.plan(inputs).groups.keys(), {"matA", "matB"})

    def test_what_an_update_leaves_keeps_the_layout_it_shows(self):
        kit = self._kit()
        before = self._look()
        self._combine(kit)
        self.scene.uvs("B")[:4] *= 0.7
        with self._law():
            result = self.engine.update("kit")
            self.assertEqual(result["left"], [f"B: 1 of its faces {CombineMap.NO_PIECE}"])
        self.assertEqual(self.scene.worn("B"), ["kit", "kit_1"])
        self.assertEqual(len(self.Combine.entry("kit")["layouts"]), 2)
        self.scene.uvs("B")[:4] /= 0.7
        with self._law():
            self.engine.restore("kit")
        self._assert_look(before)
        self.assertEqual(self.Combine.names(), [])

    def test_an_update_of_other_objects_puts_the_rest_back(self):
        self._kit()
        before = self._look()
        self._combine(["A1", "A2"])
        with self._law():
            self.engine.update("kit", objects=["A2", "B"])
        self._assert_look(before, ["A1"])
        self.assertEqual(self.Combine.members("kit"), ["A2", "B"])
        self.scene.run_error = RuntimeError("no disk")
        packed = self._look()
        with self.assertRaisesRegex(RuntimeError, "no disk"):
            self.engine.update("kit", objects=["A1"])
        self._assert_look(packed)
        self.scene.run_error = None
        self.engine.restore("kit")
        self._assert_look(before)

    def test_an_update_with_no_mesh_left_says_why_and_changes_nothing(self):
        self._combine(self._kit())
        sets = copy.deepcopy(self.scene.sets)
        for name in ("A1", "A2", "B"):
            self.scene.uvs(name)[:] *= 0.7
        for act in ("update", "inputs_for"):
            with self.assertRaisesRegex(ValueError, "kit: none of its meshes can be .*: A1: 1 of its faces lie"):
                getattr(self.engine, act)("kit")
        self.assertEqual(self.scene.sets, sets)


    def test_a_copy_of_the_combined_material_is_the_persons(self):
        """An edited one, worn or kept by: an update deletes neither, nor the map it reads."""
        self._combine(self._kit())
        for name in ("kit_edited", "kit_backup"):
            self.scene.materials[name] = copy.deepcopy(self.scene.materials["kit"])
        self.scene.paint("B", "kit_edited")
        backup, look = _digest(f"{self.dir}/kit_BaseColor.png"), self._look()
        said = ["B: wears kit_edited, a copy of its material"]
        for sizing in ("proportional", "density"):
            with self._law():
                result = self.engine.update("kit", sizing=sizing)
            self.assertLessEqual({"kit_edited", "kit_backup"}, set(self.scene.materials))
            self.assertEqual(_digest(f"{self.dir}/kit_BaseColor.png"), backup)
            self.assertEqual(result["left"], said)
            self._assert_look(look, ["B"])
            self.assertEqual(self.scene.worn("A1"), [result["material"]])
        # Given the set's own it is updated with it; as it is, it goes back like any other.
        with self.assertRaisesRegex(ValueError, "B: wears kit_edited, a copy of its material"):
            self.engine.update("kit", objects=["B"])
        with self._law():
            self.assertEqual(sorted(self.engine.restore("kit")), ["A1", "A2", "B"])

    def test_a_copy_is_the_persons_however_often_the_set_is_painted(self):
        """The only one that shows its layout, once an update has taken the place of the
        set's own; and whichever comes first by name."""
        self._combine(self._kit())
        self.scene.materials["a_copy"] = copy.deepcopy(self.scene.materials["kit"])
        self.scene.paint("B", "a_copy")
        look = self._look()
        for act in ("recombine", "update", "update", "recombine", "update"):
            with self.subTest(act), self._law():
                result = getattr(self.engine, act)("kit")
                self.assertIn("a_copy", self.scene.materials)
                self._assert_look(look, ["B"])
                if act == "update":
                    self.assertEqual(result["left"], ["B: wears a_copy, a copy of its material"])
        with self._law():
            self.assertEqual(sorted(self.engine.restore("kit")), ["A1", "A2", "B"])

    def test_a_persons_material_that_reads_the_picture_leaves_the_set(self):
        self._combine(self._kit())
        materials = self.scene.materials
        atlas = materials["kit"]["maps"]["baseColor"]
        materials["home"] = {"maps": {"baseColor": atlas}}  # brought home by a file, unnumbered
        rough = materials["matC"]["maps"]["baseColor"]
        materials["mine"] = {"maps": {"baseColor": atlas, "roughness": rough}}
        self.scene.paint("A2", "home")
        self.scene.paint("B", "mine")
        self.assertEqual(self.Combine.members("kit"), ["A1", "A2"])
        look = self._look()
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "A2"])
        self._assert_look(look, ["B"])

    def test_the_combined_material_renamed_is_replaced_still(self):
        self._combine(self._kit())
        self.scene.materials["hero"] = self.scene.materials.pop("kit")
        for mesh in self.scene.meshes.values():
            mesh["materials"] = ["hero" if m == "kit" else m for m in mesh["materials"]]
        self.engine.update("kit")
        self.assertNotIn("hero", self.scene.runs[-1][1]["keep"])


class TestRecombine(_Case):
    def _revise(self, material="matA"):
        path = self.scene.materials[material]["maps"]["baseColor"]
        Image.fromarray(255 - np.asarray(Image.open(path))).save(path)
        os.utime(path, (1, 1))
        return path

    def test_a_revised_source_is_painted_again_and_no_mesh_touched(self):
        kit = self._kit()
        self._combine(kit)
        packed, writes = self._look(), self.scene.log.count("write")
        self.assertEqual(self.Combine.stale("kit"), [])
        path = self._revise()
        self.assertEqual(self.Combine.stale("kit"), [path])
        result = self.engine.recombine("kit")
        self.assertEqual((result["material"], result["meshes"]), ("kit", 3))
        self._assert_look(packed)
        self.assertEqual(self.scene.log.count("write"), writes)
        self.assertEqual(self.Combine.stale("kit"), [])
        with self._law():
            self.engine.restore("kit")

    def test_a_file_the_scene_did_not_write_is_left_and_a_new_one_shown(self):
        self._combine(self._kit())
        with open(f"{self.dir}/kit_BaseColor.png", "ab") as f:
            f.write(b"another scene's")
        result = self.engine.recombine("kit")
        self.assertEqual(result["maps"], {"baseColor": f"{self.dir}/kit_1_BaseColor.png"})
        self.assertEqual(self.scene.materials["kit"]["maps"], result["maps"])

    def test_each_layout_still_shown_is_painted_again(self):
        self._combine(self._kit())
        self.scene.uvs("B")[:4] *= 0.7
        self.engine.update("kit")
        self._revise("matB")
        self.assertEqual(set(self.engine.recombine("kit")["results"]), {"kit", "kit_1"})
        self.scene.uvs("B")[:4] /= 0.7
        with self._law():
            self.engine.restore("kit")

    def test_a_source_whose_map_is_gone_keeps_its_part_of_the_picture(self):
        self._combine(self._kit())
        path = self.scene.materials["matB"]["maps"]["baseColor"]
        os.remove(path)
        with self._law():
            for _again in range(3):
                said = self.engine.recombine("kit")["left"]
                self.assertEqual(said, [f"matB reads {os.path.basename(path)}, not on disk"])
        self.assertEqual(self.Combine.stale("kit"), [path])
        # What is there still is painted as it is now, up to the other's.
        before = self.scene.shows()
        self._revise()
        self.engine.recombine("kit")
        for (name, face), looks in self.scene.shows().items():
            off = max(np.abs(now - was).max() for now, was in zip(looks, before[name, face]))
            (self.assertLess if name == "B" else self.assertGreater)(off, 24, name)

    def test_a_name_another_material_took_is_not_painted_from(self):
        self._combine(self._kit())
        materials = self.scene.materials
        materials["brick"], materials["matA"] = materials["matA"], {"maps": dict(materials["matC"]["maps"])}
        with self._law():
            self.engine.recombine("kit")
        del materials["brick"]
        with self._law():
            self.engine.recombine("kit")

    def test_a_source_given_another_file_is_painted_from_it(self):
        """What the material of its name reads now, where nothing reads what it read."""
        kit, materials = self._kit(), self.scene.materials
        before, newer = self._look(), materials["matC"]["maps"]["baseColor"]
        self.scene.drops = True
        self._combine(kit)
        materials["matA"]["maps"] = {"baseColor": newer}
        self.assertEqual(self.Combine.stale("kit"), [newer])
        with self._law():
            self.engine.restore("kit")  # B: the others show the older file
        self.assertEqual(self.scene.worn("A1"), ["kit"])
        self.scene.save()  # it is kept for them still
        with mock.patch.object(self.engine.logger, "warning") as said:
            self.engine.recombine("kit")
        self.assertIn("matA reads other maps than it was combined from", said.call_args_list[0][0][0])
        self.assertEqual(self.Combine.stale("kit"), [])
        look = self.scene.shows()["A1", 0][0]
        with self._law():
            self.engine.restore("kit")
        self._assert_look(before)
        self.assertLess(np.abs(self.scene.shows()["A1", 0][0] - look).max(), 24)

    def test_it_says_whether_a_source_changed_or_its_name_was_taken(self):
        kit, materials = self._kit(), self.scene.materials
        other = dict(materials["matC"]["maps"])
        read = os.path.basename(other["baseColor"])

        def given(maps):
            materials["matA"]["maps"] = maps

        def copied():
            materials["copy"] = {"maps": materials["matA"]["maps"]}
            given(other)

        def taken():
            materials["matA"] = {"maps": other}

        def renamed():
            materials["brick"] = materials["matA"]
            taken()

        changed = "matA reads other maps than it was combined from: painted from"
        another = "matA is another material, which took the name of the one combined: painted from"
        for act, said in (
            (lambda: given(other), f"{changed} {read}"),
            (lambda: given({}), f"{changed} no map"),
            (copied, f"{changed} copy"),
            (taken, f"{another} {read}"),
            (renamed, f"{another} brick"),
        ):
            with self.subTest(said):
                was = {name: dict(held) for name, held in materials.items()}
                self._combine(kit)
                act()
                with mock.patch.object(self.engine.logger, "warning") as warned:
                    self.engine.recombine("kit")
                self.assertEqual([call.args[0] for call in warned.call_args_list], [f"{said}."])
                self.engine.restore("kit")
                self.assertEqual(self.Combine.names(), [])
                materials.clear()
                materials.update(was)
                for name in ("A1", "A2"):
                    self.scene.paint(name, "matA")

    def test_a_material_that_took_a_sources_name_is_kept_once_it_is_painted_from(self):
        """What the set kept alive before is gone."""
        self.scene.drops = True
        self._combine(self._kit())
        del self.scene.materials["matA"]
        self.scene.fakes.discard("matA")
        self.scene.materials["matA"] = {"maps": dict(self.scene.materials["matC"]["maps"])}
        self.engine.recombine("kit")
        self.scene.save()
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1", "A2", "B"])

    def test_a_combine_nothing_shows_is_refused(self):
        self._combine(self._kit())
        self.scene.objects.clear()
        with self.assertRaisesRegex(ValueError, "kit: none of its meshes can be re-combined: nothing shows it"):
            self.engine.recombine("kit")


class TestRecord(_Case):
    def test_a_combine_the_scene_has_not_is_refused_by_its_name(self):
        self.assertEqual(self.engine.logger.level, 40)  # as asked: ERROR
        self.assertEqual(self.engine.skipped("kit"), [])
        self.assertEqual(self.engine.members("kit"), [])
        for act in ("restore", "recombine", "update", "inputs_for"):
            with self.assertRaisesRegex(ValueError, "^no combine named 'kit' in this scene$"):
                getattr(self.engine, act)("kit")

    def test_an_entry_of_a_later_schema_is_kept_and_never_read(self):
        later = {"schema": self.Combine.SCHEMA + 1, "name": "later", "id": "x", "new": 1}
        self.scene.sets = [later]
        self._combine(self._kit())
        self.assertEqual(self.Combine.names(), ["kit"])
        with self.assertRaisesRegex(ValueError, "a combine named 'later' exists"):
            self._combine(["A1"], name="later")
        self.engine.restore("kit")
        self.assertEqual(self.scene.sets, [later])

    def test_two_scenes_sets_of_one_name_are_both_kept(self):
        kit = self._kit()
        self._combine(kit)
        brought = copy.deepcopy(self.scene.sets[0])
        brought["id"], brought["layouts"][0]["number"] = "x", "their"
        self.scene.materials["kit1"] = {**self.scene.materials["kit"], "number": "their.0"}
        self.scene.copy("B", "theirs")
        self.scene.paint("theirs", "kit1")
        self.scene.sets.insert(0, brought)
        self.assertEqual(set(self.Combine.names()), {"kit", "kit 2"})
        self.assertEqual(self.Combine.members("kit 2"), ["theirs"])
        self.engine.restore("kit 2")
        self.assertEqual(self.scene.worn("theirs"), ["matB", "matB"])
        self.assertEqual(self.Combine.members("kit"), kit)


class TestTheLaw(_Case):
    """Edits, updates and revisions at random: after each restore every face shows what it
    did, and what is as the combine left it is as it was before."""

    def _edit(self, rng):
        scene = self.scene
        name = rng.choice(sorted(scene.objects))
        edit = rng.choice("copy rename join part unwrap tile paint share look delete".split())
        self.serial += 1
        if edit == "copy":
            scene.copy(name, f"copy{self.serial}")
        elif edit == "rename":
            scene.objects[f"new{self.serial}"] = scene.objects.pop(name)
            if name in scene.own:
                scene.own[f"new{self.serial}"] = scene.own.pop(name)
        elif edit == "join" and not scene.own and len(scene.objects) > 1:
            other = rng.choice(sorted(set(scene.objects) - {name}))
            if scene.objects[other] != scene.objects[name] and len(scene.sharing(name)) == 1:
                scene.join(name, other)
        elif edit == "part" and not scene.own and len(scene.mesh(name)["polygons"]) > 1:
            scene.polygons(name, scene.mesh(name)["polygons"][1:], scene.worn(name)[1:])
        elif edit in ("unwrap", "tile"):
            mesh = scene.mesh(name)
            on = mesh["shell_ids"] == rng.randrange(mesh["shell_ids"].max() + 1)
            mesh["uvs"][on] = mesh["uvs"][on] * 0.8 + 0.05 if edit == "unwrap" else mesh["uvs"][on] + (1, -2)
        elif edit == "paint":
            scene.paint(name, rng.choice(["matA", "matB", "matC", ""]), rng.randrange(len(scene.worn(name))))
        elif edit == "share":
            scene.objects[f"twin{self.serial}"] = scene.objects[name]
        elif edit == "look" and len(scene.sharing(name)) > 1:
            held = [*scene.materials, ""]
            scene.wear(name, *(rng.choice([m, m, rng.choice(held)]) for m in scene.worn(name)))
        elif edit == "delete" and len(scene.objects) > 3:
            del scene.objects[name]
            scene.own.pop(name, None)

    def test_whatever_is_done_no_restore_changes_what_a_face_shows(self):
        for seed in range(6):
            with self.subTest(seed=seed):
                self.setUp()
                rng, self.serial = random.Random(seed), 0
                self._kit()
                self.scene.add("C", [(0.3, 0.3, 0.4), (0.1, 0.7, 0.2)], ["matC", "matA"])
                self.scene.add("D", [(-0.2, 0.4, 0.4)], "matB")
                self._combine(["A1", "A2", "B", "C", "D"])
                for _step in range(6):
                    for _each in range(2):
                        self._edit(rng)
                    act = rng.choice(["update", "recombine", "restore", "none"])
                    with self._law():
                        if act == "update" and self.Combine.names():
                            with contextlib.suppress(ValueError):
                                self.engine.update("kit")
                        elif act == "recombine" and self.Combine.names():
                            with contextlib.suppress(ValueError):
                                self.engine.recombine("kit")
                        elif act == "restore" and self.Combine.names():
                            self.engine.restore("kit", forget=False)
                if self.Combine.names():
                    with self._law():
                        self.engine.restore("kit")


class _Lightmaps:
    """A host's lightmap records double: *read* is ``{object: map name}``."""

    def __init__(self, folder, read, claims=None):
        self.folder, self.read = folder, read
        self.held = claims
        self.pending = ptk.PendingFiles()
        self.uvs, self.images, self.crops = {}, {}, {}
        self.packs, self.commits, self.superseded = [], [], []
        self.others = set()

    def lightmap_info(self, obj):
        name = self.read.get(obj)
        if not name:
            return {}
        path = f"{self.folder}/{name}"
        return {
            "map": name,
            "path": path if os.path.isfile(path) else None,
            "scaleOffset": [0.5, 0.5, 0.5, 0.0],
            "intensity": 2.0,
        }

    def claims(self):
        held = {}
        for obj, name in {**self.read, **(self.held or {})}.items():
            held.setdefault(name.lower(), set()).add(obj)
        return held

    def strangers(self, folder, stem, ext, claims):
        return self.others

    @contextlib.contextmanager
    def superseding(self, objects):
        self.superseded.append(objects)
        yield

    def commit(self, maps, **options):
        self.commits.append((maps, options))


class TestLightmaps(_Case):
    def _lightmaps(self, read, on_disk=(), claims=None):
        for name in on_disk:
            with open(f"{self.dir}/{name}", "wb") as f:
                f.write(name.encode())
        self.scene.lightmaps = _Lightmaps(self.dir, read, claims)
        return self.scene.lightmaps

    def test_objects_with_none_are_listed(self):
        self._lightmaps({})
        self.assertEqual(
            self.engine.consolidate_lightmaps(["a", "b"], "kit"),
            {"how": None, "map": None, "objects": [], "unbaked": ["a", "b"]},
        )

    def test_an_atlas_of_their_own_takes_the_combines_name(self):
        maps = self._lightmaps({"a": "Old.exr", "b": "Old.exr"}, ["Old.exr"])
        result = self.engine.consolidate_lightmaps(["a", "b", "c"], "kit")
        self.assertEqual(result["how"], "renamed")
        self.assertEqual(result["map"], "kit_Lightmap.exr")
        self.assertEqual(result["unbaked"], ["c"])
        written, options = maps.commits[0]
        self.assertEqual(set(written), {"a", "b"})
        self.assertEqual(options["intensity"], 2.0)
        self.assertEqual(options["scale_offsets"]["a"], [0.5, 0.5, 0.5, 0.0])
        self.assertTrue(maps.pending.holds(written["a"]))  # home at the save
        self.assertTrue(os.path.isfile(written["a"]))
        self.assertTrue(os.path.isfile(f"{self.dir}/Old.exr"))
        self.assertEqual(maps.superseded, [["a", "b"]])

    def test_an_atlas_already_named_so_is_kept(self):
        maps = self._lightmaps({"a": "KIT_lightmap.exr"}, ["KIT_lightmap.exr"])
        self.assertEqual(self.engine.consolidate_lightmaps(["a"], "kit")["how"], "kept")
        self.assertEqual(maps.commits, [])

    def test_a_name_another_object_reads_is_stepped_past(self):
        self._lightmaps(
            {"a": "Old.exr"}, ["Old.exr", "kit_Lightmap.exr"], {"z": "kit_Lightmap.exr"}
        )
        self.assertEqual(
            self.engine.consolidate_lightmaps(["a"], "kit")["map"], "kit_Lightmap_1.exr"
        )

    def test_another_scenes_file_of_the_name_is_stepped_past(self):
        """No claim here names it: the folder's record does."""
        maps = self._lightmaps({"a": "Old.exr"}, ["Old.exr", "kit_Lightmap.exr"])
        maps.others = {f"{self.dir}/kit_Lightmap.exr"}
        self.assertEqual(
            self.engine.consolidate_lightmaps(["a"], "kit")["map"], "kit_Lightmap_1.exr"
        )

    def test_a_shared_atlas_is_cut_and_packed_again(self):
        maps = self._lightmaps({"a": "Room.exr"}, ["Room.exr"], {"z": "Room.exr"})
        image = np.arange(16 * 16, dtype=np.float32).reshape(16, 16, 1)
        maps.images["Room.exr"] = image
        maps.uvs["a"] = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=float)
        result = self.engine.consolidate_lightmaps(["a"], "kit")
        self.assertEqual((result["how"], result["map"]), ("repacked", ["kit_Lightmap.exr"]))
        crops, regions, folder, _size = maps.packs[0]
        self.assertTrue(maps.pending.holds(folder))
        # U 0.5-1, V 0-0.5 of 16 px, 2 px of gutter where the atlas has it.
        np.testing.assert_array_equal(maps.crops[crops["a"]], image[6:16, 6:16])
        np.testing.assert_allclose(regions["a"], (-0.25, 0.0, 1.0, 1.25))
        self.assertEqual(maps.commits[0][1], {"a": [1, 1, 0, 0]})

    def test_a_map_gone_from_disk_or_with_no_cell_is_left(self):
        self._lightmaps({"a": "Old.exr"})
        self.assertIsNone(self.engine.consolidate_lightmaps(["a"], "kit")["how"])
        maps = self._lightmaps({"a": "One.exr", "b": "Two.exr"}, ["One.exr", "Two.exr"])
        maps.images["One.exr"] = np.zeros((4, 4, 1), np.float32)  # but no UVs to cut by
        result = self.engine.consolidate_lightmaps(["a", "b"], "kit")
        self.assertEqual((result["how"], maps.packs, maps.commits), (None, [], []))


if __name__ == "__main__":
    unittest.main()

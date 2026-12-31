# !/usr/bin/python
# coding=utf-8
"""A bake another app makes, on the host's side of it: ``MapBakeTool``, over a bridge that
writes real files and a scene that is a few names. What each app answers for its scene is
tested in its own package."""

import json
import logging
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from pythontk import HandoffBridge, HandoffRequest, ImgUtils, ScriptTool, ScriptTools
from pythontk.core_utils.engines.textures.map_bake import MapBakeHost, MapBakeTool, PureMapBakeHost


class _Scene(PureMapBakeHost):
    """A scene of ``{mesh: (its material, its parents' names)}``, *sources* named by it."""

    KEEP = "copy them into the project"

    def __init__(self, meshes, sources=(), folder=""):
        self.held = meshes
        self.sources = list(sources)
        self.folder = folder
        self.reach = {}
        self.dressed = []
        self.revealed = []

    def split(self, objects, params, log):
        return [name for name in objects if name not in self.sources], list(self.sources)

    @contextmanager
    def exporting(self, sources):
        self.revealed = list(sources)
        yield
        self.revealed = []

    def meshes(self, objects):
        return [(name, [name, *self.held[name][1]]) for name in objects]

    def worn(self, objects):
        out = {}
        for name in objects:
            out.setdefault(self.held[name][0], []).append(name)
        return out

    def standoffs(self, sources, targets):
        return {name: self.reach.get(name, 0.5) for name in sources}, 2.0

    def texture_dir(self):
        return self.folder

    def wearers(self, names):
        return [name for name in names if name in self.held]

    def dress(self, material, name, maps, wearers, packing, log):
        self.dressed.append((material, name, [os.path.basename(path) for path in maps], wearers, packing))
        return None if material == "Broken" else name


class _Bridge(HandoffBridge):
    """A bridge whose files hold what it was handed to write."""

    TOOLS = {}
    payload_prefix = "ptk_map_bake_test"

    def model_payload(self, objects, request):
        return self._model_payload(request, "scene", lambda path: self._export_model(path, objects, request))

    def _export_model(self, path, objects, request):
        if "Unwritable" in objects:
            raise RuntimeError("the plug-in is not loaded")
        scene = self.TOOLS["bake"].HOST
        Path(path).write_text(json.dumps([list(objects), scene.revealed]), encoding="utf-8")

    def material_manifest(self, objects):
        self.described = list(objects)
        return {"materials": {}}

    def write_manifest(self, payload, manifest):
        return self._add_sidecar(payload, "manifest", ".materials.json", "Manifest", manifest)


class MapBakeCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="ptk_map_bake_")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.out = os.path.join(self.root, "out")
        self.said = []

    def tool(self, scene):
        """The tool of a bridge over *scene*, what it says kept in ``said``."""

        class Bake(MapBakeTool):
            HOST = scene
            APP = "the baking app"

        bridge = type("Bridge", (_Bridge,), {"TOOLS": {"bake": Bake}})()
        bridge.logger.setLevel("INFO")
        heard = logging.Handler(level=logging.INFO)
        heard.emit = lambda record: self.said.append(f"{record.levelname}: {record.getMessage()}")
        bridge.logger.addHandler(heard)
        self.addCleanup(bridge.logger.removeHandler, heard)
        return ScriptTools.made(bridge.TOOLS, "bake", bridge)

    def request(self, **params):
        return HandoffRequest(template="bake", params=params, extras={"output_dir": self.out, "output_name": "hero"})

    def written(self, name):
        return json.loads(Path(self.out, name).read_text(encoding="utf-8"))

    def warned(self):
        return [line for line in self.said if not line.startswith("INFO")]


class ProduceTest(MapBakeCase):
    """What a bake is sent."""

    def test_the_sources_go_in_a_file_of_their_own(self):
        scene = _Scene({"low": ("M_BAKED", []), "high": ("M", [])}, sources=["high"], folder="C:/project/baked")
        tool, request = self.tool(scene), self.request(AUTO_CAGE=True)
        payload = tool.produce(["low", "high"], request)

        self.assertIsInstance(tool, ScriptTool)
        self.assertEqual(sorted(os.listdir(self.out)), ["hero.fbx", "hero.materials.json", "hero_source.fbx"])
        self.assertEqual(self.written("hero.fbx"), [["low"], []])
        # Written while the scene shows them, and put back after.
        self.assertEqual(self.written("hero_source.fbx"), [["high"], ["high"]])
        self.assertEqual(scene.revealed, [])
        self.assertEqual(
            payload.extras,
            {
                "source_model": os.path.join(self.out, "hero_source.fbx"),
                "manifest": os.path.join(self.out, "hero.materials.json"),
            },
        )
        self.assertEqual(tool.bridge.described, ["low", "high"])
        self.assertEqual(request.get("bake_assignments"), {"M_BAKED": ["low"]})
        self.assertEqual(request.get("texture_set_aliases"), {"M_BAKED": "M"})
        self.assertEqual(request.get("texture_dir"), "C:/project/baked")
        self.assertEqual(request.params["CAGE_STANDOFFS"], {"high": 0.5})
        self.assertEqual(request.params["CAGE_HOST_DIAGONAL"], 2.0)

    def test_a_scene_that_names_no_source_tells_them_apart_by_name(self):
        scene = _Scene({"a_low": ("M", []), "b": ("S", ["parts_high"]), "c": ("M", [])})
        request = self.request(HIGH_SUFFIX="_high", LOW_SUFFIX="_low", AUTO_CAGE=True)
        payload = self.tool(scene).produce(["a_low", "b", "c"], request)
        self.assertEqual(self.written("hero.bake_pairs.json"), {"a_low": "target", "b": "source"})
        self.assertEqual(payload.extras["pairs"], os.path.join(self.out, "hero.bake_pairs.json"))
        self.assertNotIn("source_model", payload.extras)
        # The cage is measured for the pairs it is used on.
        self.assertEqual(request.params["CAGE_STANDOFFS"], {"b": 0.5})

    def test_no_pairs_are_no_file(self):
        payload = self.tool(_Scene({"a": ("M", [])})).produce(["a"], self.request(HIGH_SUFFIX="_high"))
        self.assertEqual(sorted(os.listdir(self.out)), ["hero.fbx", "hero.materials.json"])
        self.assertNotIn("pairs", payload.extras)

    def test_a_folder_the_caller_names_is_kept_and_a_typed_cage_is_not_measured(self):
        scene = _Scene({"low": ("M", []), "high": ("S", [])}, sources=["high"], folder="C:/project/baked")
        request = self.request()
        request.extras["texture_dir"] = "C:/mine"
        self.tool(scene).produce(["low"], request)
        self.assertEqual(request.get("texture_dir"), "C:/mine")
        self.assertNotIn("CAGE_STANDOFFS", request.params)

    def test_sources_alone_are_refused_before_anything_is_written(self):
        scene = _Scene({"high": ("S", [])}, sources=["high"])
        self.assertIsNone(self.tool(scene).produce(["high"], self.request()))
        self.assertEqual(len(self.warned()), 1, self.said)
        self.assertIn("there is no bake target", self.warned()[0])
        self.assertFalse(os.path.exists(self.out))

    def test_a_file_that_will_not_write_stops_the_send(self):
        for objects, sources, what in (
            (["Unwritable"], [], "FBX export failed"),
            (["low"], ["Unwritable"], "Bake source export failed"),
        ):
            with self.subTest(what):
                self.said.clear()
                scene = _Scene({name: ("M", []) for name in ("low", "Unwritable")}, sources=sources)
                self.assertIsNone(self.tool(scene).produce(objects, self.request()))
                self.assertEqual(self.warned(), [f"ERROR: {what}: the plug-in is not loaded"])


class SplitPackedTest(MapBakeCase):
    """A slot that reads a packed map is pointed at the part it means."""

    def _packed(self, name):
        path = os.path.join(self.root, name)
        ImgUtils.save_image(ImgUtils.create_image("RGB", (8, 8), (255, 200, 0)), path)
        return path

    def _split(self, materials):
        manifest = {"materials": materials}
        parts = os.path.join(self.root, "parts")
        os.makedirs(parts, exist_ok=True)
        return self.tool(_Scene({}))._split_packed(manifest, parts), manifest["materials"]

    def test_a_set_named_for_a_lobe_finds_its_roughness(self):
        """``Hero_Coat_ORM`` splits into ``Hero_Coat_Roughness``: read alone a coat
        roughness, read beside its AO and metallic the set's own."""
        packing, materials = self._split({"MAT_Coat": {"roughness": self._packed("Hero_Coat_ORM.png")}})
        self.assertEqual(packing, {"MAT_Coat": "ORM"})
        self.assertEqual(os.path.basename(materials["MAT_Coat"]["roughness"]), "Hero_Coat_Roughness.png")
        self.assertNotIn("\\", materials["MAT_Coat"]["roughness"])

    def test_every_slot_of_every_material_shares_the_one_split(self):
        packed = self._packed("Hero_ORM.png")
        color = self._packed("Hero_Base_Color.png")
        packing, materials = self._split(
            {"A": {"roughness": packed, "metallic": packed, "baseColor": color}, "B": {"ambientOcclusion": packed}}
        )
        self.assertEqual(packing, {"A": "ORM", "B": "ORM"})
        self.assertEqual(
            [os.path.basename(path) for path in (*materials["A"].values(), *materials["B"].values())],
            ["Hero_Roughness.png", "Hero_Metallic.png", "Hero_Base_Color.png", "Hero_AO.png"],
        )
        self.assertIn("3 material slot(s) now point at single-channel components.", self.said[-1])

    def test_two_packed_maps_of_one_name_keep_a_part_each(self):
        """Two folders' ``wood_ORM.png``: neither material may read the other's roughness."""
        rough = {"A": 10, "B": 200}
        given = {}
        for material, value in rough.items():
            folder = os.path.join(self.root, material)
            os.makedirs(folder)
            given[material] = {"roughness": os.path.join(folder, "wood_ORM.png")}
            ImgUtils.save_image(ImgUtils.create_image("RGB", (8, 8), (255, value, 0)), given[material]["roughness"])
        _packing, materials = self._split(given)
        read = {name: ImgUtils.load_image(slots["roughness"]).convert("L").getpixel((0, 0)) for name, slots in materials.items()}
        self.assertEqual(read, rough)

    def test_a_packed_map_that_will_not_split_stays_in_its_slot(self):
        path = os.path.join(self.root, "Lost_ORM.png")
        packing, materials = self._split({"A": {"roughness": path}})
        self.assertEqual((packing, materials["A"]["roughness"]), ({"A": "ORM"}, path))
        self.assertEqual(len(self.warned()), 1, self.said)
        self.assertIn("Lost_ORM.png", self.warned()[0])


class CageTest(MapBakeCase):
    """What the auto cage is told, and what a person is told of it."""

    def _cage(self, scene, sources=("high",), targets=("low",)):
        return self.tool(scene)._cage(list(sources), list(targets))

    def test_the_furthest_source_is_named(self):
        scene = _Scene({})
        scene.reach = {"high": 0.25, "far": 1.5}
        self.assertEqual(
            self._cage(scene, ["high", "far"]),
            {"CAGE_STANDOFFS": {"high": 0.25, "far": 1.5}, "CAGE_HOST_DIAGONAL": 2.0},
        )
        self.assertEqual(
            self.said,
            ["INFO: Cage measured over 2 source mesh(es): the furthest stands 1.5 off the bake target (far)."],
        )

    def test_the_same_surface_twice_is_warned_of(self):
        scene = _Scene({})
        scene.reach = {"high": 1e-5}
        self._cage(scene)
        self.assertIn("COINCIDENT", self.warned()[0])
        self.assertIn(scene.REMAP, self.warned()[0])

    def test_nothing_to_measure_is_nothing_said(self):
        self.assertEqual(self._cage(_Scene({}), sources=()), {})
        self.assertEqual(self._cage(PureMapBakeHost()), {})
        self.assertEqual(self.said, [])

    def test_a_scene_that_cannot_be_measured_leaves_it_to_the_app(self):
        scene = _Scene({})
        scene.standoffs = lambda sources, targets: 1 / 0
        self.assertEqual(self._cage(scene), {})
        self.assertIn("the baking app will estimate", self.warned()[0])


class LandTest(MapBakeCase):
    """What becomes of the maps that come back."""

    def _land(self, scene, outputs, worn, params=None, **extras):
        request = HandoffRequest(
            template="bake", params=params or {}, extras={"output_name": "hero", "bake_assignments": worn, **extras}
        )
        result = {"outputs": outputs, "texture_dir": extras.get("texture_dir", "")}
        return self.tool(scene).land(result, [], None, request)

    def test_each_set_is_a_material_on_the_meshes_that_wore_its_source(self):
        scene = _Scene({"a": ("M", []), "b": ("N_BAKED", [])})
        result = self._land(
            scene,
            [r"C:\project\baked\M_Base_Color.png", r"C:\project\baked\N_Base_Color.png"],
            {"M": ["a", "gone"], "N_BAKED": ["b"]},
            texture_set_aliases={"N_BAKED": "N"},
            # The one was recorded by the name it had before it was baked.
            source_packing={"M": "ORM", "N": "MSAO"},
        )
        self.assertEqual(result["materials"], {"M": "M_BAKED", "N_BAKED": "N_BAKED"})
        self.assertEqual(
            scene.dressed,
            [
                ("M", "M_BAKED", ["M_Base_Color.png"], ["a"], {"orm_map": True}),
                ("N_BAKED", "N_BAKED", ["N_Base_Color.png"], ["b"], {"mask_map": True}),
            ],
        )

    def test_a_set_of_no_recorded_layout_takes_the_commonest(self):
        scene = _Scene({"a": ("New", [])})
        self._land(scene, ["New_AO.png"], {"New": ["a"]}, source_packing={"A": "ORM", "B": "MSAO", "C": "MSAO"})
        self.assertEqual(scene.dressed[0][-1], {"mask_map": True})

    def test_layouts_as_common_as_each_other_are_settled_alike_in_any_order(self):
        for packing in ({"A": "ORM", "B": "MSAO"}, {"B": "MSAO", "A": "ORM"}):
            with self.subTest(packing=packing):
                scene = _Scene({"a": ("New", [])})
                self._land(scene, ["New_AO.png"], {"New": ["a"]}, source_packing=packing)
                self.assertEqual(scene.dressed[0][-1], {"mask_map": True})

    def test_turned_off_or_brought_nothing_the_scene_stays_as_it_was(self):
        scene = _Scene({"a": ("M", [])})
        self.assertNotIn("materials", self._land(scene, ["M_AO.png"], {"M": ["a"]}, {"ASSIGN_MATERIAL": False}))
        self.assertNotIn("materials", self._land(scene, [], {"M": ["a"]}))
        self.assertEqual((scene.dressed, self.said), ([], []))

    def test_a_map_still_in_the_scratch_is_wired_and_said(self):
        """One whose copy could not be verified is wired from where it is, a folder a later
        bake sweeps."""
        landed, scratch = os.path.join(self.root, "baked"), os.path.join(self.root, "scratch")
        scene = _Scene({"a": ("M", [])})
        maps = [os.path.join(landed, "M_Base_Color.png"), os.path.join(scratch, "M_Normal.png")]
        self._land(scene, maps, {"M": ["a"]}, texture_dir=landed)
        self.assertEqual(scene.dressed[0][2], ["M_Base_Color.png", "M_Normal.png"])
        self.assertEqual(len(self.warned()), 1, self.said)
        self.assertIn("1 map(s) are being wired from the bake scratch folder", self.warned()[0])
        self.assertIn("M_Normal.png", self.warned()[0])
        self.assertNotIn("M_Base_Color.png", self.warned()[0])
        self.assertIn(scene.KEEP, self.warned()[0])

        self.said.clear()
        self._land(scene, maps[:1], {"M": ["a"]}, texture_dir=landed)
        self.assertEqual(self.warned(), [])

    def test_the_maps_are_handed_on_with_one_slash(self):
        scene = _Scene({"a": ("M", [])})
        scene.dress = lambda material, name, maps, *_: scene.dressed.extend(maps)
        self._land(scene, [r"C:\project\M_Normal.png"], {"M": ["a"]})
        self.assertEqual(scene.dressed, ["C:/project/M_Normal.png"])

    def test_a_set_that_cannot_be_worn_leaves_the_rest_to_land(self):
        scene = _Scene({"a": ("Broken", []), "b": ("M", [])})
        result = self._land(
            scene,
            ["Broken_AO.png", "Lost_AO.png", "M_AO.png"],
            {"Broken": ["a"], "Lost": ["gone"], "M": ["b"]},
        )
        self.assertEqual(result["materials"], {"M": "M_BAKED"})
        self.assertEqual(
            self.warned(),
            ["WARNING: Baked set 'Lost': no surviving target meshes; maps left on disk unassigned."],
        )

    def test_a_scene_that_fails_leaves_the_result(self):
        scene = _Scene({"a": ("M", [])})
        scene.dress = lambda *args: 1 / 0
        result = self._land(scene, ["M_AO.png"], {"M": ["a"]})
        self.assertEqual(result["outputs"], ["M_AO.png"])
        self.assertIn("Baked-material assignment failed", self.warned()[0])
        self.assertIn("ZeroDivisionError", self.warned()[0])

    def test_maps_of_no_known_material_are_said(self):
        self.assertNotIn("materials", self._land(_Scene({}), ["X_AO.png"], {"M": ["a"], "N": ["b"]}))
        self.assertIn("X_AO.png", self.warned()[0])
        self.assertIn("skipping material assignment", self.warned()[1])


class NamesTest(unittest.TestCase):
    """The names a re-bake finds again."""

    def test_a_material_keeps_one_suffix_however_often_it_is_baked(self):
        for name in ("Turrets", "Turrets_BAKED", "Turrets_BAKED_BAKED"):
            with self.subTest(name):
                self.assertEqual(MapBakeTool.source_material_name(name), "Turrets")
                self.assertEqual(MapBakeTool.baked_material_name(name), "Turrets_BAKED")
        self.assertEqual(MapBakeTool.baked_material_name("ns:standardSurface1"), "ns_standardSurface1_BAKED")

    def test_only_a_renamed_material_has_an_alias(self):
        self.assertEqual(MapBakeTool.texture_set_aliases(["Wires", "Turrets_BAKED"]), {"Turrets_BAKED": "Turrets"})

    def test_two_sets_never_share_a_file_name(self):
        """A bake of some of the meshes leaves ``M`` and ``M_BAKED`` on the targets."""
        said = []

        def log(message, *args):
            said.append(message % args)

        self.assertEqual(MapBakeTool.texture_set_aliases(["Metal", "Metal_BAKED"], log=log), {})
        self.assertIn("'Metal_BAKED' would file under 'Metal', already taken", said[0])
        self.assertEqual(MapBakeTool.texture_set_aliases(["X_BAKED", "X_BAKED_BAKED"]), {"X_BAKED": "X"})

    def test_the_files_of_each_material(self):
        grouped = MapBakeTool._grouped
        with self.subTest("the longest name wins"):
            files = ["bake_mat_AO.png", "bake_mat_metal_AO.png"]
            self.assertEqual(grouped(files, ["mat", "mat_metal"]), {"mat": files[:1], "mat_metal": files[1:]})
        with self.subTest("the only material takes them all"):
            self.assertEqual(grouped(["a.png", "b.png"], ["only"]), {"only": ["a.png", "b.png"]})
        with self.subTest("the scene's own name matches no material"):
            files = ["mat_a_scene_mat_b_AO.png"]
            self.assertEqual(grouped(files, ["mat_a", "mat_b"], strip_prefix="mat_a_scene"), {"mat_b": files})
        with self.subTest("by the name they are filed under"):
            files = ["Turrets_AO.png", "Wires_AO.png"]
            self.assertEqual(
                grouped(files, ["Turrets_BAKED", "Wires"], aliases={"Turrets_BAKED": "Turrets"}),
                {"Turrets_BAKED": files[:1], "Wires": files[1:]},
            )


class PairsTest(unittest.TestCase):
    """Sources and targets told apart by name."""

    MESHES = [
        ["mesh_a", "bake_high"],
        ["mesh_b", "group", "bake_high"],
        ["mesh_c", "bake_low"],
        ["loose_low"],
        ["plain", "group"],
    ]

    def test_a_mesh_goes_by_its_own_name_or_its_nearest_parents(self):
        # The words are what the app's script reads; it passes over any other.
        self.assertEqual(
            MapBakeTool.pairs(self.MESHES, "_high", "_low"),
            {"mesh_a": "source", "mesh_b": "source", "mesh_c": "target", "loose_low": "target"},
        )
        self.assertEqual(MapBakeTool.pairs([["part_low", "bake_high"]], "_high", "_low"), {"part_low": "target"})

    def test_parents_count_only_where_they_are_asked_to(self):
        self.assertEqual(MapBakeTool.pairs(self.MESHES, "_high", "_low", include_children=False), {"loose_low": "target"})

    def test_a_blank_ending_names_no_side(self):
        self.assertEqual(MapBakeTool.pairs(self.MESHES, "", ""), {})
        self.assertEqual(MapBakeTool.pairs(self.MESHES, "", "_low"), {"mesh_c": "target", "loose_low": "target"})

    def test_a_name_on_both_sides_is_left_out_and_said(self):
        said = []
        pairs = MapBakeTool.pairs(
            [["part", "a_high"], ["part", "a_low"], ["other_low"]],
            "_high",
            "_low",
            log=lambda message, *args: said.append(message % args),
        )
        self.assertEqual(pairs, {"other_low": "target"})
        self.assertIn("1 mesh name(s) appear on BOTH", said[0])


class HostTest(unittest.TestCase):
    def test_the_pure_host_answers_every_question(self):
        self.assertIsInstance(PureMapBakeHost(), MapBakeHost)
        self.assertIsInstance(MapBakeTool.HOST, PureMapBakeHost)


if __name__ == "__main__":
    unittest.main()

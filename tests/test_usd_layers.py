# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.layers`` -- ``UsdLayers``, work on written
layers, which with ``asset`` and ``materials`` is the part of pythontk that calls
``pxr``: the optional ``pythontk[usd]`` extra on a bare interpreter, a host's own
USD inside it.

The pxr paths skip where no ``pxr`` imports, and fail instead under CI, which
installs the extra (``test_ci_runs_the_pxr_paths``).
"""

import json
import os
import shutil
import unittest

import pythontk as ptk
from pythontk.file_utils.usd._usd import UsdFile
from pythontk.file_utils.usd.layers import UsdLayers

_HAVE = UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))

#: The newest crate (``.usdc``) version USD 23.11 reads, the oldest a host ships.
OLDEST_READER_CRATE = (0, 8, 0)


def _out_dir(name):
    path = os.path.join(_HERE, "temp_tests", f"usd_layers_{name}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


class TestContract(unittest.TestCase):
    """What holds whether or not pxr imports."""

    def test_the_root_registers_it(self):
        self.assertIs(ptk.UsdLayers, UsdLayers)

    def test_install_note_names_the_extra(self):
        self.assertIn("pythontk[usd]", UsdLayers._install_note())

    def test_available_matches_resolve(self):
        self.assertEqual(
            UsdLayers.available(), UsdLayers.resolve(required=False) is not None
        )

    def test_ci_runs_the_pxr_paths(self):
        # Without pxr every authoring test skips: in CI that would pass by not
        # running, so there it fails instead.
        if os.environ.get("CI"):
            self.assertTrue(
                _HAVE, "CI installs pythontk[usd]; " + UsdLayers._install_note()
            )


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestLodVariants(unittest.TestCase):
    """A car whose LOD0 holds a wheel that is a LOD group of its own."""

    PLAN = [
        {"group": "car", "levels": ["car_LOD0", "car_LOD1"], "variants": ["LOD0", "LOD1"]},
        {"group": "wheel", "levels": ["wheel_LOD0", "wheel_LOD1"], "variants": ["LOD0", "LOD1"]},
    ]

    def setUp(self):
        from pxr import Usd, UsdGeom

        self.out = _out_dir("lods")
        self.path = os.path.join(self.out, "nested.usda")
        stage = Usd.Stage.CreateNew(self.path)
        for path in ("/car", "/car/car_LOD0", "/car/car_LOD1", "/car/car_LOD0/wheel"):
            UsdGeom.Xform.Define(stage, path)
        for path in (
            "/car/car_LOD0/body",
            "/car/car_LOD1/body",
            "/car/car_LOD0/wheel/wheel_LOD0",
            "/car/car_LOD0/wheel/wheel_LOD1",
        ):
            UsdGeom.Mesh.Define(stage, path)
        stage.GetRootLayer().Save()

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def test_nested_groups_are_both_stated(self):
        stated = UsdLayers.author_lod_variants(self.path, self.PLAN)
        self.assertEqual(sorted(stated), ["/car", "/car/car_LOD0/wheel"])

    def test_two_groups_of_one_name_are_both_stated(self):
        """Bug: the first was found for each, and the second shipped as plain prims.
        Fixed: 2026-12-29"""
        from pxr import Sdf, Usd

        stage = Usd.Stage.Open(self.path)
        stage.DefinePrim("/room")
        layer = stage.GetRootLayer()
        Sdf.CopySpec(layer, "/car/car_LOD0/wheel", layer, "/room/wheel")
        layer.Save()
        stated = UsdLayers.author_lod_variants(self.path, [self.PLAN[1]] * 2)
        self.assertEqual(sorted(stated), ["/car/car_LOD0/wheel", "/room/wheel"])

    def test_the_selected_variant_composes_one_level(self):
        from pxr import Usd

        UsdLayers.author_lod_variants(self.path, self.PLAN)
        stage = Usd.Stage.Open(self.path)
        car = stage.GetPrimAtPath("/car")
        variants = car.GetVariantSets().GetVariantSet("LOD")
        self.assertEqual(variants.GetVariantNames(), ["LOD0", "LOD1"])
        self.assertEqual(variants.GetVariantSelection(), "LOD0")
        self.assertEqual([c.GetName() for c in car.GetChildren()], ["car_LOD0"])
        variants.SetVariantSelection("LOD1")
        self.assertEqual([c.GetName() for c in car.GetChildren()], ["car_LOD1"])

    def test_a_group_found_nowhere_is_left_out(self):
        plan = [{"group": "ghost", "levels": ["ghost_LOD0", "ghost_LOD1"], "variants": ["LOD0", "LOD1"]}]
        self.assertEqual(UsdLayers.author_lod_variants(self.path, plan), [])

    def test_expand_gives_every_level_back_as_plain_children(self):
        from pxr import Usd

        UsdLayers.author_lod_variants(self.path, self.PLAN)
        expanded = UsdLayers.expand_lod_variants(
            self.path, os.path.join(self.out, "expanded.usda")
        )
        stage = Usd.Stage.Open(expanded)  # held: a temporary stage expires mid-read
        car = stage.GetPrimAtPath("/car")
        self.assertEqual(sorted(c.GetName() for c in car.GetChildren()), ["car_LOD0", "car_LOD1"])
        self.assertFalse(car.GetVariantSets().HasVariantSet("LOD"))

    def test_a_package_expands_into_plain_layers(self):
        """A ``.usdz`` (what a USD export packages to) is read and its copy
        written as plain layers: no package format is writable in place."""
        from pxr import Usd, UsdUtils

        UsdLayers.author_lod_variants(self.path, self.PLAN)
        package = os.path.join(self.out, "car.usdz")
        self.assertTrue(UsdUtils.CreateNewUsdzPackage(self.path, package))
        expanded = UsdLayers.expand_lod_variants(package, os.path.join(self.out, "from_package.usda"))
        stage = Usd.Stage.Open(expanded)  # held: a temporary stage expires mid-read
        car = stage.GetPrimAtPath("/car")
        self.assertEqual(sorted(c.GetName() for c in car.GetChildren()), ["car_LOD0", "car_LOD1"])

    def test_a_layer_without_lod_variant_sets_expands_to_none(self):
        self.assertIsNone(UsdLayers.expand_lod_variants(self.path))

    def test_a_layer_this_session_holds_is_read_from_the_file_it_became(self):
        """A layer this process holds whose file was rewritten in place (a
        re-export) is read as the file now is: read stale, its LOD sets were
        missed and an import lost every level but the selected one."""
        from pxr import Sdf, Usd

        held = Sdf.Layer.FindOrOpen(self.path)  # noqa: F841 -- the session's hold on the layer
        rewritten = os.path.join(self.out, "rewritten.usda")
        shutil.copyfile(self.path, rewritten)
        UsdLayers.author_lod_variants(rewritten, self.PLAN)
        shutil.copyfile(rewritten, self.path)  # the re-export, behind pxr's back

        expanded = UsdLayers.expand_lod_variants(self.path, os.path.join(self.out, "expanded.usda"))
        self.assertIsNotNone(expanded, "the held layer was read stale: no LOD set found")
        stage = Usd.Stage.Open(expanded)  # held: a temporary stage expires mid-read
        car = stage.GetPrimAtPath("/car")
        self.assertEqual(sorted(c.GetName() for c in car.GetChildren()), ["car_LOD0", "car_LOD1"])

    def test_a_held_layer_the_root_references_is_read_from_its_file_too(self):
        """The same for a layer the root only references (an asset's geometry
        layer, where its LOD sets live): held and rewritten, its sets were
        missed though the root itself was never stale."""
        from pxr import Sdf, Usd

        root = os.path.join(self.out, "root.usda")
        stage = Usd.Stage.CreateNew(root)
        stage.DefinePrim("/car").GetReferences().AddReference("./nested.usda", "/car")
        stage.GetRootLayer().Save()
        del stage
        held = Sdf.Layer.FindOrOpen(self.path)  # noqa: F841 -- the session's hold on the referenced layer
        rewritten = os.path.join(self.out, "rewritten.usda")
        shutil.copyfile(self.path, rewritten)
        UsdLayers.author_lod_variants(rewritten, self.PLAN)
        shutil.copyfile(rewritten, self.path)  # the re-export, behind pxr's back

        expanded = UsdLayers.expand_lod_variants(root, os.path.join(self.out, "expanded.usda"))
        self.assertIsNotNone(expanded, "the referenced layer was read stale: no LOD set found")

    def test_a_held_layers_unsaved_edits_are_never_discarded(self):
        """The reload is for a layer as its file stands; a held layer with
        unsaved edits (a person's, in a host) keeps them, and is read as held."""
        from pxr import Sdf

        UsdLayers.author_lod_variants(self.path, self.PLAN)
        held = Sdf.Layer.FindOrOpen(self.path)
        Sdf.CreatePrimInLayer(held, "/unsaved")
        self.assertTrue(held.dirty)
        self.assertIsNotNone(UsdLayers.expand_lod_variants(self.path, os.path.join(self.out, "expanded.usda")))
        self.assertTrue(held.GetPrimAtPath("/unsaved"), "the held layer's unsaved edit was discarded")

    def test_a_set_behind_a_payload_and_a_sublayer_is_expanded_where_it_is_stated(self):
        """An asset's shape: root -> payload -> sublayer, the set in the sublayer."""
        from pxr import Sdf, Usd, UsdGeom

        UsdLayers.author_lod_variants(self.path, self.PLAN)
        payload = os.path.join(self.out, "payload.usda")
        layer = Sdf.Layer.CreateNew(payload)
        layer.subLayerPaths.append("./nested.usda")
        layer.defaultPrim = "car"
        layer.Save()
        root_path = os.path.join(self.out, "asset.usda")
        stage = Usd.Stage.CreateNew(root_path)
        UsdGeom.Xform.Define(stage, "/car").GetPrim().GetPayloads().AddPayload("./payload.usda")
        stage.GetRootLayer().Save()

        expanded = UsdLayers.expand_lod_variants(root_path, os.path.join(self.out, "flat", "asset.usda"))
        composed = Usd.Stage.Open(expanded)  # held: a temporary stage expires mid-read
        car = composed.GetPrimAtPath("/car")
        self.assertEqual(sorted(c.GetName() for c in car.GetChildren()), ["car_LOD0", "car_LOD1"])
        self.assertFalse(car.GetVariantSets().HasVariantSet("LOD"))
        self.assertTrue(composed.GetPrimAtPath("/car/car_LOD0/wheel/wheel_LOD1").IsValid())
        # The source is left as it was, and the copy names no source layer it copied.
        source = Usd.Stage.Open(root_path)
        self.assertTrue(source.GetPrimAtPath("/car").GetVariantSets().HasVariantSet("LOD"))
        (payload_arc,) = Sdf.Layer.FindOrOpen(expanded).GetPrimAtPath("/car").payloadList.GetAddedOrExplicitItems()
        self.assertEqual(
            os.path.normcase(os.path.dirname(os.path.abspath(payload_arc.assetPath))),
            os.path.normcase(os.path.join(self.out, "flat")),
        )

    def test_a_relative_destination_reads_from_anywhere(self):
        """The copies name each other absolute, whatever *dst* is: one written
        to a relative *dst* composes whole from another working folder
        (2026-12-04 review: each copy named the next by the working folder's
        relative path)."""
        from pxr import Sdf, Usd, UsdGeom

        UsdLayers.author_lod_variants(self.path, self.PLAN)
        root_path = os.path.join(self.out, "asset.usda")
        stage = Usd.Stage.CreateNew(root_path)
        UsdGeom.Xform.Define(stage, "/car").GetPrim().GetPayloads().AddPayload("./nested.usda", Sdf.Path("/car"))
        stage.GetRootLayer().Save()
        elsewhere = os.path.join(self.out, "elsewhere")
        os.makedirs(elsewhere)
        here = os.getcwd()
        try:
            os.chdir(self.out)  # a folder on another drive has no relative path to it
            expanded = os.path.abspath(UsdLayers.expand_lod_variants(root_path, os.path.join("flat", "asset.usda")))
            os.chdir(elsewhere)
            composed = Usd.Stage.Open(expanded)
            self.assertTrue(composed.GetPrimAtPath("/car/car_LOD0/wheel/wheel_LOD1").IsValid())
        finally:
            os.chdir(here)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestRedirected(unittest.TestCase):
    """A layer over a stage that reads some of the files it names from elsewhere: for an
    importer that opens each one. Added: 2026-12-09"""

    def test_each_file_named_reads_where_it_is_sent_and_the_rest_stays(self):
        from pxr import Sdf, Usd, UsdShade

        out = _out_dir("redirected")
        os.makedirs(os.path.join(out, "maps"))
        stage = Usd.Stage.CreateNew(os.path.join(out, "look.usda"))
        for name, file in (("wall", "wall"), ("floor", "floor"), ("trim", "wall"), ("lost", "lost")):
            if name != "lost":
                open(os.path.join(out, "maps", f"{file}.png"), "wb").close()
            shader = UsdShade.Shader.Define(stage, f"/Looks/{name}")
            shader.CreateIdAttr("UsdUVTexture")
            shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(f"./maps/{file}.png")
        stage.GetRootLayer().Save()
        path = stage.GetRootLayer().realPath
        before = open(path).read()
        elsewhere = os.path.join(out, "elsewhere", "wall.png")
        asked = []

        def send(resolved):
            asked.append(os.path.basename(resolved))
            return elsewhere if resolved.endswith("wall.png") else None

        read = UsdLayers.redirected(path, send)
        self.assertEqual(sorted(asked), ["floor.png", "wall.png"], "each file there, once")
        self.assertEqual(open(path).read(), before, "the file is read, never changed")
        composed = Usd.Stage.Open(read)
        files = {
            name: composed.GetAttributeAtPath(f"/Looks/{name}.inputs:file").Get().path
            for name in ("wall", "floor", "trim", "lost")
        }
        there = elsewhere.replace("\\", "/")
        self.assertEqual(files, {"wall": there, "floor": "./maps/floor.png", "trim": there, "lost": "./maps/lost.png"})
        self.assertIsNone(UsdLayers.redirected(path, lambda resolved: None), "nothing sent: the file as it is")


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestClock(unittest.TestCase):
    """The time setup a stage states, read once for every application that imports one.
    Added: 2026-12-17"""

    def _stage(self, name, **said):
        from pxr import Usd

        stage = Usd.Stage.CreateNew(os.path.join(_out_dir("clock"), name))
        for key, value in said.items():
            stage.SetMetadata(key, value)
        stage.GetRootLayer().Save()
        return stage.GetRootLayer().realPath

    def test_a_rate_and_a_range_are_read(self):
        path = self._stage("timed.usda", timeCodesPerSecond=30.0, startTimeCode=1.0, endTimeCode=46.0)
        self.assertEqual(UsdLayers.clock(path), {"fps": 30.0, "anim_start": 1.0, "anim_end": 46.0})

    def test_a_rate_stated_as_frames_alone_is_the_rate(self):
        """USD's own rule: a stage that states no time codes a second is read at its
        frames a second."""
        self.assertEqual(UsdLayers.clock(self._stage("frames.usda", framesPerSecond=25.0)), {"fps": 25.0})

    def test_what_a_stage_does_not_state_is_left_out(self):
        self.assertEqual(UsdLayers.clock(self._stage("bare.usda")), {})
        ranged = self._stage("ranged.usda", startTimeCode=0.0, endTimeCode=10.0)
        self.assertEqual(UsdLayers.clock(ranged), {"anim_start": 0.0, "anim_end": 10.0})

    def test_a_rate_of_nothing_is_no_rate(self):
        self.assertEqual(UsdLayers.clock(self._stage("still.usda", timeCodesPerSecond=0.0)), {})

    def test_a_file_that_does_not_open_states_nothing(self):
        self.assertEqual(UsdLayers.clock(os.path.join(_out_dir("clock"), "gone.usda")), {})


class TestPaced(unittest.TestCase):
    """A layer over a stage that tells it at another rate, each time the same second: for an
    importer that keeps a stage's frame numbers. Added: 2026-12-17"""

    def _stage(self, name, rate=30.0):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.CreateNew(os.path.join(_out_dir("paced"), name))
        if rate:
            stage.SetTimeCodesPerSecond(rate)
            stage.SetStartTimeCode(0)
            stage.SetEndTimeCode(46)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/pole").GetPrim())
        at = UsdGeom.Xform.Get(stage, "/pole").AddTranslateOp()
        for frame, x in ((0, 0), (15, 8), (45, 2)):
            at.Set((x, 0, 0), frame)
        stage.GetRootLayer().customLayerData = {"note": "kept"}
        stage.GetRootLayer().Save()
        return stage.GetRootLayer().realPath

    def test_each_time_is_the_same_second_and_the_file_stays_as_it_was(self):
        from pxr import Usd

        path = self._stage("thirty.usda")
        before = open(path).read()
        read = UsdLayers.paced(path, 24)
        self.assertEqual(open(path).read(), before, "the file is read, never changed")
        stage = Usd.Stage.Open(read)
        self.assertEqual((stage.GetTimeCodesPerSecond(), stage.GetFramesPerSecond()), (24, 24))
        self.assertEqual((stage.GetStartTimeCode(), stage.GetEndTimeCode()), (0, 37), "whole frames that hold the range")
        at = stage.GetAttributeAtPath("/pole.xformOp:translate")
        self.assertEqual(at.GetTimeSamples(), [0, 12, 36])
        self.assertEqual([at.Get(t)[0] for t in (0, 12, 36)], [0, 8, 2])
        self.assertEqual(str(stage.GetDefaultPrim().GetPath()), "/pole")
        self.assertEqual(stage.GetRootLayer().customLayerData, {"note": "kept"})

    def test_a_stage_already_at_the_rate_is_read_as_it_is(self):
        self.assertIsNone(UsdLayers.paced(self._stage("same.usda"), 30))
        self.assertIsNone(UsdLayers.paced(self._stage("unsaid.usda", rate=None), 24), "USD's own rate is 24")


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestSkinningMethods(unittest.TestCase):
    def test_reads_the_authored_method_by_prim_path(self):
        from pxr import Usd, UsdGeom, UsdSkel

        out = _out_dir("skin")
        try:
            path = os.path.join(out, "skin.usda")
            stage = Usd.Stage.CreateNew(path)
            skinned = UsdGeom.Mesh.Define(stage, "/root/skinned").GetPrim()
            UsdGeom.Mesh.Define(stage, "/root/plain")
            UsdSkel.BindingAPI.Apply(skinned).CreateSkinningMethodAttr("dualQuaternion")
            stage.GetRootLayer().Save()
            self.assertEqual(
                UsdLayers.skinning_methods(path), {"/root/skinned": "dualQuaternion"}
            )
        finally:
            shutil.rmtree(out, ignore_errors=True)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestNumberUvSets(unittest.TestCase):
    """USD keeps a mesh's primvars in no order, so a reader tells its UV sets apart by name: ``st``, ``st1``, ``st2``
    (a second set named ``lightmap`` reached one that knows the sets by those names on no mesh, 2026-12-07)."""

    @classmethod
    def setUpClass(cls):
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        cls.path = os.path.join(_out_dir("uv_sets"), "room.usda")
        stage = Usd.Stage.CreateNew(cls.path)
        st = Sdf.ValueTypeNames.TexCoord2fArray

        def mesh(name, sets):
            prim = UsdGeom.Mesh.Define(stage, f"/room/{name}")
            api = UsdGeom.PrimvarsAPI(prim)
            for uv_set, u in sets.items():
                held = api.CreatePrimvar(uv_set, st, UsdGeom.Tokens.faceVarying)
                held.Set([Gf.Vec2f(u, 0.0)])
                held.SetIndices([0, 0, 0])
            api.CreatePrimvar("weight", Sdf.ValueTypeNames.FloatArray).Set([1.0])

        mesh("one", {"st": 0.0})
        mesh("wall", {"st": 0.0, "lightmap": 1.0})
        mesh("crate", {"a": 2.0, "b": 0.0, "st1": 1.0})
        mesh("own", {"lightmap": 1.0, "map1": 0.0})  # in no order given: the first set by the name it goes by
        mesh("taken", {"st": 0.0, "lightmap": 1.0})
        UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/room/taken")).CreatePrimvar("st1", Sdf.ValueTypeNames.FloatArray).Set([7.0])
        for material, varname in (("lit", "lightmap"), ("plain", "st")):
            UsdShade.Material.Define(stage, f"/room/mtl/{material}")
            reader = UsdShade.Shader.Define(stage, f"/room/mtl/{material}/uv")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set(varname)
        shared = UsdShade.Material.Define(stage, "/room/mtl/shared")
        held = shared.CreateInput("map:varname", Sdf.ValueTypeNames.String)
        held.Set("lightmap")
        for reader in ("uv", "uv2"):
            UsdShade.Shader.Define(stage, f"/room/mtl/shared/{reader}").CreateInput("varname", Sdf.ValueTypeNames.String).ConnectToSource(held)
        stage.GetRootLayer().Save()
        cls.named = UsdLayers.number_uv_sets(cls.path, [["st", "lightmap"], ["b", "st1", "a"]])

    def _sets(self, name):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(self.path)
        held = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(f"/room/{name}")).GetPrimvars()
        return {p.GetPrimvarName(): (p.Get()[0][0], list(p.GetIndices()), str(p.GetInterpolation())) for p in held if p.GetTypeName().role == "TextureCoordinate"}

    def test_each_mesh_names_its_sets_in_their_order_with_their_indices(self):
        def stands(*firsts):
            return {f"st{n or ''}": (float(u), [0, 0, 0], "faceVarying") for n, u in enumerate(firsts)}

        self.assertEqual(self._sets("one"), stands(0))
        self.assertEqual(self._sets("wall"), stands(0, 1))
        self.assertEqual(self._sets("crate"), stands(0, 1, 2))  # st1 was the second there, and stays it
        self.assertEqual(self._sets("own"), stands(0, 1))
        self.assertEqual(self.named, 3)

    def test_a_material_reads_the_set_under_its_new_name(self):
        from pxr import Usd

        stage = Usd.Stage.Open(self.path)
        for material, expected in (("lit", "st1"), ("plain", "st")):
            self.assertEqual(stage.GetAttributeAtPath(f"/room/mtl/{material}/uv.inputs:varname").Get(), expected)

    def test_a_name_a_material_holds_for_its_readers_follows(self):
        from pxr import Usd

        stage = Usd.Stage.Open(self.path)
        self.assertEqual(stage.GetAttributeAtPath("/room/mtl/shared.inputs:map:varname").Get(), "st1")
        self.assertIsNone(stage.GetAttributeAtPath("/room/mtl/shared/uv.inputs:varname").Get())

    def test_a_mesh_whose_name_for_a_set_is_another_primvars_keeps_its_own(self):
        from pxr import Usd, UsdGeom

        self.assertEqual({name: held[0] for name, held in self._sets("taken").items()}, {"st": 0.0, "lightmap": 1.0})
        stage = Usd.Stage.Open(self.path)
        api = UsdGeom.PrimvarsAPI(stage.GetPrimAtPath("/room/taken"))
        self.assertEqual(list(api.GetPrimvar("st1").Get()), [7.0])

    def test_named_already_it_changes_nothing(self):
        with open(self.path, "rb") as f:
            before = f.read()
        self.assertEqual(UsdLayers.number_uv_sets(self.path), 0)
        with open(self.path, "rb") as f:
            self.assertEqual(f.read(), before)


class TestUvSetOrder(unittest.TestCase):
    def test_the_first_set_then_a_number_by_its_value(self):
        self.assertEqual(UsdLayers.uv_set_order(["st10", "a", "st2", "map1"]), ["map1", "a", "st2", "st10"])

    def test_a_digit_that_is_no_number_is_text(self):
        """A superscript is a digit to ``str.isdigit`` and no number to ``int``: it raised."""
        self.assertEqual(UsdLayers.uv_set_order(["\u00b2", "st"]), ["st", "\u00b2"])


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestDocument(unittest.TestCase):
    """A JSON document in a layer's own ``customLayerData``, under a name.
    Added: 2026-12-06"""

    def setUp(self):
        self.out = _out_dir("document")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _layer(self, name):
        from pxr import Sdf

        path = os.path.join(self.out, name)
        layer = Sdf.Layer.CreateNew(path)
        layer.customLayerData = {"copyright": "someone"}
        layer.Save()
        return path

    def test_every_layer_format_holds_it_beside_its_own_data(self):
        from pxr import Sdf

        for name in ("text.usda", "crate.usdc", "either.usd"):
            with self.subTest(name):
                path = self._layer(name)
                self.assertIsNone(UsdLayers.document(path, "transfer"))
                data = {"scene": {"fps": 24.0}, "empties": []}
                UsdLayers.set_document(path, "transfer", data)
                self.assertEqual(UsdLayers.document(path, "transfer"), data)
                held = dict(Sdf.Layer.FindOrOpen(path).customLayerData)
                self.assertEqual(held["copyright"], "someone")

    def test_a_layer_another_writer_replaced_is_read_as_it_is_now(self):
        from pxr import Sdf

        path = self._layer("held.usda")
        kept = Sdf.Layer.FindOrOpen(path)  # this session holds it
        with open(path, "w") as fh:
            fh.write('#usda 1.0\n(\n    customLayerData = {\n        string transfer = "[7]"\n    }\n)\n')
        self.assertEqual(UsdLayers.document(path, "transfer"), [7])
        self.assertIsNotNone(kept)

    def test_reading_a_layer_leaves_the_sessions_unsaved_edits(self):
        """The layer may be open in the session and edited: reading what the file
        says threw the edits away. Fixed: 2026-12-07."""
        from pxr import Sdf

        path = self._layer("edited.usda")
        UsdLayers.set_document(path, "transfer", [7])
        layer = Sdf.Layer.FindOrOpen(path)
        layer.comment = "not saved yet"
        self.assertEqual(UsdLayers.document(path, "transfer"), [7])
        self.assertEqual(layer.comment, "not saved yet")
        self.assertTrue(layer.dirty)

    def test_what_cannot_be_held_is_refused_and_nothing_is_written(self):
        path = self._layer("layer.usda")
        with self.assertRaises(TypeError):
            UsdLayers.set_document(path, "transfer", {"a": object()})
        self.assertIsNone(UsdLayers.document(path, "transfer"))
        with self.assertRaises(ValueError):
            UsdLayers.document(os.path.join(self.out, "absent.usda"), "transfer")
        from pxr import Sdf, UsdUtils

        package = os.path.join(self.out, "package.usdz")
        self.assertTrue(UsdUtils.CreateNewUsdzPackage(Sdf.AssetPath(path), package))
        with self.assertRaises(ValueError):
            UsdLayers.set_document(package, "transfer", {})


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestAuthorRecords(unittest.TestCase):
    """Records written on a prim, one JSON text each in ``userProperties:<key>``:
    what an FBX holds as the node's user properties. (The read that applies
    them is the delivery's: ``test_usd_delivery``.)"""

    LODS = {"version": 1, "groups": [{"name": "crate", "levels": ["crate_LOD0"]}]}

    def setUp(self):
        self.out = _out_dir("records")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _layer(self, *prims):
        """A layer whose default prim ``/delivery`` holds *prims* (paths under it)."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, "delivery.usda")
        stage = Usd.Stage.CreateNew(path)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/delivery").GetPrim())
        for prim in prims:
            UsdGeom.Xform.Define(stage, "/delivery/" + prim)
        stage.GetRootLayer().Save()
        return path

    @staticmethod
    def _held(path, prim="/delivery/data_export"):
        """``{attribute name: (value, type name)}`` of *prim*'s records, by USD's own API."""
        from pxr import Usd

        stage = Usd.Stage.Open(path)  # held: a prim dies with its stage
        return {
            attr.GetName(): (attr.Get(), str(attr.GetTypeName()))
            for attr in stage.GetPrimAtPath(prim).GetAuthoredPropertiesInNamespace(
                UsdLayers.RECORD_NAMESPACE
            )
        }

    def test_each_record_is_the_plain_string_an_fbx_holds(self):
        path = self._layer("data_export", "crate")
        texts = {"lods": json.dumps(self.LODS), "audio": json.dumps({"version": 3})}
        written = UsdLayers.author_records(path, "/delivery/data_export", texts)
        self.assertEqual(sorted(written), ["audio", "lods"])
        self.assertEqual(
            self._held(path),
            {f"userProperties:{key}": (text, "string") for key, text in texts.items()},
        )

    def test_a_prim_the_layer_lacks_is_made_under_its_parent(self):
        from pxr import Usd

        path = self._layer("crate")
        UsdLayers.author_records(path, "/delivery/data_export", {"lods": json.dumps(self.LODS)})
        stage = Usd.Stage.Open(path)
        self.assertEqual(str(stage.GetPrimAtPath("/delivery/data_export").GetTypeName()), "Xform")
        self.assertEqual(list(self._held(path)), ["userProperties:lods"])
        with self.assertRaises(ValueError) as refused:
            UsdLayers.author_records(path, "/nowhere/data_export", {"lods": "{}"})
        self.assertIn("/nowhere", str(refused.exception))

    def test_a_record_written_again_replaces_its_text(self):
        path = self._layer("data_export")
        UsdLayers.author_records(path, "/delivery/data_export", {"lods": json.dumps(self.LODS)})
        newer = json.dumps(dict(self.LODS, groups=[]))
        UsdLayers.author_records(path, "/delivery/data_export", {"lods": newer})
        self.assertEqual(self._held(path), {"userProperties:lods": (newer, "string")})

    def test_a_key_that_can_name_no_property_is_refused_before_anything_is_written(self):
        path = self._layer("data_export")
        for key in ("my note", "a.b", "1x", "a-b"):
            with self.subTest(key=key):
                self.assertEqual(UsdLayers.record_property(key), "")
                with self.assertRaises(ValueError) as refused:
                    UsdLayers.author_records(path, "/delivery/data_export", {"lods": "{}", key: "{}"})
                self.assertIn(repr(key), str(refused.exception))
                self.assertEqual(self._held(path), {})
        self.assertEqual(UsdLayers.record_property("lods"), "userProperties:lods")


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestCrateVersion(unittest.TestCase):
    def test_a_written_crate_is_one_the_oldest_host_reads(self):
        """What a master's geometry layer holds -- meshes, a material subset,
        an instanceable reference to a prototype, a variant set -- written by
        this interpreter's USD, in a crate version USD 23.11 reads
        (usd-core 26.5 and 26.11 both write 0.8.0, measured 2026-12-02)."""
        from pxr import Gf, Usd, UsdGeom

        out = _out_dir("crate")
        try:
            path = os.path.join(out, "geo.usdc")
            stage = Usd.Stage.CreateNew(path)
            UsdGeom.Xform.Define(stage, "/root")
            stage.OverridePrim("/root/Prototypes")
            mesh = UsdGeom.Mesh.Define(stage, "/root/Prototypes/part/mesh")
            mesh.CreatePointsAttr([Gf.Vec3f(0, 0, 0), Gf.Vec3f(1, 0, 0), Gf.Vec3f(0, 1, 0)])
            mesh.CreateFaceVertexCountsAttr([3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
            UsdGeom.Subset.CreateGeomSubset(mesh, "paint", "face", [0], "materialBind")
            placement = UsdGeom.Xform.Define(stage, "/root/part_1").GetPrim()
            placement.GetReferences().AddInternalReference("/root/Prototypes/part")
            placement.SetInstanceable(True)
            lod = stage.GetPrimAtPath("/root/Prototypes/part").GetVariantSets().AddVariantSet("LOD")
            lod.AddVariant("LOD0")
            lod.SetVariantSelection("LOD0")
            stage.GetRootLayer().Save()
            version = UsdFile.crate_version(path)
            self.assertIsNotNone(version)
            self.assertLessEqual(version, OLDEST_READER_CRATE)
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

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
        expanded = os.path.abspath(UsdLayers.expand_lod_variants(root_path, os.path.relpath(os.path.join(self.out, "flat", "asset.usda"))))
        elsewhere = os.path.join(self.out, "elsewhere")
        os.makedirs(elsewhere)
        here = os.getcwd()
        os.chdir(elsewhere)
        try:
            composed = Usd.Stage.Open(expanded)
            self.assertTrue(composed.GetPrimAtPath("/car/car_LOD0/wheel/wheel_LOD1").IsValid())
        finally:
            os.chdir(here)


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

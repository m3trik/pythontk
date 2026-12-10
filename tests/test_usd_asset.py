# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.asset`` -- ``UsdAsset``: a CAD import's
record written as one layered USD asset (interface, payload, look, geometry).

The fixture is ``test_cad_import``'s assembly, converted at two profiles: a
housing of two colors, four screws (one part placed four times) and a hinge
sub-assembly placed twice, each holding a pin. Needs OpenCascade (the record)
and ``pxr`` (the asset); skipped without either, and failing instead under CI,
which installs both extras (their own modules' CI guards).
"""

import copy
import json
import os
import re
import shutil
import unittest

import numpy as np

from pythontk.file_utils.cad_import._cad_import import CadImport
from pythontk.file_utils.usd._usd import UsdFile
from pythontk.file_utils.usd.asset import UsdAsset
from pythontk.file_utils.usd.layers import UsdLayers

_HAVE = CadImport.available() and UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))

#: Z-up millimeters (the fixture's) to Y-up meters (the asset's).
_TO_ASSET = np.array(
    [[0.001, 0, 0, 0], [0, 0, 0.001, 0], [0, -0.001, 0, 0], [0, 0, 0, 1]], float
)


def _out_dir(name):
    path = os.path.join(_HERE, "temp_tests", f"usd_asset_{name}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def _record_world(record, index):
    """A node's placement in the record's frame (mm, its own axes), parents composed."""
    nodes = record["nodes"]
    world = np.array(nodes[index]["matrix"], float).reshape(4, 4)
    parent = nodes[index]["parent"]
    while parent is not None:
        world = np.array(nodes[parent]["matrix"], float).reshape(4, 4) @ world
        parent = nodes[parent]["parent"]
    return world


def _node_paths(record, root="product"):
    """Each node's prim path: its name per level, under the asset's ``geo``
    scope (the fixture's names are valid identifiers, unique among siblings)."""
    paths = {}
    for index, node in enumerate(record["nodes"]):
        parent = f"/{root}/geo" if node["parent"] is None else paths[node["parent"]]
        paths[index] = f"{parent}/{node['name']}"
    return paths


def _usd_world(prim):
    """A prim's world transform as a column-vector 4x4 (USD's is row-vector)."""
    from pxr import Usd, UsdGeom

    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(m, float).T


@unittest.skipUnless(_HAVE, "needs OpenCascade (pythontk[cad]) and pxr (pythontk[usd])")
class TestCadAsset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from test_cad_import import _build_fixture

        cls.out = _out_dir("cad")
        step = _build_fixture(os.path.join(cls.out, "product.step"))
        cls.record_path = CadImport.convert(
            step, os.path.join(cls.out, "converted"), profiles=("realtime", "hero")
        )
        with open(cls.record_path, encoding="utf-8") as fh:
            cls.record = json.load(fh)
        cls.interface = UsdAsset.write(cls.record_path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def setUp(self):
        from pxr import Usd

        self.stage = Usd.Stage.Open(self.interface)  # held: a temporary stage expires mid-read

    def _placements(self):
        """``{node index: composed prim}`` for every node that places a part."""
        paths = _node_paths(self.record)
        return {
            i: self.stage.GetPrimAtPath(paths[i])
            for i, node in enumerate(self.record["nodes"])
            if node["part"]
        }

    # ---------------------------------------------------------------- layout
    def test_the_asset_is_four_layers_beside_one_another(self):
        folder = os.path.dirname(self.interface)
        self.assertEqual(
            sorted(os.listdir(folder)), ["geo.usdc", "look.usda", "payload.usda", "product.usda"]
        )
        self.assertEqual(folder, os.path.join(os.path.dirname(self.record_path), "product_usd"))
        root = self.stage.GetDefaultPrim()
        self.assertEqual(root.GetName(), "product")
        from pxr import Usd

        self.assertEqual(Usd.ModelAPI(root).GetKind(), "component")
        self.assertTrue(root.HasPayload())

    def test_the_stage_states_meters_and_y_up(self):
        from pxr import UsdGeom

        self.assertEqual(UsdGeom.GetStageMetersPerUnit(self.stage), 1.0)
        self.assertEqual(UsdGeom.GetStageUpAxis(self.stage), UsdGeom.Tokens.y)

    def test_every_layer_names_no_folder_of_this_machine(self):
        folder = os.path.dirname(self.interface)
        for name in ("product.usda", "payload.usda", "look.usda"):
            with open(os.path.join(folder, name), encoding="utf-8") as fh:
                text = fh.read()
            self.assertNotIn(os.path.dirname(folder).replace("\\", "/"), text.replace("\\", "/"), name)

    # ---------------------------------------------------------------- geometry
    def test_every_placement_stands_where_the_record_puts_it(self):
        placements = self._placements()
        self.assertTrue(placements and all(p.IsValid() for p in placements.values()))
        for index in placements:
            want = _TO_ASSET @ _record_world(self.record, index) @ np.linalg.inv(_TO_ASSET)
            np.testing.assert_allclose(_usd_world(placements[index]), want, atol=1e-9, err_msg=str(index))

    def _levels(self, part, level="Screw_M4_LOD0"):
        """The *level* prim of every placement of *part*, by node index."""
        paths = _node_paths(self.record)
        return {
            i: self.stage.GetPrimAtPath(f"{paths[i]}/{part}/{level}")
            for i, n in enumerate(self.record["nodes"])
            if n["part"] == part
        }

    def test_a_part_is_tessellated_once_and_instanced_where_it_repeats(self):
        screws = list(self._levels("Screw_M4").values())
        self.assertEqual(len(screws), 4)
        self.assertTrue(all(p.IsInstance() for p in screws))
        self.assertEqual(len({p.GetPrototype().GetPath() for p in screws}), 1)

    def test_a_mesh_is_in_meters_in_the_asset_frame(self):
        """The housing, a 60 x 40 x 10 mm box standing on Z, is 0.06 x 0.01 x 0.04 m on Y."""
        from pxr import Usd, UsdGeom

        housing = next(p for i, p in self._placements().items() if self.record["nodes"][i]["part"] == "Housing")
        box = UsdGeom.Imageable(housing).ComputeLocalBound(Usd.TimeCode.Default(), "default")
        size = box.ComputeAlignedRange().GetSize()
        np.testing.assert_allclose([size[0], size[1], size[2]], [0.06, 0.01, 0.04], atol=1e-6)

    def test_the_profiles_are_lod_levels_finest_chord_first(self):
        self.stage.SetEditTarget(self.stage.GetSessionLayer())  # the asset's layers stay as written
        index = next(i for i, n in enumerate(self.record["nodes"]) if n["part"] == "Screw_M4")
        group = self.stage.GetPrimAtPath(f"{_node_paths(self.record)[index]}/Screw_M4")
        variants = group.GetVariantSets().GetVariantSet("LOD")
        self.assertEqual(variants.GetVariantNames(), ["LOD0", "LOD1"])
        self.assertEqual(variants.GetVariantSelection(), "LOD0")
        triangles = {}
        for number, name in enumerate(("LOD0", "LOD1")):
            variants.SetVariantSelection(name)
            (level,) = group.GetAllChildren()  # no other level, not even an empty over
            self.assertEqual(level.GetName(), f"Screw_M4_LOD{number}")
            mesh = self.stage.GetPrimAtPath(level.GetPath().AppendChild("mesh"))  # an instance proxy
            triangles[name] = len(mesh.GetAttribute("faceVertexCounts").Get())
        screw = next(p for p in self.record["parts"] if p["id"] == "Screw_M4")
        by_profile = {m["profile"]: m["triangles"] for m in screw["meshes"]}
        self.assertEqual(triangles, {"LOD0": by_profile["hero"], "LOD1": by_profile["realtime"]})

    def test_an_expanded_copy_brings_every_level_and_keeps_the_instancing(self):
        """What a host import reads (:meth:`UsdLayers.expand_lod_variants`): each
        placement's part group over both levels, still instanced, still bound."""
        from pxr import Usd

        expanded = UsdLayers.expand_lod_variants(
            self.interface, os.path.join(self.out, "expanded", "product.usda")
        )
        stage = Usd.Stage.Open(expanded)
        paths = _node_paths(self.record)
        screws = [stage.GetPrimAtPath(paths[i]) for i, n in enumerate(self.record["nodes"]) if n["part"] == "Screw_M4"]
        group = screws[0].GetChild("Screw_M4")
        self.assertEqual(sorted(c.GetName() for c in group.GetChildren()), ["Screw_M4_LOD0", "Screw_M4_LOD1"])
        self.assertTrue(all(c.IsInstance() for s in screws for c in s.GetChild("Screw_M4").GetChildren()))
        self.assertEqual(TestCadAsset._colors(self, screws[0]), {(0.8, 0.1, 0.1)})

    def test_the_geometry_crate_is_one_the_oldest_host_reads(self):
        version = UsdFile.crate_version(os.path.join(os.path.dirname(self.interface), "geo.usdc"))
        self.assertLessEqual(version, (0, 8, 0))

    # ---------------------------------------------------------------- look
    def _colors(self, prim):
        """The diffuse color of each material bound under *prim* (subsets included), rounded."""
        from pxr import Usd, UsdGeom, UsdShade

        found = set()
        for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if not (p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset)):
                continue
            if p.IsA(UsdGeom.Mesh) and UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(p)):
                continue  # its subsets carry the bindings
            material, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            self.assertTrue(material, str(p.GetPath()))
            shader = material.ComputeSurfaceSource()[0]
            found.add(tuple(round(c, 4) for c in shader.GetInput("diffuseColor").Get()))
        return found

    def test_a_part_keeps_its_colors_face_by_face(self):
        housing = next(p for i, p in self._placements().items() if self.record["nodes"][i]["part"] == "Housing")
        self.assertEqual(self._colors(housing), {(0.5, 0.5, 0.55), (0.1, 0.3, 0.9)})
        screw = next(p for i, p in self._placements().items() if self.record["nodes"][i]["part"] == "Screw_M4")
        self.assertEqual(self._colors(screw), {(0.8, 0.1, 0.1)})

    def test_every_face_winds_toward_its_normals(self):
        """The frame change is a rotation: a mirror would turn every face
        inside out against the normals carried beside it."""
        from pxr import Usd, UsdGeom

        holder = self.stage.GetPrimAtPath("/product/prototypes")
        meshes = [p for p in Usd.PrimRange(holder, Usd.PrimAllPrimsPredicate) if p.IsA(UsdGeom.Mesh)]
        self.assertTrue(meshes)
        for prim in meshes:
            mesh = UsdGeom.Mesh(prim)
            points = np.array(mesh.GetPointsAttr().Get(), float)
            normals = np.array(mesh.GetNormalsAttr().Get(), float)
            faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), int).reshape(-1, 3)
            winding = np.cross(points[faces[:, 1]] - points[faces[:, 0]], points[faces[:, 2]] - points[faces[:, 0]])
            agree = np.einsum("ij,ij->i", winding, normals[faces].sum(axis=1)) > 0
            self.assertGreater(agree.mean(), 0.99, str(prim.GetPath()))

    def test_a_given_name_is_made_a_usd_identifier(self):
        folder = os.path.join(self.out, "named")
        interface = UsdAsset.write(self.record_path, dst=folder, name="my asset 2")
        self.assertEqual(os.path.basename(interface), "my_asset_2.usda")
        from pxr import Usd

        stage = Usd.Stage.Open(interface)
        self.assertEqual(stage.GetDefaultPrim().GetName(), "my_asset_2")

    def test_a_name_that_is_one_of_the_assets_own_layers_is_refused(self):
        with self.assertRaises(ValueError):
            UsdAsset.write(self.record_path, dst=os.path.join(self.out, "clash"), name="payload")

    def test_the_look_layer_addresses_no_geometry(self):
        """Faces are bound to zones by the geometry layer; the look layer only
        defines the zones' materials, so either is written without the other."""
        from pxr import Sdf

        layer = Sdf.Layer.FindOrOpen(os.path.join(os.path.dirname(self.interface), "look.usda"))
        specs = []
        layer.Traverse(Sdf.Path.absoluteRootPath, lambda p: specs.append(str(p)) if p.IsPrimPath() else None)
        stray = [p for p in specs if p not in ("/product", "/product/mtl") and not p.startswith("/product/mtl/")]
        self.assertEqual(stray, [])

    def test_a_finish_on_the_interface_repaints_a_zone_everywhere(self):
        """What a finish variant does: re-state a zone's material from the
        interface, stronger than the payload, and every face of that zone --
        every instanced screw -- takes it."""
        from pxr import Gf, Sdf, UsdShade

        self.stage.SetEditTarget(self.stage.GetRootLayer())
        root = self.stage.GetDefaultPrim()
        finish = root.GetVariantSets().AddVariantSet("finish")
        finish.AddVariant("green")
        finish.SetVariantSelection("green")
        zone = CadImport.material_name([0.8, 0.1, 0.1, 1.0])  # the screws' red
        with finish.GetVariantEditContext():
            shader = UsdShade.Shader(self.stage.OverridePrim(f"/product/mtl/{zone}/surface"))
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 1.0, 0.0))
        try:
            for screw in self._levels("Screw_M4").values():
                self.assertEqual(TestCadAsset._colors(self, screw.GetParent()), {(0.0, 1.0, 0.0)})
        finally:
            self.stage.GetRootLayer().Reload(True)  # the asset on disk is left as written

    def test_usds_validation_framework_finds_no_error(self):
        try:
            from pxr import UsdValidation
        except ImportError:
            self.skipTest("this USD has no validation framework (before 25.x)")
        validators = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        errors = UsdValidation.ValidationContext(validators).Validate(self.stage)
        self.assertEqual([str(e.GetMessage()) for e in errors if e.GetType() == UsdValidation.ValidationErrorType.Error], [])

    def test_omniverses_asset_validator_finds_no_failure(self):
        """NVIDIA's validator (the Omniverse reference; CI installs it): it caught
        the prototypes holder as an `over` holding no relationship target."""
        try:
            import omni.asset_validator as validator
        except ImportError:
            if os.environ.get("CI"):
                raise
            self.skipTest("omniverse-asset-validator is not installed")
        issues = list(validator.ValidationEngine().validate(self.interface).issues())
        failures = [i for i in issues if str(i.severity) in ("IssueSeverity.FAILURE", "IssueSeverity.ERROR")]
        self.assertEqual([f"{i.at}: {i.message}" for i in failures], [])


@unittest.skipUnless(_HAVE, "needs OpenCascade (pythontk[cad]) and pxr (pythontk[usd])")
class TestZUp(unittest.TestCase):
    """``up_axis="z"``: SimReady's frame, the same product."""

    @classmethod
    def setUpClass(cls):
        from test_cad_import import _build_fixture

        cls.out = _out_dir("z_up")
        step = _build_fixture(os.path.join(cls.out, "product.step"))
        cls.record_path = CadImport.convert(step, os.path.join(cls.out, "converted"), profiles=("realtime",))
        with open(cls.record_path, encoding="utf-8") as fh:
            cls.record = json.load(fh)
        cls.interface = UsdAsset.write(cls.record_path, up_axis="z")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def test_the_stage_states_z_up_and_the_product_stands_on_it(self):
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(self.interface)
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        paths = _node_paths(self.record)
        to_asset = np.diag([0.001, 0.001, 0.001, 1.0])  # the fixture is Z-up already
        for index, node in enumerate(self.record["nodes"]):
            if node["part"]:
                want = to_asset @ _record_world(self.record, index) @ np.linalg.inv(to_asset)
                np.testing.assert_allclose(_usd_world(stage.GetPrimAtPath(paths[index])), want, atol=1e-9)
        housing = next(stage.GetPrimAtPath(paths[i]) for i, n in enumerate(self.record["nodes"]) if n["part"] == "Housing")
        size = UsdGeom.Imageable(housing).ComputeLocalBound(Usd.TimeCode.Default(), "default").ComputeAlignedRange().GetSize()
        np.testing.assert_allclose([size[0], size[1], size[2]], [0.06, 0.04, 0.01], atol=1e-6)

    def test_each_frame_is_a_rotation_onto_the_assets_up_in_meters(self):
        cases = {
            ("z", "y"): [[1, 0, 0], [0, 0, 1], [0, -1, 0]],  # Z up onto Y up: y' = z, z' = -y
            ("y", "z"): [[1, 0, 0], [0, 0, -1], [0, 1, 0]],  # Y up onto Z up: z' = y, y' = -z
            ("y", "y"): np.eye(3),
            ("z", "z"): np.eye(3),
        }
        for (source, up), want in cases.items():
            frame = UsdAsset._frame(source, up)
            np.testing.assert_allclose(frame, 0.001 * np.array(want, float), atol=1e-15, err_msg=f"{source}->{up}")
            self.assertGreater(np.linalg.det(frame), 0, f"{source}->{up}")

    def test_an_unknown_up_axis_is_refused(self):
        with self.assertRaises(ValueError):
            UsdAsset.write(self.record_path, dst=os.path.join(self.out, "x"), up_axis="x")


@unittest.skipUnless(_HAVE, "needs OpenCascade (pythontk[cad]) and pxr (pythontk[usd])")
class TestPlacementColor(unittest.TestCase):
    """A color the record states on one placement alone, over its part's."""

    @classmethod
    def setUpClass(cls):
        from test_cad_import import _build_fixture

        cls.out = _out_dir("color")
        step = _build_fixture(os.path.join(cls.out, "product.step"))
        # Two profiles: the override is bound inside each level's variant.
        record_path = CadImport.convert(step, os.path.join(cls.out, "converted"), profiles=("realtime", "hero"))
        with open(record_path, encoding="utf-8") as fh:
            record = json.load(fh)
        cls.green = next(i for i, n in enumerate(record["nodes"]) if n["name"] == "Screw_M4_2")
        cls.blue_housing = next(i for i, n in enumerate(record["nodes"]) if n["part"] == "Housing")
        colored = copy.deepcopy(record)
        colored["nodes"][cls.green]["color"] = [0.0, 1.0, 0.0, 1.0]
        colored["nodes"][cls.blue_housing]["color"] = [1.0, 1.0, 0.0, 1.0]
        cls.record_path = os.path.join(os.path.dirname(record_path), "colored.cad.json")
        with open(cls.record_path, "w", encoding="utf-8") as fh:
            json.dump(colored, fh)
        cls.paths = _node_paths(colored)
        cls.nodes = colored["nodes"]
        cls.interface = UsdAsset.write(cls.record_path)
        # The same record, its color zones named as another backend would name
        # them: the part's own zone is found by its color, not its name.
        renamed = os.path.join(cls.out, "renamed")
        shutil.copytree(os.path.dirname(record_path), renamed)
        names = {}
        for folder, _, files in os.walk(renamed):
            for file in sorted(files):
                if file.endswith((".mtl", ".obj")):
                    path = os.path.join(folder, file)
                    with open(path, encoding="utf-8") as fh:
                        text = fh.read()
                    text = re.sub(
                        r"^(newmtl|usemtl) (cad_\w+)$",
                        lambda m: f"{m.group(1)} {names.setdefault(m.group(2), f'paint_{len(names)}')}",
                        text,
                        flags=re.M,
                    )
                    with open(path, "w", encoding="utf-8") as fh:
                        fh.write(text)
        cls.renamed_interface = UsdAsset.write(
            os.path.join(renamed, os.path.basename(cls.record_path)), dst=os.path.join(cls.out, "renamed_asset")
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def setUp(self):
        from pxr import Usd

        self.stage = Usd.Stage.Open(self.interface)

    def _by_node(self, index):
        return self.stage.GetPrimAtPath(self.paths[index])

    def test_the_placement_takes_its_own_color_and_is_not_instanced(self):
        screw = self._by_node(self.green)
        self.assertFalse(self.stage.GetPrimAtPath(f"{self.paths[self.green]}/Screw_M4/Screw_M4_LOD0").IsInstance())
        self.assertEqual(TestCadAsset._colors(self, screw), {(0.0, 1.0, 0.0)})

    def test_the_other_placements_keep_the_parts_color(self):
        others = [
            i for i, n in enumerate(self.nodes) if n["part"] == "Screw_M4" and i != self.green
        ]
        self.assertEqual(len(others), 3)
        for index in others:
            prim = self._by_node(index)
            self.assertTrue(self.stage.GetPrimAtPath(f"{self.paths[index]}/Screw_M4/Screw_M4_LOD0").IsInstance())
            self.assertEqual(TestCadAsset._colors(self, prim), {(0.8, 0.1, 0.1)})

    def test_the_parts_own_zone_is_found_by_its_color_whatever_it_is_named(self):
        from pxr import Usd

        stage = Usd.Stage.Open(self.renamed_interface)  # held: a temporary stage expires mid-read
        self.assertTrue(stage.GetPrimAtPath("/product/mtl/paint_0"))  # the backend's names are the zones
        self.assertEqual(TestCadAsset._colors(self, stage.GetPrimAtPath(self.paths[self.green])), {(0.0, 1.0, 0.0)})

    def test_a_face_with_its_own_color_keeps_it_under_a_placement_color(self):
        housing = self._by_node(self.blue_housing)
        self.assertEqual(TestCadAsset._colors(self, housing), {(1.0, 1.0, 0.0), (0.1, 0.3, 0.9)})


@unittest.skipUnless(_HAVE, "needs OpenCascade (pythontk[cad]) and pxr (pythontk[usd])")
class TestTwoReferences(unittest.TestCase):
    """One asset referenced twice in a scene: USD shares an instanced part's
    prototype between the references, so a binding inside it binds every
    reference to the zones of the first (2026-12-04 review: a finish on the
    second chair left its instanced screws the first chair's color). Each
    reference's faces wear its own zones. Added: 2026-12-09"""

    CHAIRS = ("Chair_01", "Chair_02")

    @classmethod
    def setUpClass(cls):
        from pxr import Usd, UsdGeom

        from test_cad_import import _build_fixture

        cls.out = _out_dir("twice")
        step = _build_fixture(os.path.join(cls.out, "product.step"))
        record_path = CadImport.convert(step, os.path.join(cls.out, "converted"), profiles=("realtime", "hero"))
        with open(record_path, encoding="utf-8") as fh:
            cls.record = json.load(fh)
        interface = UsdAsset.write(record_path)
        cls.scene = os.path.join(cls.out, "scene.usda")
        stage = Usd.Stage.CreateNew(cls.scene)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
        relative = os.path.relpath(interface, cls.out).replace("\\", "/")
        for chair in cls.CHAIRS:
            UsdGeom.Xform.Define(stage, f"/World/{chair}").GetPrim().GetReferences().AddReference(f"./{relative}")
        stage.GetRootLayer().Save()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def setUp(self):
        from pxr import Usd

        self.stage = Usd.Stage.Open(self.scene)

    def _bound(self, chair):
        """``{face set's path under the chair: the material it wears}``, every
        mesh or subset of the chair read through its instances."""
        from pxr import Usd, UsdGeom, UsdShade

        bound = {}
        top = self.stage.GetPrimAtPath(f"/World/{chair}")
        for p in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if not (p.IsA(UsdGeom.Mesh) or p.IsA(UsdGeom.Subset)):
                continue
            if p.IsA(UsdGeom.Mesh) and UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(p)):
                continue  # its subsets carry the bindings
            material, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
            bound[str(p.GetPath())[len(str(top.GetPath())):]] = str(material.GetPath()) if material else None
        return bound

    def test_each_reference_wears_its_own_zones(self):
        for chair in self.CHAIRS:
            with self.subTest(chair=chair):
                bound = self._bound(chair)
                self.assertTrue(bound)
                stray = {at: to for at, to in bound.items() if not (to or "").startswith(f"/World/{chair}/mtl/")}
                self.assertEqual(stray, {})

    def test_a_finish_on_one_reference_repaints_its_instances_alone(self):
        from pxr import Gf, Sdf, UsdShade

        zone = CadImport.material_name([0.8, 0.1, 0.1, 1.0])  # the screws' red
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        shader = UsdShade.Shader(self.stage.OverridePrim(f"/World/Chair_02/mtl/{zone}/surface"))
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 1.0, 0.0))
        screws = [
            f"{path[len('/product'):]}/Screw_M4"
            for index, path in _node_paths(self.record).items()
            if self.record["nodes"][index]["part"] == "Screw_M4"
        ]
        self.assertEqual(len(screws), 4)
        for chair, color in (("Chair_01", (0.8, 0.1, 0.1)), ("Chair_02", (0.0, 1.0, 0.0))):
            for screw in screws:
                with self.subTest(chair=chair, screw=screw):
                    prim = self.stage.GetPrimAtPath(f"/World/{chair}{screw}")
                    self.assertEqual(TestCadAsset._colors(self, prim), {color})

    def test_the_second_reference_stands_alone(self):
        """With the first reference deactivated, the second's faces still wear
        materials, its own."""
        self.stage.SetEditTarget(self.stage.GetSessionLayer())
        self.stage.GetPrimAtPath("/World/Chair_01").SetActive(False)
        bound = self._bound("Chair_02")
        self.assertTrue(bound)
        self.assertEqual({at: to for at, to in bound.items() if not (to or "").startswith("/World/Chair_02/mtl/")}, {})

    def test_no_shared_prototype_binds_outside_itself(self):
        """What makes a reference's look its own: a binding a prototype holds
        targets a prim inside it, or USD maps it for one reference alone. A
        part of one zone is still instanced; one of several is not."""
        from pxr import Usd

        prototypes = self.stage.GetPrototypes()
        self.assertTrue(prototypes)
        for prototype in prototypes:
            for p in Usd.PrimRange(prototype):
                for rel in p.GetRelationships():
                    for target in rel.GetTargets():
                        with self.subTest(at=str(p.GetPath()), rel=rel.GetName()):
                            self.assertTrue(target.HasPrefix(prototype.GetPath()), str(target))
        paths = _node_paths(self.record)
        for part, instanced in (("Screw_M4", True), ("Housing", False)):
            index = next(i for i, n in enumerate(self.record["nodes"]) if n["part"] == part)
            group = self.stage.GetPrimAtPath(f"/World/Chair_02{paths[index][len('/product'):]}/{part}")
            levels = [group] if group.IsInstance() or not group.GetChildren() else group.GetChildren()
            with self.subTest(part=part):
                self.assertTrue(levels)
                self.assertEqual({level.IsInstance() for level in levels}, {instanced})

    def test_usds_validation_framework_finds_no_error_in_the_scene(self):
        try:
            from pxr import UsdValidation
        except ImportError:
            self.skipTest("this USD has no validation framework (before 25.x)")
        validators = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        errors = UsdValidation.ValidationContext(validators).Validate(self.stage)
        self.assertEqual([str(e.GetMessage()) for e in errors if e.GetType() == UsdValidation.ValidationErrorType.Error], [])


def _reordered(record):
    """*record* with its parts reversed and every node's children in reverse
    order (parents still first): the same product, read in another order."""
    nodes = record["nodes"]
    children = {}
    for index, node in enumerate(nodes):
        children.setdefault(node["parent"], []).append(index)
    order = []

    def walk(parent):
        for index in reversed(children.get(parent, [])):
            order.append(index)
            walk(index)

    walk(None)
    remap = {old: new for new, old in enumerate(order)}
    out = copy.deepcopy(record)
    out["nodes"] = [dict(nodes[i], parent=None if nodes[i]["parent"] is None else remap[nodes[i]["parent"]]) for i in order]
    out["parts"] = list(reversed(out["parts"]))
    return out


@unittest.skipUnless(_HAVE, "needs OpenCascade (pythontk[cad]) and pxr (pythontk[usd])")
class TestIdentity(unittest.TestCase):
    """A prim path is what a later revision is matched by: it must depend on
    the record's identities alone, never on file order."""

    @classmethod
    def setUpClass(cls):
        from test_cad_import import _build_fixture

        cls.out = _out_dir("identity")
        step = _build_fixture(os.path.join(cls.out, "product.step"))
        cls.record_path = CadImport.convert(step, os.path.join(cls.out, "converted"), profiles=("realtime",))
        with open(cls.record_path, encoding="utf-8") as fh:
            cls.record = json.load(fh)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.out, ignore_errors=True)

    def _write(self, record, name):
        path = os.path.join(os.path.dirname(self.record_path), f"{name}.cad.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        from pxr import Usd

        stage = Usd.Stage.Open(UsdAsset.write(path, dst=os.path.join(self.out, name)))
        return {
            str(p.GetPath()): dict(p.GetCustomDataByKey("cad") or {}, name=p.GetDisplayName())
            for p in stage.Traverse()
            if p.GetCustomDataByKey("cad")
        }

    def test_a_prim_name_is_a_function_of_the_id_alone(self):
        self.assertEqual(UsdAsset._prim_name("Screw_M4"), "Screw_M4")  # a valid id stays as it is
        self.assertNotEqual(UsdAsset._prim_name("91274A118"), UsdAsset._prim_name("81274A118"))
        self.assertNotEqual(UsdAsset._prim_name("HX-100.2"), UsdAsset._prim_name("HX_100-2"))
        self.assertEqual(UsdAsset._prim_name("HX-100.2"), UsdAsset._prim_name("HX-100.2"))

    def test_the_same_product_read_in_another_order_keeps_every_path(self):
        first = self._write(self.record, "a")
        self.assertTrue(first)  # the comparison below compares something
        self.assertEqual(first, self._write(_reordered(self.record), "b"))

    def test_same_named_siblings_at_one_place_are_told_apart_by_part(self):
        """Two parts named alike at one placement are two things, not one twice."""
        nodes = [
            {"name": "asm", "parent": None, "part": "", "matrix": list(np.eye(4).ravel())},
            {"name": "Bracket", "parent": 0, "part": "Bracket_A", "matrix": list(np.eye(4).ravel())},
            {"name": "Bracket", "parent": 0, "part": "Bracket_B", "matrix": list(np.eye(4).ravel())},
        ]
        one = UsdAsset._node_paths({"nodes": nodes}, "product")
        two = UsdAsset._node_paths({"nodes": [nodes[0], nodes[2], nodes[1]]}, "product")
        self.assertEqual({one[1], one[2]}, {two[1], two[2]})  # file order moves no path
        self.assertEqual(one[1], two[2])

    def test_removing_one_of_same_named_placements_keeps_the_others(self):
        record = copy.deepcopy(self.record)
        screws = [n for n in record["nodes"] if n["part"] == "Screw_M4"]
        for node in screws:
            node["name"] = "Screw M4"  # unnamed instances take their part's name
        before = self._write(record, "same_names")
        removed = record["nodes"].index(screws[1])
        record["nodes"] = [
            dict(n, parent=None if n["parent"] is None else n["parent"] - (n["parent"] > removed))
            for i, n in enumerate(record["nodes"])
            if i != removed
        ]
        after = self._write(record, "one_removed")
        self.assertEqual(len(after), len(before) - 1)
        self.assertTrue(set(after) <= set(before), sorted(set(after) - set(before)))

    def test_part_numbers_that_sanitize_alike_stay_two_parts(self):
        record = copy.deepcopy(self.record)
        renames = {"Screw_M4": "91274A118", "Pin": "81274A118"}
        for part in record["parts"]:
            part["id"] = renames.get(part["id"], part["id"])
        for node in record["nodes"]:
            node["part"] = renames.get(node["part"], node["part"])
        facts = self._write(record, "numeric")
        self.assertEqual(sorted({f["part"] for f in facts.values() if f.get("part") in renames.values()}), sorted(renames.values()))

    def test_names_and_parts_use_usds_own_metadata(self):
        """Standards first: the record's name of each placement is USD's
        ``displayName`` (what Omniverse and USD tools show), and a placed part
        is kind ``subcomponent``, USD's kind for a meaningful part of a
        component asset."""
        from pxr import Kind, Usd

        self._write(self.record, "standard")
        stage = Usd.Stage.Open(os.path.join(self.out, "standard", "product.usda"))
        paths = _node_paths(self.record)
        for index, node in enumerate(self.record["nodes"]):
            prim = stage.GetPrimAtPath(paths[index])
            self.assertEqual(prim.GetDisplayName(), node["name"])
            kind = Usd.ModelAPI(prim).GetKind()
            self.assertEqual(kind, Kind.Tokens.subcomponent if node["part"] else "")

    def test_the_records_facts_ride_the_usd(self):
        from pxr import Usd

        facts = self._write(self.record, "facts")
        screw = next(f for f in facts.values() if f.get("part") == "Screw_M4")
        part = next(p for p in self.record["parts"] if p["id"] == "Screw_M4")
        self.assertEqual(screw.get("fingerprint"), part.get("fingerprint"))
        revised = copy.deepcopy(self.record)
        next(p for p in revised["parts"] if p["id"] == "Screw_M4")["revision"] = "C"
        screw = next(f for f in self._write(revised, "revised").values() if f.get("part") == "Screw_M4")
        self.assertEqual(screw.get("revision"), "C")
        self.assertEqual(screw["name"], next(n["name"] for n in self.record["nodes"] if n["part"] == "Screw_M4"))  # its displayName
        stage = Usd.Stage.Open(os.path.join(self.out, "facts", "product.usda"))  # held: its layer dies with it
        self.assertEqual(stage.GetRootLayer().customLayerData["cad"]["sha256"], self.record["source"]["sha256"])
        self.assertEqual(Usd.ModelAPI(stage.GetDefaultPrim()).GetAssetInfo()["name"], "product")


@unittest.skipUnless(UsdLayers.available(), "needs pxr (pythontk[usd])")
class TestRecordObj(unittest.TestCase):
    """A record's OBJ as any backend may write it: one part, one profile."""

    def setUp(self):
        self.out = _out_dir("record_obj")

    def tearDown(self):
        shutil.rmtree(self.out, ignore_errors=True)

    def _asset(self, faces, mtl):
        """The stage of an asset whose part's OBJ draws *faces* (OBJ lines
        after its five points and normals) beside the MTL of lines *mtl*."""
        from pxr import Usd

        points = [f"v {x} {y} 0" for x, y in ((0, 0), (1, 0), (1, 1), (0, 1), (2, 0))]
        with open(os.path.join(self.out, "plate.obj"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(["mtllib plate.mtl"] + points + ["vn 0 0 1"] * 5 + faces) + "\n")
        with open(os.path.join(self.out, "plate.mtl"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(mtl) + "\n")
        record = {
            "version": 1,
            "source": {"file": "plate.step", "format": "step", "unit": "mm", "sha256": "0" * 64, "up_axis": "z"},
            "profiles": [{"name": "realtime", "chord": 0.1, "angle": 0.5, "budget": 0}],
            "nodes": [{"name": "plate", "parent": None, "part": "plate", "matrix": list(np.eye(4).ravel())}],
            "parts": [
                {
                    "id": "plate", "name": "plate", "size": [2.0, 1.0, 0.0], "area": 1.5, "volume": 0.0,
                    "meshes": [{"profile": "realtime", "chord": 0.1, "path": "plate.obj", "triangles": 3, "vertices": 5}],
                }
            ],
        }
        path = os.path.join(self.out, "plate.cad.json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(record, fh)
        return Usd.Stage.Open(UsdAsset.write(path, dst=os.path.join(self.out, "asset")))

    @staticmethod
    def _subsets(stage):
        """``(mesh, its materialBind subsets)``, read through the placed instance."""
        from pxr import Usd, UsdGeom

        (mesh,) = [UsdGeom.Mesh(p) for p in stage.Traverse(Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
        return mesh, UsdGeom.Subset.GetGeomSubsets(mesh, UsdGeom.Tokens.face, "materialBind")

    def test_a_material_named_again_is_one_subset(self):
        """OBJ's ``usemtl`` switches the material, so a name met again is the
        same material (a writer names it again whenever it changes back):
        its faces are one subset, and the subsets stay a partition
        (2026-12-04 review: the later run replaced the earlier one's faces,
        which then wore nothing)."""
        from pxr import UsdGeom

        stage = self._asset(
            ["usemtl red", "f 1//1 2//2 3//3", "usemtl blue", "f 1//1 3//3 4//4", "usemtl red", "f 2//2 5//5 3//3"],
            ["newmtl red", "Kd 1 0 0", "d 1", "newmtl blue", "Kd 0 0 1", "d 1"],
        )
        mesh, subsets = self._subsets(stage)
        self.assertEqual({s.GetPrim().GetName(): sorted(s.GetIndicesAttr().Get()) for s in subsets}, {"red": [0, 1], "blue": [2]})
        valid, reason = UsdGeom.Subset.ValidateFamily(mesh, UsdGeom.Tokens.face, "materialBind")
        self.assertTrue(valid, reason)

    def test_a_material_name_that_is_no_identifier_binds_its_faces(self):
        """A backend's material names need not be USD identifiers: each zone's
        faces wear its material, of its MTL color, its own name the
        material's displayName (2026-12-04 review: the write raised)."""
        from pxr import UsdShade

        stage = self._asset(
            ["usemtl Steel, brushed", "f 1//1 2//2 3//3", "usemtl 1.4301", "f 1//1 3//3 4//4"],
            ["newmtl Steel, brushed", "Kd 1 0 0", "d 1", "newmtl 1.4301", "Kd 0 0 1", "d 1"],
        )
        _, subsets = self._subsets(stage)
        worn = {}
        for subset in subsets:
            material = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
            surface = material.ComputeSurfaceSource()[0]
            worn[material.GetPrim().GetDisplayName()] = list(surface.GetInput("diffuseColor").Get())
        self.assertEqual(worn, {"Steel, brushed": [1.0, 0.0, 0.0], "1.4301": [0.0, 0.0, 1.0]})

    def test_an_obj_of_a_layout_the_reader_does_not_read_is_refused(self):
        """The record's OBJ is read as CadImport writes it: triangles whose
        corners name a point and its own normal (``f a//a b//b c//c``).
        Quads, UV corners or shared normals are refused by the file's name,
        never read as other triangles (2026-12-04 review: three quads were
        read as four triangles of the wrong corners)."""
        for faces in (
            ["usemtl red"] + ["f 1//1 2//2 3//3 4//4"] * 3,
            ["usemtl red", "f 1/1/1 2/2/2 3/3/3"],
            ["usemtl red", "f 1//1 2//1 3//1"],
        ):
            with self.assertRaisesRegex(ValueError, "plate.obj", msg=faces):
                self._asset(faces, ["newmtl red", "Kd 1 0 0", "d 1"])

    def test_the_look_layer_adds_its_materials_over_the_root(self):
        """The geometry layer defines the root; the look layer only adds the
        zones' materials over it (2026-12-04 review: defining the materials'
        scope made the root a typeless def there)."""
        from pxr import Sdf

        self._asset(["usemtl red", "f 1//1 2//2 3//3"], ["newmtl red", "Kd 1 0 0", "d 1"])
        look = Sdf.Layer.FindOrOpen(os.path.join(self.out, "asset", "look.usda"))
        self.assertEqual(look.GetPrimAtPath("/plate").specifier, Sdf.SpecifierOver)
        self.assertEqual(look.GetPrimAtPath("/plate/mtl").specifier, Sdf.SpecifierDef)


@unittest.skipUnless(UsdLayers.available(), "needs pxr (pythontk[usd])")
class TestRefusals(unittest.TestCase):
    def _refused(self, nodes, parts=()):
        """True when a record of *nodes* and *parts* is refused before anything is written."""
        out = _out_dir("refuse_tree")
        try:
            path = os.path.join(out, "bad.cad.json")
            record = {
                "version": 1,
                "source": {"file": "bad.step", "format": "step", "unit": "mm", "sha256": "0" * 64, "up_axis": "z"},
                "profiles": [{"name": "realtime", "chord": 0.1, "angle": 0.5, "budget": 0}],
                "nodes": nodes,
                "parts": list(parts),
            }
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(record, fh)
            try:
                UsdAsset.write(path, dst=os.path.join(out, "asset"))
            except ValueError:
                return not os.path.isdir(os.path.join(out, "asset")) or not os.listdir(os.path.join(out, "asset"))
            return False
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_a_node_placing_a_part_the_record_lacks_is_refused(self):
        eye = list(np.eye(4).ravel())
        self.assertTrue(self._refused([{"name": "a", "parent": None, "part": "ghost", "matrix": eye}]))

    def test_parents_that_loop_are_refused(self):
        eye = list(np.eye(4).ravel())
        nodes = [
            {"name": "a", "parent": 1, "part": "", "matrix": eye},
            {"name": "b", "parent": 0, "part": "", "matrix": eye},
        ]
        self.assertTrue(self._refused(nodes))

    def test_a_record_of_another_version_is_refused(self):
        out = _out_dir("refuse")
        try:
            path = os.path.join(out, "old.cad.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"version": 0, "source": {}, "profiles": [], "nodes": [], "parts": []}, fh)
            with self.assertRaises(ValueError):
                UsdAsset.write(path)
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

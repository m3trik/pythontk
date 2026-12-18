# !/usr/bin/python
# coding=utf-8
"""One object and its data, in a written USD layer (``ptk.UsdObjects``), and the repairs of what a
writer samples needlessly (``ptk.UsdLayers``)."""

import os
import shutil
import tempfile
import unittest

import pythontk as ptk

try:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
except ImportError:
    Usd = None

SQUARE = [(-1.0, 0.0, -1.0), (1.0, 0.0, -1.0), (1.0, 0.0, 1.0), (-1.0, 0.0, 1.0)]


@unittest.skipIf(Usd is None, "pxr (usd-core) is not installed")
class UsdCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="usd_objects_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.path = os.path.join(self.tmp, "scene.usda")
        self.stage = Usd.Stage.CreateNew(self.path)
        UsdGeom.SetStageMetersPerUnit(self.stage, 0.01)
        UsdGeom.SetStageUpAxis(self.stage, UsdGeom.Tokens.z)

    def xform(self, path, at=(0.0, 0.0, 0.0), to=None):
        """An ``Xform`` standing at *at*; with *to*, moving there from frame 1 to 10."""
        op = UsdGeom.Xform.Define(self.stage, path).AddTranslateOp()
        if to is None:
            op.Set(Gf.Vec3d(*at))
        else:
            op.Set(Gf.Vec3d(*at), 1.0)
            op.Set(Gf.Vec3d(*to), 10.0)
        return self.stage.GetPrimAtPath(path)

    def mesh(self, path):
        mesh = UsdGeom.Mesh.Define(self.stage, path)
        mesh.CreatePointsAttr(SQUARE)
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 3, 2, 1])
        return mesh.GetPrim()

    def save(self):
        self.stage.GetRootLayer().Save()
        self.stage = None

    @staticmethod
    def types(stage):
        return {str(p.GetPath()): str(p.GetTypeName()) for p in stage.Traverse()}

    @staticmethod
    def world(stage, path, time=1.0):
        prim = stage.GetPrimAtPath(path)
        return tuple(UsdGeom.XformCache(time).GetLocalToWorldTransform(prim).ExtractTranslation())


class TestFold(UsdCase):
    """An object and its data in two prims where one can be both."""

    def test_a_mesh_takes_its_objects_place_and_keys(self):
        self.xform("/grp")
        self.xform("/grp/mover", to=(5.0, 0.0, 0.0))
        self.mesh("/grp/mover/mover")  # data named like its object
        self.xform("/grp/keep")  # holds two: no pair
        self.mesh("/grp/keep/a")
        self.mesh("/grp/keep/b")
        self.xform("/grp/own")
        UsdGeom.Xformable(self.mesh("/grp/own/m")).AddScaleOp().Set((2.0, 2.0, 2.0))  # placed within its object
        self.save()

        self.assertEqual(ptk.UsdObjects.fold(self.path), 1)
        stage = Usd.Stage.Open(self.path)
        types = self.types(stage)
        self.assertEqual(types["/grp/mover"], "Mesh")
        self.assertNotIn("/grp/mover/mover", types)
        self.assertEqual((types["/grp/keep"], types["/grp/own"], types["/grp/own/m"]), ("Xform", "Xform", "Mesh"))
        self.assertEqual(self.world(stage, "/grp/mover", 10.0), (5.0, 0.0, 0.0))
        stage = None
        self.assertEqual(ptk.UsdObjects.fold(self.path), 0)

    def test_a_light_and_a_camera_and_a_curve_are_folded_as_a_mesh_is(self):
        for name, schema in (("lamp", UsdLux.SphereLight), ("cam", UsdGeom.Camera), ("wire", UsdGeom.BasisCurves)):
            self.xform(f"/{name}", at=(1.0, 2.0, 3.0))
            schema.Define(self.stage, f"/{name}/{name}")
        self.save()
        self.assertEqual(ptk.UsdObjects.fold(self.path), 3)
        stage = Usd.Stage.Open(self.path)
        self.assertEqual(self.types(stage), {"/lamp": "SphereLight", "/cam": "Camera", "/wire": "BasisCurves"})
        self.assertEqual(self.world(stage, "/cam"), (1.0, 2.0, 3.0))

    def test_a_writer_that_names_its_data_has_that_alone_folded(self):
        """A group and the object in it look the same where a writer leaves out a transform that does nothing."""
        for name in ("pin", "group"):
            self.xform(f"/{name}")
            self.mesh(f"/{name}/held")
        self.save()
        self.assertEqual(ptk.UsdObjects.fold(self.path, ["/pin/held", "/none/held"]), 1)
        stage = Usd.Stage.Open(self.path)
        self.assertEqual(self.types(stage), {"/pin": "Mesh", "/group": "Xform", "/group/held": "Mesh"})

    def test_what_the_object_states_of_itself_stays(self):
        prim = self.xform("/crate")
        prim.CreateAttribute("userProperties:part", Sdf.ValueTypeNames.String).Set("A-1")
        prim.CreateAttribute("userProperties:shared", Sdf.ValueTypeNames.String).Set("object")
        UsdGeom.Imageable(prim).CreateVisibilityAttr().Set("invisible")
        data = self.mesh("/crate/crateData")
        data.CreateAttribute("userProperties:shared", Sdf.ValueTypeNames.String).Set("data")
        UsdGeom.Imageable(data).CreateVisibilityAttr().Set("inherited")  # says nothing
        self.save()
        self.assertEqual(ptk.UsdObjects.fold(self.path), 1)
        stage = Usd.Stage.Open(self.path)
        prim = stage.GetPrimAtPath("/crate")
        self.assertEqual(prim.GetAttribute("userProperties:part").Get(), "A-1")
        self.assertEqual(prim.GetAttribute("userProperties:shared").Get(), "object")
        self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(), "invisible")

    def test_two_that_hide_at_their_own_times_stay_two(self):
        shown = UsdGeom.Imageable(self.xform("/blink")).CreateVisibilityAttr()
        shown.Set("invisible", 1.0)
        shown.Set("inherited", 5.0)
        own = UsdGeom.Imageable(self.mesh("/blink/data")).CreateVisibilityAttr()
        own.Set("inherited", 1.0)
        own.Set("invisible", 7.0)
        self.save()
        self.assertEqual(ptk.UsdObjects.fold(self.path), 0)

    def test_what_points_into_the_data_points_at_where_it_is_now(self):
        self.xform("/obj")
        mesh = self.mesh("/obj/objShape")
        UsdGeom.Subset.CreateGeomSubset(UsdGeom.Mesh(mesh), "half", "face", [0], "materialBind")
        mesh.CreateRelationship("own:part").SetTargets(["/obj/objShape/half"])
        UsdGeom.Scope.Define(self.stage, "/sets").GetPrim().CreateRelationship("members").SetTargets(["/obj/objShape"])
        self.save()
        self.assertEqual(ptk.UsdObjects.fold(self.path), 1)
        stage = Usd.Stage.Open(self.path)

        def targets(prim, name):
            return [str(t) for t in stage.GetPrimAtPath(prim).GetRelationship(name).GetTargets()]

        self.assertEqual((targets("/sets", "members"), targets("/obj", "own:part")), (["/obj"], ["/obj/half"]))

    def test_a_package_is_refused_in_words_by_each_pass_that_edits_in_place(self):
        self.mesh("/obj")
        self.save()
        package = ptk.UsdzPackager.from_layer(self.path, os.path.join(self.tmp, "scene.usdz"))
        with open(package, "rb") as held:
            before = held.read()
        passes = {
            "fold": lambda: ptk.UsdObjects.fold(package),
            "mark": lambda: ptk.UsdObjects.mark(package, ["/obj"]),
            "set_orthographic": lambda: ptk.UsdObjects.set_orthographic(package, {"/obj": 2.0}),
            "set_skinning_methods": lambda: ptk.UsdObjects.set_skinning_methods(package, {"/obj": "classicLinear"}),
            "state_unit": lambda: ptk.UsdLayers.state_unit(package, 1.0),
            "number_uv_sets": lambda: ptk.UsdLayers.number_uv_sets(package),
            "collapse_static_xforms": lambda: ptk.UsdLayers.collapse_static_xforms(package),
            "pin_primvar_indices": lambda: ptk.UsdLayers.pin_primvar_indices(package),
            "hold_lone_samples": lambda: ptk.UsdLayers.hold_lone_samples(package),
            "mark_containers": lambda: ptk.UsdJoints.mark_containers(package, "made"),
            "unfold": lambda: ptk.UsdJoints.unfold(package, {}),
            "graft": lambda: ptk.UsdJoints.graft(self.path, package, {}),
            "drop_apparatus": lambda: ptk.UsdDelivery.drop_apparatus(package, section={"|obj": "control"}),
            "author_lod_variants": lambda: ptk.UsdLayers.author_lod_variants(package, []),
            "UsdLightPass.apply": lambda: ptk.UsdLightPass.apply(package, []),
        }
        for name, edit in passes.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, "cannot be written in place"):
                edit()
        with open(package, "rb") as held:
            self.assertEqual(held.read(), before)


class TestJoined(UsdCase):
    """An object with children is two prims in the file and one when a host imports it."""

    def pin(self):
        """``/grp/pin``, a mesh of two materials with a mesh, a light and a camera under it, each with one of its own."""
        red = UsdShade.Material.Define(self.stage, "/mtl/red")
        blue = UsdShade.Material.Define(self.stage, "/mtl/blue")
        self.xform("/grp")
        self.xform("/grp/pin", to=(5.0, 0.0, 0.0))
        data = self.mesh("/grp/pin/pin")
        UsdShade.MaterialBindingAPI.Apply(data).Bind(red)
        subset = UsdGeom.Subset.CreateGeomSubset(UsdGeom.Mesh(data), "clip", "face", [0], "materialBind")
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(blue)
        self.xform("/grp/pin/clip", at=(0.0, 1.0, 0.0))
        self.mesh("/grp/pin/clip/clipShape")
        self.xform("/grp/pin/clip/tip", at=(0.0, 1.0, 0.0))
        self.xform("/grp/pin/lamp", at=(0.0, 2.0, 0.0))
        UsdLux.SphereLight.Define(self.stage, "/grp/pin/lamp/lampShape").CreateIntensityAttr(7.0)
        self.xform("/grp/pin/lamp/shade")
        self.save()
        return ["/grp/pin/pin", "/grp/pin/clip/clipShape", "/grp/pin/lamp/lampShape"]

    def test_a_layer_that_states_none_needs_no_other(self):
        self.pin()
        self.assertIsNone(ptk.UsdObjects.joined(self.path))

    def test_each_marked_pair_reads_as_one_prim_with_its_children(self):
        shapes = self.pin()
        with open(self.path, "rb") as file:
            before = file.read()
        self.assertEqual(ptk.UsdObjects.mark(self.path, shapes + ["/grp/none"]), shapes)
        with open(self.path, "rb") as file:
            marked = file.read()
        self.assertNotEqual(before, marked)
        self.assertEqual(ptk.UsdObjects.pairs(self.path), {path.rpartition("/")[0]: path for path in shapes})

        joined = ptk.UsdObjects.joined(self.path, os.path.join(self.tmp, "read.usda"))
        with open(self.path, "rb") as file:
            self.assertEqual(file.read(), marked)  # the file itself is only read
        stage = Usd.Stage.Open(joined)
        types = self.types(stage)
        self.assertEqual(
            {p: t for p, t in types.items() if p.startswith("/grp") and t != "GeomSubset"},
            {
                "/grp": "Xform",
                "/grp/pin": "Mesh",
                "/grp/pin/clip": "Mesh",
                "/grp/pin/clip/tip": "Xform",
                "/grp/pin/lamp": "SphereLight",
                "/grp/pin/lamp/shade": "Xform",
            },
        )
        self.assertEqual(self.world(stage, "/grp/pin/clip/tip", 10.0), (5.0, 2.0, 0.0))
        pin = UsdGeom.Mesh(stage.GetPrimAtPath("/grp/pin"))
        self.assertEqual([tuple(p) for p in pin.GetPointsAttr().Get()], SQUARE)
        self.assertEqual(UsdLux.SphereLight(stage.GetPrimAtPath("/grp/pin/lamp")).GetIntensityAttr().Get(), 7.0)
        # The stage's own terms come with it: a layer's are never its sublayer's.
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 0.01)
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        # Read again, nothing is left to join.
        self.assertIsNone(ptk.UsdObjects.joined(joined))

    def test_its_materials_follow_and_a_subset_never_meets_a_child_of_its_name(self):
        shapes = self.pin()
        ptk.UsdObjects.mark(self.path, shapes)
        stage = Usd.Stage.Open(ptk.UsdObjects.joined(self.path))

        def material(prim):
            return str(UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0].GetPath())

        pin = stage.GetPrimAtPath("/grp/pin")
        self.assertEqual(material(pin), "/mtl/red")
        (subset,) = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Mesh(pin))
        self.assertEqual(material(subset.GetPrim()), "/mtl/blue")
        self.assertNotEqual(str(subset.GetPath()), "/grp/pin/clip")
        self.assertEqual(list(subset.GetIndicesAttr().Get()), [0])

    def test_a_file_the_data_names_is_found_from_the_joined_layer(self):
        os.makedirs(os.path.join(self.tmp, "tex"))
        sky = os.path.join(self.tmp, "tex", "sky.hdr")
        open(sky, "wb").close()
        self.xform("/sky")
        UsdLux.DomeLight.Define(self.stage, "/sky/skyShape").CreateTextureFileAttr().Set(Sdf.AssetPath("tex/sky.hdr"))
        self.xform("/sky/kid")
        self.xform("/lamp")
        UsdLux.RectLight.Define(self.stage, "/lamp/lampShape").CreateTextureFileAttr().Set(Sdf.AssetPath("./tex/gone.png"))
        self.xform("/lamp/kid")
        self.save()
        ptk.UsdObjects.mark(self.path, ["/sky/skyShape", "/lamp/lampShape"])
        elsewhere = os.path.join(self.tmp, "elsewhere")
        os.makedirs(elsewhere)
        joined = ptk.UsdObjects.joined(self.path, os.path.join(elsewhere, "joined.usdc"))
        stage = Usd.Stage.Open(joined)
        named = stage.GetPrimAtPath("/sky").GetAttribute("inputs:texture:file").Get()
        self.assertTrue(named.resolvedPath and os.path.samefile(named.resolvedPath, sky), named)
        gone = stage.GetPrimAtPath("/lamp").GetAttribute("inputs:texture:file").Get()  # no such file: its folder stands
        self.assertEqual(os.path.normcase(os.path.normpath(gone.path)), os.path.normcase(os.path.join(self.tmp, "tex", "gone.png")))

    def test_a_package_is_read_through_too(self):
        shapes = self.pin()
        ptk.UsdObjects.mark(self.path, shapes)
        package = ptk.UsdzPackager.from_layer(self.path, os.path.join(self.tmp, "scene.usdz"))
        stage = Usd.Stage.Open(ptk.UsdObjects.joined(package))
        self.assertEqual(stage.GetPrimAtPath("/grp/pin").GetTypeName(), "Mesh")

    def test_data_that_stands_or_hides_apart_from_its_object_stays_a_prim_of_its_own(self):
        self.xform("/moved")
        UsdGeom.Xformable(self.mesh("/moved/data")).AddScaleOp().Set((2.0, 2.0, 2.0))
        self.xform("/moved/child")
        self.xform("/hidden")
        UsdGeom.Imageable(self.mesh("/hidden/data")).CreateVisibilityAttr().Set("invisible")
        self.xform("/hidden/child")
        self.save()
        ptk.UsdObjects.mark(self.path, ["/moved/data", "/hidden/data"])
        self.assertIsNone(ptk.UsdObjects.joined(self.path))
        # An application that hides the two apart takes the hidden one whole, and hides the data itself.
        self.assertEqual(ptk.UsdObjects.pairs(self.path), {})
        self.assertEqual(ptk.UsdObjects.pairs(self.path, hidden=True), {"/hidden": "/hidden/data"})
        stage = Usd.Stage.Open(ptk.UsdObjects.joined(self.path, hidden=True))
        self.assertEqual(stage.GetPrimAtPath("/hidden").GetTypeName(), "Mesh")
        self.assertEqual(UsdGeom.Imageable(stage.GetPrimAtPath("/hidden/child")).ComputeVisibility(), "inherited")

    def circle(self, path, y=0.0, width=1.0):
        """A shape prim as a host's USD writer writes a curve shape: a NurbsCurves of one curve, a constant width."""
        curve = UsdGeom.NurbsCurves.Define(self.stage, path)
        points = [(1.0, y, 0.0), (0.0, y, 1.0), (-1.0, y, 0.0), (0.0, y, -1.0)]
        curve.CreatePointsAttr(points)
        curve.CreateCurveVertexCountsAttr([4])
        curve.CreateOrderAttr([2])
        curve.CreateKnotsAttr([0.0, 0.0, 1.0, 2.0, 3.0, 3.0])
        curve.CreateRangesAttr([Gf.Vec2d(0.0, 3.0)])
        curve.CreateExtentAttr(UsdGeom.Curves.ComputeExtent(points, [width]))
        curve.CreateWidthsAttr([width])
        curve.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        return curve.GetPrim()

    def test_an_objects_several_curves_read_as_one_prim_of_them_all(self):
        """A rig's control drawn by several curves (a cube: twelve) is one prim per curve beside its children, and a
        host landed one object per curve beside the one that moves: a click on the control picked one of its edges.
        Fixed: 2026-12-14"""
        self.xform("/ctl", to=(5.0, 0.0, 0.0))
        shapes = [self.circle(f"/ctl/ctlShape{i or ''}", y=float(i)) for i in range(3)]
        self.xform("/ctl/kid", at=(0.0, 1.0, 0.0))
        self.xform("/lone")
        lone = [self.circle(f"/lone/loneShape{i or ''}") for i in range(2)]
        self.save()
        ptk.UsdObjects.mark(self.path, [str(p.GetPath()) for p in shapes + lone])

        stage = Usd.Stage.Open(ptk.UsdObjects.joined(self.path))
        self.assertEqual(self.types(stage), {"/ctl": "NurbsCurves", "/ctl/kid": "Xform", "/lone": "NurbsCurves"})
        ctl = UsdGeom.NurbsCurves(stage.GetPrimAtPath("/ctl"))
        self.assertEqual(list(ctl.GetCurveVertexCountsAttr().Get()), [4, 4, 4])
        self.assertEqual(list(ctl.GetOrderAttr().Get()), [2, 2, 2])
        self.assertEqual(len(ctl.GetKnotsAttr().Get()), 18)
        self.assertEqual(len(ctl.GetRangesAttr().Get()), 3)
        self.assertEqual([p[1] for p in ctl.GetPointsAttr().Get()], [0.0] * 4 + [1.0] * 4 + [2.0] * 4)
        self.assertEqual(list(ctl.GetWidthsAttr().Get()), [1.0])  # stated once for all
        low, high = ctl.GetExtentAttr().Get()
        self.assertEqual((low[1], high[1]), (-0.5, 2.5))
        self.assertEqual(self.world(stage, "/ctl/kid", 10.0), (5.0, 1.0, 0.0))
        self.assertEqual(len(UsdGeom.NurbsCurves(stage.GetPrimAtPath("/lone")).GetCurveVertexCountsAttr().Get()), 2)
        # No one prim of the file is such an object's data.
        self.assertEqual(ptk.UsdObjects.pairs(self.path), {})

    def test_several_curves_that_one_prim_cannot_state_stay_apart(self):
        self.xform("/kinds")
        self.circle("/kinds/a")
        UsdGeom.BasisCurves.Define(self.stage, "/kinds/b").CreateCurveVertexCountsAttr([2])
        self.xform("/widths")
        self.circle("/widths/a")
        self.circle("/widths/b", width=2.0)  # a value stated once for all, and not alike
        self.xform("/hides")
        self.circle("/hides/a")
        UsdGeom.Imageable(self.circle("/hides/b")).CreateVisibilityAttr().Set("invisible")
        self.xform("/moves")
        self.circle("/moves/a")
        UsdGeom.NurbsCurves(self.circle("/moves/b")).GetPointsAttr().Set([(0.0, 0.0, 0.0)] * 4, 2.0)
        self.xform("/bound")  # one prim binds one material
        for name, material in (("a", "/mtl/red"), ("b", "/mtl/blue")):
            UsdShade.MaterialBindingAPI.Apply(self.circle(f"/bound/{name}")).Bind(UsdShade.Material.Define(self.stage, material))
        self.save()
        groups = ("kinds", "widths", "hides", "moves", "bound")
        ptk.UsdObjects.mark(self.path, [f"/{o}/{s}" for o in groups for s in "ab"])
        self.assertIsNone(ptk.UsdObjects.joined(self.path, hidden=True))

    def test_an_object_written_as_a_skel_root_over_its_data_is_named_and_left_two(self):
        """UsdSkel applies blend shapes under a ``SkelRoot`` alone, so a host joins the two after its import."""
        from pxr import UsdSkel

        UsdSkel.Root.Define(self.stage, "/shaped").AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0))
        self.mesh("/shaped/body")
        UsdSkel.Root.Define(self.stage, "/hidden")
        UsdGeom.Imageable(self.mesh("/hidden/body")).CreateVisibilityAttr().Set("invisible")
        self.xform("/plain")
        self.mesh("/plain/body")
        self.xform("/plain/child")
        self.save()
        ptk.UsdObjects.mark(self.path, ["/shaped/body", "/hidden/body", "/plain/body"])
        self.assertEqual(ptk.UsdObjects.skel_pairs(self.path), {"/shaped": "/shaped/body"})
        self.assertEqual(ptk.UsdObjects.pairs(self.path), {"/plain": "/plain/body"})
        stage = Usd.Stage.Open(ptk.UsdObjects.joined(self.path))
        self.assertEqual(stage.GetPrimAtPath("/shaped").GetTypeName(), "SkelRoot")


class TestStaticSamples(UsdCase):
    """What a writer samples at every frame though it never changes (``ptk.UsdLayers``)."""

    def test_a_transform_that_never_moves_is_held(self):
        op = UsdGeom.Xform.Define(self.stage, "/still").AddTranslateOp()
        for frame in range(1, 6):
            op.Set(Gf.Vec3d(1.0, 2.0, 3.0 + 1e-6 * frame), float(frame))
        self.xform("/moves", to=(5.0, 0.0, 0.0))
        self.save()
        self.assertEqual(ptk.UsdLayers.collapse_static_xforms(self.path), 1)
        stage = Usd.Stage.Open(self.path)
        still = stage.GetPrimAtPath("/still").GetAttribute("xformOp:translate")
        self.assertEqual(still.GetNumTimeSamples(), 0)
        self.assertAlmostEqual(still.Get()[2], 3.0, places=4)
        self.assertEqual(stage.GetPrimAtPath("/moves").GetAttribute("xformOp:translate").GetNumTimeSamples(), 2)

    def test_one_orientation_spelled_two_ways_and_a_lone_sample_are_still(self):
        turn = UsdGeom.Xform.Define(self.stage, "/turn").AddRotateXYZOp()
        for frame, degrees in ((1, 180.0), (2, -180.0), (3, 179.99999)):
            turn.Set(Gf.Vec3f(degrees, 0.0, 90.0), float(frame))
        UsdGeom.Xform.Define(self.stage, "/once").AddTranslateOp().Set(Gf.Vec3d(1.0, 2.0, 3.0), 1.0)
        self.save()
        self.assertEqual(ptk.UsdLayers.collapse_static_xforms(self.path), 2)

    def test_distance_is_judged_in_meters_under_the_parents_scale(self):
        """A child of a moving parent: the same numbers are noise or a slide by the stage's unit and what scales them."""
        cases = (  # (meters per unit, the parent's scale, how far in the child's own numbers, held)
            (0.01, 1.0, 1.22e-4, True),  # 1.2 micrometers
            (0.01, 1.0, 0.5, False),  # 5 mm
            (1.0, 1.0, 2e-6, True),  # 2 micrometers
            (1.0, 1.0, 1e-3, False),  # 1 mm
            (0.01, 100.0, 1.22e-4, False),  # 0.12 mm
        )
        self.stage = None
        for number, (meters, scale, far, held) in enumerate(cases):
            with self.subTest(meters=meters, scale=scale, far=far):
                path = os.path.join(self.tmp, f"unit{number}.usda")
                stage = Usd.Stage.CreateNew(path)
                UsdGeom.SetStageMetersPerUnit(stage, meters)
                parent = UsdGeom.Xform.Define(stage, "/parent")
                parent.AddScaleOp().Set(Gf.Vec3f(scale, scale, scale))
                slide = parent.AddTranslateOp()
                own = UsdGeom.Xform.Define(stage, "/parent/child").AddTranslateOp()
                for frame, side in ((1, -0.5), (2, 0.5), (3, 0.0)):
                    slide.Set(Gf.Vec3d(float(frame), 0.0, 0.0), float(frame))
                    own.Set(Gf.Vec3d(side * far, 0.25, 0.0), float(frame))
                stage.GetRootLayer().Save()
                stage = None
                self.assertEqual(ptk.UsdLayers.collapse_static_xforms(path), int(held))

    def test_an_index_array_written_at_one_time_alone_is_read_at_the_default_too(self):
        def primvar(path):
            api = UsdGeom.PrimvarsAPI(self.mesh(path))
            made = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
            made.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
            return made

        primvar("/split").SetIndices([0, 1, 2, 3], 1.0)
        primvar("/whole").SetIndices([3, 2, 1, 0])
        varies = primvar("/varies")
        varies.SetIndices([0, 1, 2, 3], 1.0)
        varies.SetIndices([3, 2, 1, 0], 2.0)
        self.save()
        with self.assertLogs("pythontk", "WARNING") as said:
            self.assertEqual(ptk.UsdLayers.pin_primvar_indices(self.path), 1)
        self.assertIn("1 primvar", said.output[0])
        stage = Usd.Stage.Open(self.path)
        read = {
            path: UsdGeom.PrimvarsAPI(stage.GetPrimAtPath(path)).GetPrimvar("st").GetIndicesAttr().Get()
            for path in ("/split", "/whole", "/varies")
        }
        self.assertEqual(list(read["/split"]), [0, 1, 2, 3])
        self.assertEqual(list(read["/whole"]), [3, 2, 1, 0])
        self.assertIsNone(read["/varies"])

    def test_an_attribute_sampled_once_holds_that_value_for_all_time(self):
        """A sparse writer's lone sample (an attribute it samples that never
        changes) becomes the default, as a writer's own static-single-sample
        option writes it; two samples, and a default alone, stay. Added: 2026-12-09"""
        mesh = UsdGeom.Mesh(self.mesh("/still"))
        points = mesh.GetPointsAttr()
        lone = [tuple(p) for p in points.Get()]
        points.Clear()
        points.Set(lone, 1.0)
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("map1", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        uv.Set([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 1.0)
        uv.SetIndices([0, 1, 2, 3], 1.0)
        moves = UsdGeom.Xform.Define(self.stage, "/moves").AddTranslateOp()
        moves.Set(Gf.Vec3d(0.0, 0.0, 0.0), 1.0)
        moves.Set(Gf.Vec3d(1.0, 0.0, 0.0), 2.0)
        self.save()
        self.assertEqual(ptk.UsdLayers.hold_lone_samples(self.path), 3)
        stage = Usd.Stage.Open(self.path)
        still = UsdGeom.Mesh(stage.GetPrimAtPath("/still"))
        self.assertEqual(still.GetPointsAttr().GetNumTimeSamples(), 0)
        self.assertEqual([tuple(p) for p in still.GetPointsAttr().Get()], lone)
        primvar = UsdGeom.PrimvarsAPI(still).GetPrimvar("map1")
        self.assertEqual(list(primvar.GetIndicesAttr().Get()), [0, 1, 2, 3])
        self.assertEqual(len(primvar.ComputeFlattened()), 4)
        self.assertEqual(stage.GetPrimAtPath("/moves").GetAttribute("xformOp:translate").GetNumTimeSamples(), 2)
        self.assertEqual(ptk.UsdLayers.hold_lone_samples(self.path), 0)

    def test_a_lone_sample_beside_an_authored_default_stays(self):
        """A reader at the default time already finds the default: the pass leaves both as written. Added: 2026-12-09"""
        points = UsdGeom.Mesh(self.mesh("/held")).GetPointsAttr()
        points.Set([(0.0, 0.0, 0.0)] * 4, 1.0)
        self.save()
        self.assertEqual(ptk.UsdLayers.hold_lone_samples(self.path), 0)
        stage = Usd.Stage.Open(self.path)
        points = stage.GetPrimAtPath("/held").GetAttribute("points")
        self.assertEqual([tuple(p) for p in points.Get()], SQUARE)
        self.assertEqual(points.GetNumTimeSamples(), 1)


class TestWriterRepairs(UsdCase):
    """What a writer states wrong, stated right (``ptk.UsdLayers``, ``ptk.UsdObjects``, ``ptk.UsdJoints``)."""

    def test_the_unit_its_values_are_in(self):
        self.save()
        self.assertTrue(ptk.UsdLayers.state_unit(self.path, 0.0253999997))  # an inch as a 32-bit float
        stage = Usd.Stage.Open(self.path)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 0.0254)
        stage = None
        self.assertFalse(ptk.UsdLayers.state_unit(self.path, 0.0254))

    def test_an_orthographic_camera_whichever_prim_holds_it(self):
        flat = UsdGeom.Camera.Define(self.stage, "/flat")
        flat.CreateHorizontalApertureAttr().Set(36.0, 1.0)
        self.xform("/held")
        UsdGeom.Camera.Define(self.stage, "/held/lens")
        self.xform("/held/other")
        self.save()
        ptk.UsdObjects.mark(self.path, ["/held/lens"])
        self.assertEqual(ptk.UsdObjects.set_orthographic(self.path, {"/flat": 7.5, "/held": 3.0, "/none": 1.0}), 2)
        stage = Usd.Stage.Open(self.path)
        for path, width in (("/flat", 7.5), ("/held/lens", 3.0)):
            camera = UsdGeom.Camera(stage.GetPrimAtPath(path))
            self.assertEqual(camera.GetProjectionAttr().Get(), "orthographic")
            self.assertEqual(camera.GetHorizontalApertureAttr().Get(1.0), width)  # no sample outranks it
            self.assertEqual(camera.GetVerticalApertureAttr().Get(), width)

    def test_a_skins_method_is_its_meshs_whichever_prim_that_is(self):
        self.mesh("/skin")
        self.xform("/held")
        self.mesh("/held/arm")  # another object's
        self.mesh("/held/skinData")
        self.save()
        ptk.UsdObjects.mark(self.path, ["/held/skinData"])
        methods = {"/skin": "dualQuaternion", "/held": "classicLinear", "/none": "classicLinear"}
        self.assertEqual(ptk.UsdObjects.set_skinning_methods(self.path, methods), 2)
        self.assertEqual(
            ptk.UsdLayers.skinning_methods(self.path), {"/skin": "dualQuaternion", "/held/skinData": "classicLinear"}
        )

    def test_a_skeleton_that_only_holds_its_joints_is_marked(self):
        from pxr import UsdSkel

        self.xform("/rig")
        self.xform("/said")
        for path in ("/rig/bones", "/rig/placed", "/said/bones", "/alone"):
            UsdSkel.Skeleton.Define(self.stage, path)
        UsdGeom.Xformable(self.stage.GetPrimAtPath("/rig/placed")).AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))
        self.stage.GetPrimAtPath("/said/bones").SetCustomDataByKey("app:made", False)
        self.save()
        self.assertEqual(ptk.UsdJoints.mark_containers(self.path, "app:made"), 1)
        stage = Usd.Stage.Open(self.path)
        self.assertTrue(stage.GetPrimAtPath("/rig/bones").GetCustomDataByKey("app:made"))
        stage = None
        self.assertEqual(ptk.UsdJoints.mark_containers(self.path, "app:made"), 0)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.joints`` -- ``UsdJoints``, what hangs on a joint of a
written USD layer. Its paths need ``pxr`` (the ``pythontk[usd]`` extra, or a host's own) and
skip without it; ``test_usd_layers`` fails under CI where it is missing.
"""

import os
import shutil
import unittest

import pythontk as ptk

_HAVE = ptk.UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))
TIMES = (1.0, 2.0, 3.0)


def _out_dir(name):
    path = os.path.join(_HERE, "temp_tests", f"usd_joints_{name}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class JointsCase(unittest.TestCase):
    """A prop's two joints under a moved group: ``base`` turns, ``arm`` stands out from it and slides."""

    def setUp(self):
        from pxr import Gf

        self.dir = _out_dir(self._testMethodName)
        self.locals = {
            "base": {t: Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 30 * (t - 1))) for t in TIMES},
            "arm": {t: Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 5 + t, 0)) for t in TIMES},
        }

    def stage(self, name):
        """A new layer's stage: ``/Prop`` standing at (3, 0, 0), and the layer's path."""
        from pxr import Gf, Usd, UsdGeom

        path = os.path.join(self.dir, name)
        stage = Usd.Stage.CreateNew(path)
        stage.SetStartTimeCode(TIMES[0])
        stage.SetEndTimeCode(TIMES[-1])
        root = UsdGeom.Xform.Define(stage, "/Prop")
        root.AddTranslateOp().Set(Gf.Vec3d(3, 0, 0))
        return stage, path

    def skeleton(self, stage, path="/Prop/base"):
        """The joints as an exporter writes them: one ``Skeleton`` at *path*, its ``SkelAnimation`` under it."""
        from pxr import Gf, UsdSkel, Vt

        stage.GetPrimAtPath("/Prop").SetTypeName("SkelRoot")
        skeleton = UsdSkel.Skeleton.Define(stage, path)
        joints = Vt.TokenArray(["base", "base/arm"])
        rest = Vt.Matrix4dArray([self.locals["base"][1.0], self.locals["arm"][1.0]])
        skeleton.CreateJointsAttr(joints)
        skeleton.CreateRestTransformsAttr(rest)
        skeleton.CreateBindTransformsAttr(rest)
        motion = UsdSkel.Animation.Define(stage, path + "/Animation")
        motion.CreateJointsAttr(joints)
        for t in TIMES:
            motion.SetTransforms(Vt.Matrix4dArray([self.locals["base"][t], self.locals["arm"][t]]), t)
        motion.SetTransforms(rest)
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([motion.GetPath()])
        self.assertTrue(Gf.IsClose(motion.GetTransforms(2.0)[0], self.locals["base"][2.0], 1e-6), "the fixture")
        return skeleton

    def cube(self, stage, path, ops=()):
        from pxr import UsdGeom

        mesh = UsdGeom.Mesh.Define(stage, path)
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([3])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2])
        for op, value in ops:
            getattr(mesh, f"Add{op}Op")().Set(value)
        return mesh

    def arm_in_prop(self, t):
        return self.locals["arm"][t] * self.locals["base"][t]

    def assertStands(self, path, prim, places, message=""):
        """*prim* of the layer at *path* stands at each of *places* (``{time: world matrix}``)."""
        from pxr import Usd, UsdGeom

        stage = Usd.Stage.Open(path)
        for t, place in places.items():
            world = UsdGeom.Xformable(stage.GetPrimAtPath(prim)).ComputeLocalToWorldTransform(t)
            for i in range(4):
                for j in range(4):
                    self.assertAlmostEqual(world[i][j], place[i][j], 5, f"{prim} at {t} {message}")

    def shape(self, path):
        from pxr import Usd

        stage = Usd.Stage.Open(path)
        return {str(p.GetPath()): p.GetTypeName() for p in stage.TraverseAll()}


class TestUnfold(JointsCase):
    """A tree that skins nothing is the hierarchy its joints are."""

    def rigid(self, skeleton="/Prop/base"):
        """The prop as a writer that bakes a joint's children beside the skeleton leaves it: a shade riding the
        arm, a bulb on it that also turns by itself, and a lid a relationship names."""
        from pxr import Gf, UsdGeom

        stage, path = self.stage("rigid.usda")
        self.skeleton(stage, skeleton)
        self.offset = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, 2))
        shade = self.cube(stage, "/Prop/shade")
        op = shade.AddTransformOp()
        bulb = self.cube(stage, "/Prop/bulb")
        turn = bulb.AddTransformOp()
        self.bulb = {}
        for t in TIMES:
            op.Set(self.offset * self.arm_in_prop(t), t)
            self.bulb[t] = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), 20 * t)) * self.arm_in_prop(t)
            turn.Set(self.bulb[t], t)
        op.Set(self.offset * self.arm_in_prop(1.0))
        turn.Set(self.bulb[1.0])
        UsdGeom.Scope.Define(stage, "/Prop/sets").GetPrim().CreateRelationship("members").SetTargets(["/Prop/shade"])
        stage.GetRootLayer().Save()
        return path

    def test_each_joint_is_a_transform_with_its_parts_under_it(self):
        from pxr import Gf, Usd, UsdGeom

        path = self.rigid()
        moved = ptk.UsdJoints.unfold(path, {"/Prop/base": {"/Prop/shade": "arm", "/Prop/bulb": "base/arm"}})
        joints = {"/Prop/base/base": "/Prop/base", "/Prop/base/base/arm": "/Prop/base/arm"}
        self.assertEqual(moved, {"/Prop/shade": "/Prop/base/arm/shade", "/Prop/bulb": "/Prop/base/arm/bulb", **joints})
        self.assertEqual(
            self.shape(path),
            {
                "/Prop": "Xform",
                "/Prop/base": "Xform",
                "/Prop/base/arm": "Xform",
                "/Prop/base/arm/shade": "Mesh",
                "/Prop/base/arm/bulb": "Mesh",
                "/Prop/sets": "Scope",
            },
        )
        prop = Gf.Matrix4d().SetTranslate(Gf.Vec3d(3, 0, 0))
        self.assertStands(path, "/Prop/base", {t: self.locals["base"][t] * prop for t in TIMES})
        self.assertStands(path, "/Prop/base/arm", {t: self.arm_in_prop(t) * prop for t in TIMES})
        self.assertStands(path, "/Prop/base/arm/shade", {t: self.offset * self.arm_in_prop(t) * prop for t in TIMES})
        self.assertStands(path, "/Prop/base/arm/bulb", {t: self.bulb[t] * prop for t in TIMES})

        stage = Usd.Stage.Open(path)
        shade = UsdGeom.Xformable(stage.GetPrimAtPath("/Prop/base/arm/shade"))
        self.assertEqual(shade.GetTimeSamples(), [], "what only rode its joint holds still under it")
        self.assertEqual(len(UsdGeom.Xformable(stage.GetPrimAtPath("/Prop/base/arm/bulb")).GetTimeSamples()), 3)
        ops = {op.GetOpName(): op.GetNumTimeSamples() for op in UsdGeom.Xformable(stage.GetPrimAtPath("/Prop/base")).GetOrderedXformOps()}
        self.assertEqual(ops, {"xformOp:translate": 0, "xformOp:orient": 3, "xformOp:scale": 0}, "sampled where it moves")
        members = stage.GetPrimAtPath("/Prop/sets").GetRelationship("members").GetTargets()
        self.assertEqual([str(m) for m in members], ["/Prop/base/arm/shade"], "what named the part names it still")

    def test_a_root_joint_stands_beside_a_skeleton_of_another_name(self):
        from pxr import Gf

        path = self.rigid("/Prop/Armature")
        ptk.UsdJoints.unfold(path, {"/Prop/Armature": {"/Prop/shade": "arm"}})
        shape = self.shape(path)
        self.assertEqual((shape["/Prop/base"], shape["/Prop/base/arm/shade"], "/Prop/Armature" in shape), ("Xform", "Mesh", False))
        prop = Gf.Matrix4d().SetTranslate(Gf.Vec3d(3, 0, 0))
        self.assertStands(path, "/Prop/bulb", {t: self.bulb[t] * prop for t in TIMES}, "a part it was not told of stays")

    def test_a_part_named_as_a_joint_is_or_standing_under_the_skeleton_moves_all_the_same(self):
        from pxr import Gf, UsdGeom

        stage, path = self.stage("named.usda")
        self.skeleton(stage, "/Prop/Armature")
        self.cube(stage, "/Prop/base")  # beside the skeleton, named as its root joint is
        self.cube(stage, "/Prop/Armature/lamp", [("Translate", Gf.Vec3d(0, 0, 2))])  # under the skeleton itself
        UsdGeom.Scope.Define(stage, "/Prop/notes")  # takes no transform: nothing to hang
        stage.GetRootLayer().Save()
        del stage
        moved = ptk.UsdJoints.unfold(
            path, {"/Prop/Armature": {"/Prop/base": "base", "/Prop/Armature/lamp": "base/arm", "/Prop/notes": "base"}}
        )
        joints = {"/Prop/Armature/base": "/Prop/base", "/Prop/Armature/base/arm": "/Prop/base/arm"}
        self.assertEqual(moved, {"/Prop/base": "/Prop/base/base", "/Prop/Armature/lamp": "/Prop/base/arm/lamp", **joints})
        self.assertEqual(
            self.shape(path),
            {
                "/Prop": "Xform",
                "/Prop/base": "Xform",
                "/Prop/base/base": "Mesh",
                "/Prop/base/arm": "Xform",
                "/Prop/base/arm/lamp": "Mesh",
                "/Prop/notes": "Scope",
            },
        )
        prop = Gf.Matrix4d().SetTranslate(Gf.Vec3d(3, 0, 0))
        self.assertStands(path, "/Prop/base", {t: self.locals["base"][t] * prop for t in TIMES}, "the joint, by its name")
        self.assertStands(path, "/Prop/base/base", {t: prop for t in TIMES}, "the part, where it stood")
        lamp = Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, 0, 2)) * prop
        self.assertStands(path, "/Prop/base/arm/lamp", {t: lamp for t in TIMES}, "where it stood")

    def test_a_skins_skeleton_is_left_alone(self):
        from pxr import Usd, UsdSkel

        path = self.rigid()
        stage = Usd.Stage.Open(path)
        hose = self.cube(stage, "/Prop/hose")
        binding = UsdSkel.BindingAPI.Apply(hose.GetPrim())
        binding.CreateJointIndicesPrimvar(True, 1).Set([0])
        binding.CreateJointWeightsPrimvar(True, 1).Set([1.0])
        binding.CreateSkeletonRel().SetTargets(["/Prop/base"])
        stage.GetRootLayer().Save()
        self.assertEqual(ptk.UsdJoints.skinned(path), ["/Prop/base"])
        self.assertEqual(ptk.UsdJoints.skins(path), {"/Prop/hose": "/Prop/base"})
        before = open(path).read()
        self.assertEqual(ptk.UsdJoints.unfold(path, {"/Prop/base": {"/Prop/shade": "arm"}}), {})
        self.assertEqual(open(path).read(), before)


class TestGraft(JointsCase):
    """What rides a skin's tree is set beside the skeleton, standing and showing where it did."""

    def test_a_part_keeps_its_place_its_look_and_when_it_shows(self):
        from pxr import Gf, Usd, UsdGeom, UsdShade

        source, source_path = self.stage("parts.usda")
        base = UsdGeom.Xform.Define(source, "/Prop/base")
        arm = UsdGeom.Xform.Define(source, "/Prop/base/arm")
        for xform, name in ((base, "base"), (arm, "arm")):
            op = xform.AddTransformOp()
            for t in TIMES:
                op.Set(self.locals[name][t], t)
            op.Set(self.locals[name][1.0])
        arm.CreateVisibilityAttr().Set("invisible", 1.0)
        arm.GetVisibilityAttr().Set("inherited", 2.0)
        own = Gf.Vec3d(0, 0, 2)
        clip = self.cube(source, "/Prop/base/arm/clip", [("Translate", own)])
        self.cube(source, "/Prop/base/arm/clip/pin", [("Translate", Gf.Vec3d(1, 0, 0))])
        UsdGeom.Scope.Define(source, "/Prop/mtl")
        for name in ("steel", "rubber"):
            material = UsdShade.Material.Define(source, f"/Prop/mtl/{name}")
            shader = UsdShade.Shader.Define(source, f"/Prop/mtl/{name}/{name}")
            shader.CreateIdAttr("UsdPreviewSurface")
            material.CreateSurfaceOutput().ConnectToSource(shader.CreateOutput("surface", material.CreateSurfaceOutput().GetTypeName()))
        bind = UsdShade.MaterialBindingAPI.Apply(clip.GetPrim())
        bind.Bind(UsdShade.Material.Get(source, "/Prop/mtl/steel"))
        source.GetRootLayer().Save()

        stage, path = self.stage("main.usda")
        self.skeleton(stage)
        stage.GetRootLayer().Save()
        written = ptk.UsdJoints.graft(
            source_path, path, {"/Prop/base/arm/clip": "/Prop/clip", "/Prop/base/arm/none": "/Prop/none", "/Prop/base": "/Gone/base"}
        )
        self.assertEqual(written, ["/Prop/clip"], "what is not there, or has nowhere to go, is left out")
        shape = self.shape(path)
        self.assertEqual(
            (shape["/Prop/base"], shape["/Prop/clip"], shape["/Prop/clip/pin"], shape["/Prop/mtl"], shape["/Prop/mtl/steel"]),
            ("Skeleton", "Mesh", "Mesh", "Scope", "Material"),
        )
        self.assertNotIn("/Prop/mtl/rubber", shape, "only what the part wears")
        prop = Gf.Matrix4d().SetTranslate(Gf.Vec3d(3, 0, 0))
        place = {t: Gf.Matrix4d().SetTranslate(own) * self.arm_in_prop(t) * prop for t in TIMES}
        self.assertStands(path, "/Prop/clip", place)
        self.assertStands(path, "/Prop/clip/pin", {t: Gf.Matrix4d().SetTranslate(Gf.Vec3d(1, 0, 0)) * m for t, m in place.items()})

        stage = Usd.Stage.Open(path)
        clip = stage.GetPrimAtPath("/Prop/clip")
        ops = [(op.GetOpName(), op.GetNumTimeSamples()) for op in UsdGeom.Xformable(clip).GetOrderedXformOps()]
        self.assertEqual(ops, [("xformOp:transform:joint", 3), ("xformOp:translate", 0)], "its own transform is its own still")
        seen = [UsdGeom.Imageable(clip).ComputeVisibility(t) for t in TIMES]
        self.assertEqual(seen, ["invisible", "inherited", "inherited"], "hidden while its joint was")
        bound, _ = UsdShade.MaterialBindingAPI(clip).ComputeBoundMaterial()
        self.assertEqual(str(bound.GetPath()), "/Prop/mtl/steel")
        self.assertEqual(bound.ComputeSurfaceSource()[0].GetIdAttr().Get(), "UsdPreviewSurface")

    def test_a_part_whose_joints_hold_still_is_not_sampled(self):
        from pxr import Gf, Usd, UsdGeom

        source, source_path = self.stage("still.usda")
        UsdGeom.Xform.Define(source, "/Prop/base").AddTranslateOp().Set(Gf.Vec3d(0, 4, 0))
        self.cube(source, "/Prop/base/clip")
        self.cube(source, "/Prop/lid")
        source.GetRootLayer().Save()
        stage, path = self.stage("main.usda")
        stage.GetRootLayer().Save()
        ptk.UsdJoints.graft(source_path, path, {"/Prop/base/clip": "/Prop/clip", "/Prop/lid": "/Prop/lid"})
        stage = Usd.Stage.Open(path)
        clip, lid = (UsdGeom.Xformable(stage.GetPrimAtPath(p)) for p in ("/Prop/clip", "/Prop/lid"))
        self.assertEqual([(op.GetOpName(), op.GetNumTimeSamples()) for op in clip.GetOrderedXformOps()], [("xformOp:transform:joint", 0)])
        self.assertStands(path, "/Prop/clip", {1.0: Gf.Matrix4d().SetTranslate(Gf.Vec3d(3, 4, 0))})
        self.assertEqual(lid.GetOrderedXformOps(), [], "one that stood where it stands now gets none")

    def test_what_goes_together_is_bound_together(self):
        """A mesh and the skeleton its blend shapes play on, beside another's of that name.
        Bug (2026-12-29): the mesh was bound to the other's, or to one under no ``SkelRoot``."""
        from pxr import Usd, UsdGeom, UsdSkel

        for own in (True, False):
            with self.subTest(its_own=own):
                paths = {}
                for name, held in (("side", True), ("main", own)):
                    stage, paths[name] = self.stage(f"{name}{own}.usda")
                    face = self.cube(stage, "/Prop/face")
                    if held:
                        stage.GetPrimAtPath("/Prop").SetTypeName("SkelRoot")
                        skeleton = UsdSkel.Skeleton.Define(stage, "/Prop/face_Skeleton")
                        UsdSkel.Animation.Define(stage, "/Prop/face_Skeleton/Animation").CreateBlendShapesAttr().Set([name])
                        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets(["/Prop/face_Skeleton/Animation"])
                        UsdSkel.BindingAPI.Apply(face.GetPrim()).CreateSkeletonRel().SetTargets(["/Prop/face_Skeleton"])
                    stage.GetRootLayer().Save()
                moves = {"/Prop/face": "/Prop/face_1", "/Prop/face_Skeleton": "/Prop/face_1_Skeleton"}
                self.assertEqual(ptk.UsdJoints.graft(paths["side"], paths["main"], moves), list(moves.values()))
                stage = Usd.Stage.Open(paths["main"])
                face = stage.GetPrimAtPath("/Prop/face_1")
                self.assertTrue(UsdSkel.Root.Find(face))
                skeleton = UsdSkel.BindingAPI(face).GetInheritedSkeleton()
                self.assertEqual(str(skeleton.GetPath()), "/Prop/face_1_Skeleton")
                played = UsdSkel.Animation(UsdSkel.BindingAPI(skeleton).GetAnimationSource())
                self.assertEqual(list(played.GetBlendShapesAttr().Get()), ["side"])
                self.assertEqual(bool(stage.GetPrimAtPath("/Prop/face_Skeleton")), own, "and no copy where it stood")
                self.assertTrue(UsdGeom.Mesh(stage.GetPrimAtPath("/Prop/face")))

    def test_one_moved_from_under_another_moved_points_at_its_own(self):
        """Bug (2026-12-29): what already pointed into the part's new place, where the other
        had stood, was moved on with the other: its material led nowhere."""
        from pxr import Usd, UsdShade

        moves = {"/Prop/tray": "/Prop/tray_1", "/Prop/tray/cup": "/Prop/tray/cup_1"}
        for i, order in enumerate((list(moves), list(moves)[::-1])):
            with self.subTest(order=order):
                source, source_path = self.stage(f"nested_side{i}.usda")
                main, path = self.stage(f"nested_main{i}.usda")
                self.cube(main, "/Prop/tray/cup")
                main.GetRootLayer().Save()
                for part in ("tray/lid", "tray/cup"):
                    look = UsdShade.Material.Define(source, f"/Prop/{part}/look")
                    UsdShade.MaterialBindingAPI.Apply(self.cube(source, f"/Prop/{part}").GetPrim()).Bind(look)
                source.GetRootLayer().Save()
                ptk.UsdJoints.graft(source_path, path, {old: moves[old] for old in order})
                stage = Usd.Stage.Open(path)
                worn = {}
                for part in ("tray_1/lid", "tray_1/cup", "tray/cup_1"):
                    prim = stage.GetPrimAtPath(f"/Prop/{part}")
                    worn[part] = [str(t) for t in prim.GetRelationship("material:binding").GetTargets()]
                self.assertEqual(worn, {part: [f"/Prop/{part}/look"] for part in worn})


class TestBlendShapesAlone(JointsCase):
    """A skeleton a writer makes only to carry a mesh's blend shapes is no object of the read
    layer; the shapes and their weights stay. Added: 2026-12-09"""

    def shaped(self, name="shaped.usda", joints=("joint1",), moves=False, weighted=True, shapes=True):
        """A cube with a keyed blend shape as both hosts' writers state it: the object a
        ``SkelRoot``, the mesh in it its data, bound rigidly to a skeleton of *joints* at rest
        whose animation holds the shape's weight (one host's writer states no joint at all)."""
        from pxr import Gf, UsdSkel, Vt

        stage, path = self.stage(name)
        stage.GetPrimAtPath("/Prop").SetTypeName("SkelRoot")
        mesh = self.cube(stage, "/Prop/body")
        mesh.GetPrim().SetCustomDataByKey(ptk.UsdObjects.DATA_KEY, True)
        skeleton = UsdSkel.Skeleton.Define(stage, "/Prop/Skel")
        skeleton.CreateJointsAttr(Vt.TokenArray(list(joints)))
        rest = Vt.Matrix4dArray([Gf.Matrix4d(1.0)] * len(joints))
        skeleton.CreateBindTransformsAttr(rest)
        skeleton.CreateRestTransformsAttr(rest)
        motion = UsdSkel.Animation.Define(stage, "/Prop/Skel/Anim")
        binding = UsdSkel.BindingAPI.Apply(mesh.GetPrim())
        binding.CreateSkeletonRel().SetTargets([skeleton.GetPath()])
        if shapes:
            shape = UsdSkel.BlendShape.Define(stage, "/Prop/body/bulge")
            shape.CreateOffsetsAttr([(0, 0, 1)] * 3)
            motion.CreateBlendShapesAttr(["bulge"])
            for t in TIMES:
                motion.CreateBlendShapeWeightsAttr().Set([0.5 * (t - 1)], t)
            binding.CreateBlendShapesAttr(["bulge"])
            binding.CreateBlendShapeTargetsRel().SetTargets([shape.GetPath()])
        if moves:
            motion.CreateJointsAttr(Vt.TokenArray(list(joints)))
            for t in TIMES:
                motion.SetTransforms(Vt.Matrix4dArray([Gf.Matrix4d().SetTranslate(Gf.Vec3d(0, t, 0))] * len(joints)), t)
        UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets([motion.GetPath()])
        if weighted:
            binding.CreateJointIndicesPrimvar(False, 1).Set([0, 0, len(joints) - 1])
            binding.CreateJointWeightsPrimvar(False, 1).Set([1.0, 1.0, 1.0])
        stage.GetRootLayer().Save()
        return path

    def weights(self, stage, path, t=2.0):
        """The blend shapes the prim at *path* is bound to and their weights at *t*, read as a reader reads them."""
        from pxr import UsdSkel

        binding = UsdSkel.BindingAPI(stage.GetPrimAtPath(path))
        query = UsdSkel.Cache().GetSkelQuery(binding.GetInheritedSkeleton())
        targets = [str(p) for p in binding.GetBlendShapeTargetsRel().GetTargets()]
        return targets, list(query.GetAnimQuery().ComputeBlendShapeWeights(t))

    def test_the_skeleton_is_no_object_and_the_shapes_and_their_weights_stay(self):
        from pxr import Usd, UsdSkel

        for joints, weighted in ((("joint1",), True), ((), False)):
            with self.subTest(joints=joints):
                path = self.shaped(f"joints{len(joints)}.usda", joints, weighted=weighted)
                before = open(path).read()
                read = ptk.UsdJoints.blend_shapes_alone(path)
                self.assertTrue(read and read != path)
                self.assertEqual(open(path).read(), before, "the file is read, never changed")
                stage = Usd.Stage.Open(read)
                self.assertEqual(
                    {str(p.GetPath()): p.GetTypeName() for p in stage.Traverse()},
                    {"/Prop": "SkelRoot", "/Prop/body": "Mesh", "/Prop/body/bulge": "BlendShape"},
                )
                binding = UsdSkel.BindingAPI(stage.GetPrimAtPath("/Prop/body"))
                self.assertFalse(binding.GetJointIndicesAttr().HasAuthoredValue(), "no skin binds it")
                self.assertEqual(self.weights(stage, "/Prop/body"), (["/Prop/body/bulge"], [0.5]))

    def test_a_reader_that_needs_no_skel_root_reads_the_object_as_one(self):
        from pxr import Usd

        read = ptk.UsdJoints.blend_shapes_alone(self.shaped(), plain_roots=True)
        stage = Usd.Stage.Open(read)
        self.assertEqual(stage.GetPrimAtPath("/Prop").GetTypeName(), "Xform")
        stage = Usd.Stage.Open(ptk.UsdObjects.joined(read))
        self.assertEqual(
            {str(p.GetPath()): p.GetTypeName() for p in stage.Traverse()},
            {"/Prop": "Mesh", "/Prop/bulge": "BlendShape"},
        )
        self.assertEqual(self.weights(stage, "/Prop"), (["/Prop/bulge"], [0.5]))

    def test_a_skeleton_that_moves_or_skins_or_carries_no_shape_is_left_alone(self):
        for name, case in (("moves", {"moves": True}), ("skins", {"joints": ("a", "b")}), ("plain", {"shapes": False})):
            with self.subTest(name):
                self.assertIsNone(ptk.UsdJoints.blend_shapes_alone(self.shaped(f"{name}.usda", **case)))


class TestContract(unittest.TestCase):
    def test_the_root_registers_it(self):
        from pythontk.file_utils.usd.joints import UsdJoints

        self.assertIs(ptk.UsdJoints, UsdJoints)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.file_utils.usd.delivery`` -- ``UsdDelivery``: a USD
delivery as one ``.usdz`` package (a text root layer holding the scene's
records on ``data_export``, over the layer its host wrote, every file either
names inside), and the read that returns those records.

The pxr paths skip where no ``pxr`` imports, and fail instead under CI, which
installs the extra (``test_usd_layers.TestContract.test_ci_runs_the_pxr_paths``).
"""

import hashlib
import json
import logging
import os
import shutil
import unittest
import zipfile

import pythontk as ptk
from conftest import by_name
from pythontk.file_utils.usd.layers import UsdLayers

_HAVE = UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))

LODS = {"version": 2, "groups": [{"name": "crate", "levels": ["crate_LOD0"]}]}


def _out_dir(name):
    path = os.path.join(_HERE, "temp_tests", f"usd_delivery_{name}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def _texts(**records):
    return {key: json.dumps(value) for key, value in records.items()}


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


class TestContract(unittest.TestCase):
    def test_the_root_registers_it(self):
        from pythontk.file_utils.usd.delivery import UsdDelivery

        self.assertIs(ptk.UsdDelivery, UsdDelivery)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestDropApparatus(unittest.TestCase):
    """The rig apparatus a census names leaves a written layer, as it leaves an
    FBX (``FbxMedia.drop_apparatus``): a USD shipped the controls, locators and
    helper groups the same export's FBX and GLB do not. Added: 2026-12-06"""

    def setUp(self):
        self.out = _out_dir("apparatus")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _layer(self, name="rig.usda"):
        """``/course/ns_rig``: a control with its curve and an offset group, a
        helper group holding only a locator, a control with a mesh under it,
        one a surviving prim points at, and one holding a scene record."""
        from pxr import Sdf, Usd, UsdGeom

        path = os.path.join(self.out, name)
        stage = Usd.Stage.CreateNew(path)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/course").GetPrim())
        rig = "/course/ns_rig"
        for each in ("", "/ns_ctrl", "/ns_ctrl/offset", "/helpers", "/helpers/up_loc", "/held_ctrl", "/aimed_ctrl", "/data_ctrl"):
            UsdGeom.Xform.Define(stage, rig + each)
        UsdGeom.BasisCurves.Define(stage, rig + "/ns_ctrl/ns_ctrlShape")
        UsdGeom.Mesh.Define(stage, rig + "/held_ctrl/lid")
        body = UsdGeom.Mesh.Define(stage, rig + "/body")
        body.GetPrim().CreateRelationship("aim").SetTargets([Sdf.Path(rig + "/aimed_ctrl")])
        # A curve of the same shape name elsewhere is nothing of the control's.
        UsdGeom.BasisCurves.Define(stage, "/course/cable/ns_ctrlShape")
        stage.GetPrimAtPath(rig + "/data_ctrl").CreateAttribute(
            UsdLayers.record_property("lods"), Sdf.ValueTypeNames.String
        ).Set("{}")
        stage.GetRootLayer().Save()
        return path

    SECTION = {
        "|ns:rig|ns:ctrl": "control",
        "|ns:rig|ns:ctrl|offset": "group",
        "|ns:rig|helpers": "group",
        "|ns:rig|helpers|up_loc": "locator",
        "|ns:rig|held_ctrl": "control",
        "|ns:rig|aimed_ctrl": "control",
        "|ns:rig|data_ctrl": "control",
        "|ns:rig|not_here": "control",
    }

    def _prims(self, path):
        from pxr import Usd

        stage = Usd.Stage.Open(path)
        return [str(p.GetPath()) for p in stage.Traverse()]

    def test_what_a_census_names_goes_with_all_it_owns_and_nothing_else(self):
        for name in ("rig.usda", "rig.usdc"):
            with self.subTest(name):
                path = self._layer(name)
                report = ptk.UsdDelivery.drop_apparatus(path, section=self.SECTION)
                self.assertEqual(
                    self._prims(path),
                    [
                        "/course",
                        "/course/ns_rig",
                        "/course/ns_rig/held_ctrl",
                        "/course/ns_rig/held_ctrl/lid",
                        "/course/ns_rig/aimed_ctrl",
                        "/course/ns_rig/data_ctrl",
                        "/course/ns_rig/body",
                        "/course/cable",
                        "/course/cable/ns_ctrlShape",
                    ],
                )
                # As FbxMedia.drop_apparatus reports: what went, and what was named and kept.
                self.assertEqual(report["models"], 5)
                self.assertEqual(report["kinds"], {"control": 2, "group": 2, "locator": 1})
                self.assertEqual(report["refused"], ["aimed_ctrl", "data_ctrl", "held_ctrl"])

    def test_a_node_a_scene_record_names_stays(self):
        """As in an FBX: a shadow's contact and the light it falls from are what its record names, by their prims'
        names."""
        from pxr import Sdf, Usd, UsdGeom

        path = self._layer()
        stage = Usd.Stage.Open(path)
        planes = {"planes": [{"name": "body", "source": "up_loc", "contact": "ns_ctrl"}]}
        UsdGeom.Xform.Define(stage, "/course/data_export").GetPrim().CreateAttribute(
            UsdLayers.record_property("shadows"), Sdf.ValueTypeNames.String
        ).Set(json.dumps(planes))
        stage.GetRootLayer().Save()
        del stage
        report = ptk.UsdDelivery.drop_apparatus(path, section=self.SECTION)
        kept = self._prims(path)
        for prim in ("/course/ns_rig/helpers/up_loc", "/course/ns_rig/ns_ctrl"):
            self.assertIn(prim, kept)
        self.assertEqual(report["refused"], ["aimed_ctrl", "data_ctrl", "held_ctrl", "helpers", "ns_ctrl", "up_loc"])
        self.assertNotIn("/course/ns_rig/ns_ctrl/offset", kept, "what no record names still goes")

    def test_a_node_the_deliverys_records_name_stays_before_the_layer_holds_them(self):
        """A host's layer holds no record: the package states them after the cleanup, so the host hands them over, each
        name as its scene spells it."""
        path = self._layer()
        records = [{"shadows": {"planes": [{"name": "body", "source": "|ns:rig|helpers|up_loc", "contact": "ns:ctrl"}]}}]
        report = ptk.UsdDelivery.drop_apparatus(path, section=self.SECTION, records=records)
        kept = self._prims(path)
        for prim in ("/course/ns_rig/helpers/up_loc", "/course/ns_rig/ns_ctrl"):
            self.assertIn(prim, kept)
        self.assertEqual(report["refused"], ["aimed_ctrl", "data_ctrl", "held_ctrl", "helpers", "ns_ctrl", "up_loc"])
        self.assertNotIn("/course/ns_rig/ns_ctrl/offset", kept, "what no record names still goes")

    def test_a_skeleton_goes_where_every_joint_of_it_is_named_and_nothing_wears_it(self):
        """A host writes a joint chain as one prim, so a rig's driver chain is
        a ``Skeleton`` holding its joints' names, and the group above a skin
        is the ``SkelRoot``."""
        from pxr import Sdf, Usd, UsdGeom, UsdSkel

        path = os.path.join(self.out, "skel.usda")
        stage = Usd.Stage.CreateNew(path)
        UsdSkel.Root.Define(stage, "/rig")
        for name, joints in (("driver", ["driver", "driver/ns_tip"]), ("mixed", ["mixed", "mixed/hand"]), ("worn", ["worn"])):
            skeleton = UsdSkel.Skeleton.Define(stage, f"/rig/{name}_grp/{name}")
            skeleton.CreateJointsAttr(joints)
            UsdSkel.Animation.Define(stage, f"/rig/{name}_grp/{name}/Animation")
            UsdSkel.BindingAPI.Apply(skeleton.GetPrim()).CreateAnimationSourceRel().SetTargets(
                [Sdf.Path(f"/rig/{name}_grp/{name}/Animation")]
            )
        body = UsdGeom.Mesh.Define(stage, "/body")
        UsdSkel.BindingAPI.Apply(body.GetPrim()).CreateSkeletonRel().SetTargets([Sdf.Path("/rig/worn_grp/worn")])
        stage.GetRootLayer().Save()
        section = {
            f"|rig|{path}": "joint"
            for path in ("driver_grp", "driver_grp|driver", "driver_grp|driver|ns:tip", "mixed_grp|mixed", "worn_grp|worn")
        }
        report = ptk.UsdDelivery.drop_apparatus(path, section=section)
        self.assertEqual(
            [p for p in self._prims(path) if not p.endswith("Animation")],
            ["/rig", "/rig/mixed_grp", "/rig/mixed_grp/mixed", "/rig/worn_grp", "/rig/worn_grp/worn", "/body"],
        )
        self.assertEqual(report["refused"], ["mixed", "worn"])

    def test_a_layer_holding_none_is_not_written(self):
        path = self._layer()
        before = os.stat(path).st_mtime_ns
        report = ptk.UsdDelivery.drop_apparatus(path, section={"|elsewhere": "control"})
        self.assertEqual(report, {"models": 0, "kinds": {}, "refused": []})
        self.assertEqual(ptk.UsdDelivery.drop_apparatus(path, section={})["models"], 0)
        self.assertEqual(os.stat(path).st_mtime_ns, before)


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestPackage(unittest.TestCase):
    """A crate whose layer names one map, written as a host's exporter leaves
    it: a binary layer in a scratch folder, its map in ``textures/`` beside it."""

    def setUp(self):
        self.out = _out_dir(self.id().rsplit(".", 1)[-1][5:45])
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)
        self.work = os.path.join(self.out, "work")
        os.makedirs(os.path.join(self.work, "textures"))
        self.package = os.path.join(self.out, "crate.usdz")

    def _file(self, *parts, data=b"\x89PNG\r\n\x1a\n"):
        path = os.path.join(self.out, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(data)
        return path

    def _layer(self, texture="./textures/wood.png", name="crate.usdc", sublayer=None, more=(), files=None):
        """The host's layer: ``/crate`` (the default prim) over a quad whose
        material reads *texture*; a centimeter, Z-up stage of 48 frames.
        Each of *more* is a further map (``image_1``...), read by nothing;
        *files* is an asset array on ``/crate``."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        if texture == "./textures/wood.png":
            self._file("work", "textures", "wood.png")
        path = os.path.join(self.work, name)
        stage = Usd.Stage.CreateNew(path)
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 0.01)
        stage.SetStartTimeCode(1)
        stage.SetEndTimeCode(48)
        stage.SetTimeCodesPerSecond(24)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/crate").GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/crate/box")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateExtentAttr([(0, 0, 0), (1, 1, 0)])
        material = UsdShade.Material.Define(stage, "/crate/mtl/wood")
        surface = UsdShade.Shader.Define(stage, "/crate/mtl/wood/surface")
        surface.CreateIdAttr("UsdPreviewSurface")
        image = UsdShade.Shader.Define(stage, "/crate/mtl/wood/image")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(texture))
        surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        )
        material.CreateSurfaceOutput().ConnectToSource(
            surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
        )
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
        for number, other in enumerate(more, 1):
            extra = UsdShade.Shader.Define(stage, f"/crate/mtl/wood/image_{number}")
            extra.CreateIdAttr("UsdUVTexture")
            extra.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(other))
        if files is not None:
            stage.GetPrimAtPath("/crate").CreateAttribute("files", Sdf.ValueTypeNames.AssetArray).Set(
                Sdf.AssetPathArray([Sdf.AssetPath(each) for each in files])
            )
        if sublayer:
            stage.GetRootLayer().subLayerPaths.append(sublayer)
        stage.GetRootLayer().Save()
        return path

    def _entries(self):
        with zipfile.ZipFile(self.package) as zf:
            return zf.namelist()

    def _map(self, stage, image="image"):
        """``(the path the packaged stage names *image*'s map by, the bytes
        the package holds there)``."""
        named = stage.GetPrimAtPath(f"/crate/mtl/wood/{image}").GetAttribute("inputs:file").Get().path
        with zipfile.ZipFile(self.package) as zf:
            return named, zf.read(named[2:])

    def _validation_errors(self, stage):
        """usdchecker's framework (USD 25 and later), else its compliance checker."""
        try:
            from pxr import UsdValidation
        except ImportError:
            from pxr import UsdUtils

            checker = UsdUtils.ComplianceChecker(arkit=False)
            checker.CheckCompliance(self.package)
            return checker.GetErrors() + checker.GetFailedChecks()
        from pxr import Work

        validators = UsdValidation.ValidationRegistry().GetOrLoadAllValidators()
        # One thread: USD 25.08 can race registering a prim type's connectable
        # behavior when validators first meet it on two threads.
        Work.SetConcurrencyLimit(1)
        try:
            errors = UsdValidation.ValidationContext(validators).Validate(stage)
        finally:
            Work.SetMaximumConcurrencyLimit()
        return [
            str(e.GetMessage()) for e in errors if e.GetType() == UsdValidation.ValidationErrorType.Error
        ]

    def test_one_package_whose_root_layer_holds_the_records_over_the_hosts_layer(self):
        from pxr import Sdf, Usd, UsdGeom

        layer = self._layer()
        before = _sha(layer)
        texts = _texts(lods=LODS)
        placed = _texts(lods={**LODS, "groups": [{**LODS["groups"][0], "name_path": ["|crate"]}]})
        report = ptk.UsdDelivery.package(layer, self.package, placed, places={"/crate": "|crate"})
        self.assertEqual(report["path"], self.package)
        self.assertEqual(report["records"], ["lods"])
        # The root layer leads, a text layer; the host's layer rides as it was written.
        self.assertEqual(self._entries(), ["crate.usda", "crate.usdc", "textures/wood.png"])
        self.assertEqual(_sha(layer), before, "the host's layer was edited")
        with zipfile.ZipFile(self.package) as zf:
            packed = os.path.join(self.out, "packed.usdc")
            with open(packed, "wb") as fh:
                fh.write(zf.read("crate.usdc"))
            root = zf.read("crate.usda").decode("utf-8")
        held = Sdf.Layer.FindOrOpen(packed)
        self.assertEqual(held.ExportToString(), Sdf.Layer.FindOrOpen(layer).ExportToString())
        self.assertTrue(root.startswith("#usda 1.0"), root[:40])
        self.assertTrue(ptk.UsdzPackager.verify(self.package)["valid"])
        # The stage's own facts are read from the root layer alone: restated.
        stage = Usd.Stage.Open(self.package)
        self.assertEqual(str(stage.GetDefaultPrim().GetPath()), "/crate")
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 0.01)
        self.assertEqual(
            (stage.GetStartTimeCode(), stage.GetEndTimeCode(), stage.GetTimeCodesPerSecond()),
            (1.0, 48.0, 24.0),
        )
        self.assertTrue(stage.GetPrimAtPath("/crate/box").IsValid())
        # The node: an Xform under the default prim, each record the plain
        # string an FBX holds as that node's user property.
        node = stage.GetPrimAtPath("/crate/data_export")
        self.assertEqual(str(node.GetTypeName()), "Xform")
        attr = node.GetAttribute("userProperties:lods")
        self.assertEqual(str(attr.GetTypeName()), "string")
        self.assertEqual(json.dumps(by_name({"lods": json.loads(attr.Get())})["lods"]), texts["lods"])
        self.assertEqual(by_name(ptk.UsdDelivery.records(self.package)), {"lods": LODS})
        # The map resolves inside the package.
        file_input = stage.GetPrimAtPath("/crate/mtl/wood/image").GetAttribute("inputs:file")
        self.assertIn("crate.usdz[textures/wood.png]", file_input.Get().resolvedPath.replace("\\", "/"))
        # USD's own validator, the reference one for the format.
        self.assertEqual(self._validation_errors(stage), [])

    def test_the_folder_an_old_bakes_marker_names_leaves_a_layer(self):
        """The marker itself stays in a host's own layer. Added: 2026-12-25"""
        from pxr import Sdf, Usd

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        marker = {"map": "Room.exr", "uv_set": "map1"}
        attr = stage.GetPrimAtPath("/crate/box").CreateAttribute(
            "userProperties:lightmapInfo", Sdf.ValueTypeNames.String
        )
        attr.Set(json.dumps({**marker, "dir": "C:/a/private/folder"}))
        stage.GetRootLayer().Save()
        restated = (layer, ptk.LightmapRecord.MARKER, ptk.LightmapRecord.folderless_marker)
        self.assertEqual(ptk.UsdLayers.restate_property(*restated), 1)
        self.assertEqual(ptk.UsdLayers.restate_property(*restated), 0)
        held = Sdf.Layer.FindOrOpen(layer).GetAttributeAtPath("/crate/box.userProperties:lightmapInfo")
        self.assertEqual(json.loads(held.default), marker)

    def test_a_nodes_own_data_leaves_a_layer_and_its_children_stay(self):
        """Added: 2026-12-25"""
        from pxr import Sdf, Usd

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        for path in ("/crate", "/crate/box"):
            for name in ("shot_store", "theirs", "writer:object_name"):
                stage.GetPrimAtPath(path).CreateAttribute(f"userProperties:{name}", Sdf.ValueTypeNames.String).Set("x")
        stage.GetRootLayer().Save()
        paths = ("/crate", "/crate/none")
        self.assertEqual(ptk.UsdLayers.drop_user_properties(layer, paths, keep=("writer:",)), 2)
        self.assertEqual(ptk.UsdLayers.drop_user_properties(layer, paths, keep=("writer:",)), 0)
        held = Sdf.Layer.FindOrOpen(layer)

        def names(path):
            return [p.name for p in held.GetPrimAtPath(path).properties if p.name.startswith("userProperties:")]

        self.assertEqual(names("/crate"), ["userProperties:writer:object_name"])
        self.assertEqual(len(names("/crate/box")), 3)
        self.assertEqual(ptk.UsdLayers.drop_user_properties(layer, ["/crate/box"]), 3)

    def test_the_stamps_the_records_restate_stay_out_of_the_package(self):
        """As of an FBX and a GLB: a bake's marker and a rig's plan are left
        out, the host's own layer keeps them, and an artist's property beside
        them rides. Bug: the marker and the plan rode
        a USD, the marker with a folder of the machine where the bake is an
        old one's."""
        from pxr import Sdf, Usd

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        box = stage.GetPrimAtPath("/crate/box")
        stamps = ["articulatedRigData", "lightmapInfo"]
        for name in (*stamps, "vendor"):
            box.CreateAttribute(f"userProperties:{name}", Sdf.ValueTypeNames.String).Set("0f3a")
        stage.GetRootLayer().Save()
        del box, stage

        def held(path):
            stage = Usd.Stage.Open(path)
            box = stage.GetPrimAtPath("/crate/box")
            return [str(each.GetName()) for each in box.GetAuthoredPropertiesInNamespace("userProperties")]

        ptk.UsdDelivery.package(layer, self.package, {})
        self.assertEqual(held(self.package), ["userProperties:vendor"])
        self.assertEqual(held(layer), [f"userProperties:{name}" for name in (*stamps, "vendor")])

    def test_the_stages_range_covers_every_shots_range_the_record_states(self):
        """A host samples only the frames that move (48 here); a take may run
        past them, as an FBX's does, and an importer sets its timeline from
        the stage's range."""
        from pxr import Usd

        animation = {
            "version": ptk.SceneRecords.SHOTS.version,
            "fps": 24.0,
            "shots": [{"clip": "Intro", "start": 0.0, "end": 1.0}, {"clip": "Outro", "start": 1.0, "end": 2.5}],
        }
        ptk.UsdDelivery.package(self._layer(), self.package, _texts(animation=animation))
        stage = Usd.Stage.Open(self.package)
        self.assertEqual((stage.GetStartTimeCode(), stage.GetEndTimeCode()), (0.0, 60.0))

    def test_a_plain_package_holds_what_the_records_state_and_none_of_them(self):
        """``plain``: the sounds and the presence a USD states in its own terms
        stay, the node and the files only a record names do not, and the note
        says so (the Scene Exporter's data node row off shipped all of them).
        2026-12-07"""
        from pxr import Usd

        layer = self._layer()
        sound = self._file("sounds", "chime.wav", data=b"RIFF")
        self._file("bake", "room.exr")
        held = {
            "animation": {"version": ptk.SceneRecords.SHOTS.version, "fps": 24.0, "shots": [{"clip": "Intro", "start": 0.0, "end": 1.0}]},
            "audio": {"version": ptk.SceneRecords.AUDIO.version, "cues": [{"clip": "Intro", "sound": "chime.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}]},
            "lightmaps": {
                "version": ptk.SceneRecords.LIGHTMAPS.version,
                "objects": [{"name": "box", "map": "room.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["crate", "box"]}],
            },
        }
        note = ptk.HandoffRecord.block("fbx", held, {"application": "host"}, ["animation: 1 shot(s) with no range", "lods: none made"])
        kwargs = {"search_dirs": [os.path.join(self.out, "bake")], "track_files": lambda ids: [("chime.wav", sound)]}
        ptk.UsdDelivery.package(layer, self.package, _texts(handoff=note, **held), **kwargs)
        self.assertEqual(sorted(ptk.UsdDelivery.records(self.package)), ["animation", "audio", "lightmaps"])
        self.assertTrue([e for e in self._entries() if e.endswith("room.exr")])
        stage = Usd.Stage.Open(self.package)
        whole = {str(p.GetPath()) for p in stage.Traverse()}
        del stage  # the package is written again

        report = ptk.UsdDelivery.package(layer, self.package, _texts(handoff=note, **held), plain=True, **kwargs)
        self.assertEqual((report["records"], report["timed"]["cues"]), ([], 1))
        self.assertEqual(ptk.UsdDelivery.records(self.package), {})
        self.assertEqual(self._entries(), ["crate.usda", "crate.usdc", "textures/wood.png", "audio/chime.wav"])
        stage = Usd.Stage.Open(self.package)
        self.assertEqual(whole - {str(p.GetPath()) for p in stage.Traverse()}, {"/crate/data_export"})
        self.assertEqual((stage.GetStartTimeCode(), stage.GetEndTimeCode()), (0.0, 48.0))
        stated = ptk.UsdDelivery.note(self.package)
        self.assertEqual(stated["records"], {})
        self.assertEqual(stated["extras"]["source"], {"application": "host"})
        self.assertEqual(
            stated["left_out"],
            ["lods: none made", "records (animation, audio, lightmaps): excluded by the exporter's settings"],
        )
        self.assertEqual(ptk.UsdDelivery.report(self.package), [])
        self.assertEqual(self._validation_errors(stage), [])

    def test_a_drawn_probe_rides_in_the_captured_ones_place(self):
        """``highlights``: handed the ``lightmaps`` record as the package
        states it, each name a prim's, it answers the record and the files
        drawn; those ride inside and the probe as captured does not."""
        self._file("bake", "room_Probe.exr", data=b"v/1\x01")
        entry = {"name": "cr:box", "map": "room.exr", "scaleOffset": [1.0, 1.0, 0.0, 0.0], "hierarchy": ["cr:box"]}
        self._file("bake", "room.exr", data=b"v/1\x01")
        held = {"version": ptk.SceneRecords.LIGHTMAPS.version, "objects": [entry], "probe": {"map": "room_Probe.exr"}}
        seen = []

        def draw(record):
            seen.append(json.loads(json.dumps(record)))
            probe = {"map": "room_Probe_Lights.exr", "environment": "room_Probe_Environment.exr"}
            files = [("room_Probe_Lights.exr", b"lit"), ("room_Probe_Environment.exr", b"as captured")]
            return {"record": dict(record, probe=probe), "files": files, "lights": 1}

        texts = _texts(handoff=ptk.HandoffRecord.block("fbx", {"lightmaps": held}), lightmaps=held)
        kwargs = {"search_dirs": [os.path.join(self.out, "bake")], "highlights": draw}
        report = ptk.UsdDelivery.package(self._layer(), self.package, texts, **kwargs)
        self.assertEqual([o["name"] for o in seen[0]["objects"]], ["box"])
        self.assertEqual(report["missing"], [])
        stated = ptk.UsdDelivery.records(self.package)["lightmaps"]
        self.assertEqual(stated["probe"], {"map": "room_Probe_Lights.exr", "environment": "room_Probe_Environment.exr"})
        out = os.path.join(self.out, "read")
        os.makedirs(out)
        files = ptk.UsdDelivery.extract(self.package, out)
        self.assertEqual(sorted(files), ["room.exr", "room_Probe_Environment.exr", "room_Probe_Lights.exr"])
        with open(files["room_Probe_Lights.exr"], "rb") as fh:
            self.assertEqual(fh.read(), b"lit")
        self.assertFalse([e for e in self._entries() if e.endswith("room_Probe.exr")])
        self.assertEqual(ptk.UsdDelivery.report(self.package), [])

        # Nothing drawn: as captured. A plain package draws nothing at all.
        ptk.UsdDelivery.package(self._layer(), self.package, texts, **dict(kwargs, highlights=lambda record: None))
        self.assertEqual(ptk.UsdDelivery.records(self.package)["lightmaps"]["probe"], {"map": "room_Probe.exr"})
        ptk.UsdDelivery.package(self._layer(), self.package, texts, plain=True, **kwargs)
        self.assertEqual(len(seen), 1)

    def test_a_file_only_a_record_names_rides_inside(self):
        layer = self._layer()
        maps = os.path.join(self.out, "bake")
        self._file("bake", "crate_LM.exr", data=b"v/1\x01")
        self._file("bake", "crate_Lights.exr", data=b"v/1\x01")
        lightmaps = {
            "version": ptk.SceneRecords.LIGHTMAPS.version,
            "objects": [{"name": "box", "map": "crate_LM.exr"}],
            "probe": {"map": "crate_Lights.exr", "environment": "crate_Environment.exr"},
        }
        materials = {"images": [{"uri": "wood.png"}]}
        with self.assertLogs("pythontk", "WARNING") as logged:
            report = ptk.UsdDelivery.package(
                layer,
                self.package,
                _texts(lightmaps=lightmaps, materials=materials),
                search_dirs=[maps],
                logger=logging.getLogger("pythontk.test_usd_delivery"),
            )
        self.assertEqual(
            self._entries(),
            ["crate.usda", "crate.usdc", "textures/wood.png", "textures/crate_LM.exr", "textures/crate_Lights.exr"],
        )
        # A map the stage already names is inside once, under the name it has.
        self.assertEqual(report["named"], ["wood.png", "crate_LM.exr", "crate_Lights.exr", "crate_Environment.exr"])
        self.assertEqual(report["missing"], ["crate_Environment.exr"])
        self.assertIn("crate_Environment.exr", "\n".join(logged.output))
        with zipfile.ZipFile(self.package) as zf:
            self.assertEqual(zf.read("textures/crate_LM.exr"), b"v/1\x01")

    def test_the_sounds_the_cues_play_ride_inside_and_the_record_states_their_digests(self):
        layer = self._layer()
        beep = self._file("sounds", "take_03.wav", data=b"RIFF....WAVE")
        audio = {
            "version": ptk.SceneRecords.AUDIO.version,
            "cues": [
                {"clip": "", "sound": "beep.wav", "time": 0.5, "offset": 0.0, "stop": 1.0},
                {"clip": "", "sound": "lost.wav", "time": 1.0, "offset": 0.0, "stop": 1.5},
            ],
        }
        asked = []

        def track_files(track_ids):
            asked.extend(track_ids)
            return [("beep.wav", beep)]

        with self.assertLogs("pythontk", "WARNING") as logged:
            report = ptk.UsdDelivery.package(
                layer,
                self.package,
                _texts(audio=audio),
                track_files=track_files,
                logger=logging.getLogger("pythontk.test_usd_delivery"),
            )
        self.assertEqual(asked, ["beep", "lost"])
        # Under the cue's own spelling of the name, the reader's join key.
        self.assertIn("audio/beep.wav", self._entries())
        self.assertIn("lost.wav", "\n".join(logged.output))
        self.assertEqual(report["missing"], ["lost.wav"])
        read = ptk.UsdDelivery.records(self.package)["audio"]
        self.assertEqual(read["media"], {"beep.wav": hashlib.sha256(b"RIFF....WAVE").hexdigest()})
        self.assertEqual(read["cues"], audio["cues"])

    def test_a_packages_files_are_written_outby_name(self):
        """``extract``: what ``FbxMedia.extract`` gives for the same scene's FBX."""
        layer = self._layer()
        self._file("maps", "Probe.exr", data=b"probe")
        records = _texts(lightmaps={"version": ptk.SceneRecords.LIGHTMAPS.version, "probe": {"map": "Probe.exr"}})
        ptk.UsdDelivery.package(layer, self.package, records, search_dirs=[os.path.join(self.out, "maps")])
        taken = os.path.join(self.out, "taken")
        os.makedirs(taken)
        found = ptk.UsdDelivery.extract(self.package, taken, ["probe.EXR", "wood.png", "lost.png", "../wood.png"])
        self.assertEqual(list(found), ["probe.EXR", "wood.png"])  # the spelling asked for, matched without case
        with open(found["probe.EXR"], "rb") as fh:
            self.assertEqual(fh.read(), b"probe")
        self.assertEqual(sorted(os.listdir(taken)), ["probe.EXR", "wood.png"])

    def test_a_bare_layers_files_are_taken_from_beside_it(self):
        layer = self._layer()
        taken = os.path.join(self.out, "taken")
        os.makedirs(taken)
        self.assertEqual(list(ptk.UsdDelivery.extract(layer, taken, ["wood.png", "lost.png"])), ["wood.png"])
        self.assertEqual(os.listdir(taken), ["wood.png"])

    def test_a_bare_layer_joins_a_name_as_a_package_does(self):
        """By the readers' one fold (``GlbMedia.fold``: lower-cased), never a
        wider one: a name only case folding would join is not taken. Added: 2026-12-09"""
        layer = self._layer()
        self._file("work", "textures", "Straße.png")
        taken = os.path.join(self.out, "taken")
        os.makedirs(taken)
        self.assertEqual(list(ptk.UsdDelivery.extract(layer, taken, ["STRASSE.png", "WOOD.png"])), ["WOOD.png"])

    def test_the_timed_records_play_on_the_stages_own_clock(self):
        """What counts from a take's start is stated in USD's own terms on the
        package's root layer: a cue as a ``SpatialAudio`` prim (its file the
        package's copy, its start and end in time codes), a node's presence as
        ``visibility`` samples, a material's emission as its surface's
        ``inputs:emissiveColor`` samples -- a step held until just before its
        jump. ``""`` is the file's one take, at the stage's start. Added: 2026-12-06"""
        from pxr import Gf, Usd

        layer = self._layer()
        beep = self._file("sounds", "beep.wav", data=b"RIFF....WAVE")
        audio = {
            "version": ptk.SceneRecords.AUDIO.version,
            "cues": [{"clip": "", "sound": "beep.wav", "time": 0.5, "offset": 0.25, "stop": 1.5}],
        }
        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "box"}],
            materials=[{"material": "wood", "emission_color": [1.0, 0.5, 0.0], "emission_strength": 2.0}],
            curves=[
                {"clip": "", "target": "box", "target_path": ["|/crate/box"], "channel": "visibility",
                 "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"], [2.0, 0.0, "step"]]},
                {"clip": "", "target": "wood", "channel": "emission",
                 "keys": [[0.0, 0.0, "step"], [0.5, 1.0, "step"], [2.0, 1.0, "step"]]},
            ],
        )
        report = ptk.UsdDelivery.package(
            layer,
            self.package,
            _texts(audio=audio, render_effects=effects),
            track_files=lambda ids: [("beep.wav", beep)],
        )
        self.assertEqual(report["timed"], {"cues": 1, "nodes": 1, "materials": 1, "unplaced": 0})
        stage = Usd.Stage.Open(self.package)
        cue = stage.GetPrimAtPath("/crate/Audio").GetChildren()
        self.assertEqual([p.GetTypeName() for p in cue], ["SpatialAudio"])
        cue = cue[0]
        self.assertEqual(cue.GetAttribute("filePath").Get().path, "./audio/beep.wav")
        self.assertEqual(cue.GetAttribute("auralMode").Get(), "nonSpatial")
        # 24 time codes a second; the stage starts at 1 (1/24 s).
        self.assertAlmostEqual(cue.GetAttribute("startTime").Get().GetValue(), 1 + 12, places=4)
        self.assertAlmostEqual(cue.GetAttribute("endTime").Get().GetValue(), 1 + 36, places=4)
        self.assertAlmostEqual(cue.GetAttribute("mediaOffset").Get(), 0.25)
        visibility = stage.GetPrimAtPath("/crate/box").GetAttribute("visibility")
        self.assertEqual(visibility.Get(1), "inherited")
        self.assertEqual(visibility.Get(24), "inherited")
        self.assertEqual(visibility.Get(25), "invisible")
        emissive = stage.GetPrimAtPath("/crate/mtl/wood/surface").GetAttribute("inputs:emissiveColor")
        self.assertEqual(emissive.Get(1), Gf.Vec3f(0, 0, 0))
        self.assertEqual(emissive.Get(12.9), Gf.Vec3f(0, 0, 0), "a step holds until its jump")
        self.assertEqual(emissive.Get(13), Gf.Vec3f(2.0, 1.0, 0.0))
        # The host's layer is untouched: the statement is the package's.
        host = Usd.Stage.Open(layer)
        self.assertFalse(host.GetPrimAtPath("/crate/box").GetAttribute("visibility").GetNumTimeSamples())

    def test_a_take_spelled_otherwise_plays_as_its_shots_take(self):
        """REGRESSION (2026-12-09): the takes were keyed by ``str.lower`` and
        matched by ``casefold``, so 'Straße' (casefold 'strasse') missed the
        'STRAßE' it lower-cases like, and its curve was never stated. The
        guide's one fold is ``str.lower``. Added: 2026-12-09"""
        from pxr import Usd

        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "box"}],
            curves=[
                {"clip": "Straße", "target": "box", "target_path": ["|/crate/box"], "channel": "visibility",
                 "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"], [2.0, 0.0, "step"]]},
                {"clip": "STRAßE", "target": "box", "target_path": ["|/crate/box"], "channel": "opacity",
                 "keys": [[0.0, 1.0, "step"], [2.0, 1.0, "step"]]},
            ],
        )
        shots = {"version": ptk.SceneRecords.SHOTS.version, "fps": 24.0, "shots": [{"clip": "Straße", "start": 0.0, "end": 2.0}]}
        ptk.UsdDelivery.package(self._layer(), self.package, _texts(animation=shots, render_effects=effects))
        stage = Usd.Stage.Open(self.package)
        visibility = stage.GetPrimAtPath("/crate/box").GetAttribute("visibility")
        self.assertEqual(visibility.Get(12), "inherited")
        self.assertEqual(visibility.Get(30), "invisible", "the take's visibility key plays")

    def test_a_shotless_stage_starts_where_its_records_count_from(self):
        """A host samples only the frames that move (1 to 48 here), and its records
        count from its playback range's start: the stage stated the samples' range,
        so a cue and an effect landed early by the difference. Added: 2026-12-06"""
        from pxr import Usd

        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "box"}],
            curves=[{"clip": "", "target": "box", "target_path": ["|/crate/box"], "channel": "visibility", "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"]]}],
        )
        ptk.UsdDelivery.package(self._layer(), self.package, _texts(render_effects=effects), take_window=(-11, 60))
        stage = Usd.Stage.Open(self.package)
        self.assertEqual((stage.GetStartTimeCode(), stage.GetEndTimeCode()), (-11, 60))
        shown = stage.GetPrimAtPath("/crate/box").GetAttribute("visibility")
        self.assertEqual([shown.Get(12), shown.Get(13)], ["inherited", "invisible"])

    def test_a_still_stage_with_nothing_timed_states_no_range(self):
        from pxr import Usd

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        for key in ("startTimeCode", "endTimeCode"):
            stage.GetRootLayer().pseudoRoot.ClearInfo(key)
        stage.GetRootLayer().Save()
        ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS), take_window=(1, 60))
        self.assertFalse(Usd.Stage.Open(self.package).HasAuthoredTimeCodeRange())

    def test_a_jump_between_two_straight_keys_is_no_ramp(self):
        """Two keys at one time jump, whatever their interpolation: the value up to
        the jump is the first's. Added: 2026-12-06"""
        from pxr import Gf, Usd

        effects = ptk.MeshConvert.build_visibility_tracks(
            [],
            materials=[{"material": "wood", "emission_color": [1.0, 1.0, 1.0], "emission_strength": 1.0}],
            curves=[{"clip": "", "target": "wood", "channel": "emission",
                     "keys": [[0.0, 0.0, "linear"], [0.5, 0.0, "linear"], [0.5, 1.0, "linear"], [2.0, 1.0, "linear"]]}],
        )
        ptk.UsdDelivery.package(self._layer(), self.package, _texts(render_effects=effects))
        stage = Usd.Stage.Open(self.package)
        emissive = stage.GetPrimAtPath("/crate/mtl/wood/surface").GetAttribute("inputs:emissiveColor")
        self.assertEqual(emissive.Get(12.9), Gf.Vec3f(0, 0, 0))
        self.assertEqual(emissive.Get(13), Gf.Vec3f(1, 1, 1))
        self.assertEqual(emissive.GetNumTimeSamples(), 4)

    def test_the_packaged_layer_holds_no_value_a_pass_replaced(self):
        """A binary layer saved in place keeps what it held before: each pass
        over the host's layer (its materials, its rig's helpers) left the old
        data in the delivery, half of a production one. Added: 2026-12-06"""
        from pxr import Sdf, Usd, UsdGeom, Vt

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        mesh = UsdGeom.Mesh.Define(stage, "/crate/big")
        mesh.CreatePointsAttr(Vt.Vec3fArray([(i, i * 0.5, i * 0.25) for i in range(50000)]))
        stage.GetRootLayer().Save()
        host = Sdf.Layer.FindOrOpen(layer)
        del host.GetPrimAtPath("/crate").nameChildren["big"]
        host.Save()
        self.assertGreater(os.path.getsize(layer), 100000, "the save kept it")
        ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        with zipfile.ZipFile(self.package) as zf:
            self.assertLess(zf.getinfo("crate.usdc").file_size, 20000)
        stage = Usd.Stage.Open(self.package)
        self.assertTrue(stage.GetPrimAtPath("/crate/box").IsValid())

    def test_a_record_names_its_prims_as_the_file_spells_them(self):
        """A prim's name holds letters, digits and ``_``: a host writes
        ``ns:lid.001`` as ``ns_lid_001``, or as ``lid_001`` with its namespace
        stripped, and a record still said ``ns:lid.001``, which no reader of
        the file finds. Every name a record states is the file's own, its
        contract's words ("as the file spells it"). Added: 2026-12-06"""
        from pxr import Usd, UsdGeom, UsdShade

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        for path in ("/crate/ns_grp/ns_lid_001", "/crate/bolt", "/crate/_2nd", "/crate/plane", "/crate/joint_1"):
            UsdGeom.Xform.Define(stage, path)
        UsdShade.Material.Define(stage, "/crate/mtl/ns_glow_A")
        stage.GetRootLayer().Save()
        curve = {"clip": "", "channel": "visibility", "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"]]}
        said = {
            "render_effects": ptk.MeshConvert.build_visibility_tracks(
                [{"node": "ns:lid.001"}], curves=[dict(curve, target="|ns:grp|ns:lid.001", target_path=["|/crate/ns_grp/ns_lid_001"])]
            ),
            "lightmaps": {"version": 5, "objects": [{"name": "ns:lid.001", "map": "a.b.png", "hierarchy": ["ns:grp", "ns:lid.001"]}]},
            "shadows": {"version": 5, "planes": [{"name": "plane", "source": "rig:bolt", "contact": ""}]},
            "lods": {"version": 2, "groups": [{"name": "2nd", "levels": ["gone.001"]}]},
            "articulation": {"version": 3, "rigs": [{"name": "rig.1", "joints": [{"name": "joint.1"}], "grab": [{"node": "ns:lid.001"}]}]},
            "materials": {"version": 2, "materials": [{"name": "ns:glow.A"}, {"name": "wood"}]},
        }
        report = ptk.UsdDelivery.package(layer, self.package, _texts(**said))
        held = by_name(ptk.UsdDelivery.records(self.package))
        self.assertEqual(held["render_effects"]["tracks"][0]["node"], "ns_lid_001")
        self.assertEqual(held["render_effects"]["curves"][0]["target"], "|ns_grp|ns_lid_001")
        self.assertEqual(report["timed"]["nodes"], 1, "and its presence plays on that prim")
        self.assertEqual(
            held["lightmaps"]["objects"],
            [{"name": "ns_lid_001", "map": "a.b.png", "hierarchy": ["ns_grp", "ns_lid_001"]}],
        )
        self.assertEqual(held["shadows"]["planes"], [{"name": "plane", "source": "bolt", "contact": ""}])
        # A name the file holds in no spelling is said as it was.
        self.assertEqual(held["lods"]["groups"], [{"name": "_2nd", "levels": ["gone.001"]}])
        self.assertEqual(
            held["articulation"]["rigs"],
            [{"name": "rig.1", "joints": [{"name": "joint_1"}], "grab": [{"node": "ns_lid_001"}]}],
        )
        self.assertEqual([m["name"] for m in held["materials"]["materials"]], ["ns_glow_A", "wood"])

    def test_every_prim_an_effect_is_of_shows_as_its_record_says(self):
        """The object of several places is all of them, as a GLB's gate and an
        FBX's visibility take it: a USD stated none of them. Added: 2026-12-06"""
        from pxr import Usd, UsdGeom

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        for side in ("left", "right"):
            UsdGeom.Xform.Define(stage, f"/crate/{side}/knob")
        stage.GetRootLayer().Save()
        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "knob"}],
            curves=[{"clip": "", "target": "knob", "target_path": [f"|/crate/{side}/knob" for side in ("left", "right")], "channel": "visibility", "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"]]}],
        )
        report = ptk.UsdDelivery.package(layer, self.package, _texts(render_effects=effects))
        self.assertEqual(report["timed"]["nodes"], 2)
        stage = Usd.Stage.Open(self.package)
        for side in ("left", "right"):
            shown = stage.GetPrimAtPath(f"/crate/{side}/knob").GetAttribute("visibility")
            self.assertEqual([shown.Get(1), shown.Get(25)], ["inherited", "invisible"], side)

    def _shown(self, targets, places, plain=False):
        """``{prim: what its visibility says after the first and in the second half
        second}`` of a package of the prims of *places*, by where each one's object
        stands, each of *targets* (``{name: place}``) hidden at its own time."""
        from pxr import Usd, UsdGeom

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        for path in places:
            UsdGeom.Xform.Define(stage, path)
        stage.GetRootLayer().Save()
        curves = [
            {"clip": "", "target": name, "channel": "visibility", "keys": [[0.0, 1.0, "step"], [index + 1.0, 0.0, "step"]]}
            for index, name in enumerate(targets)
        ]
        effects = ptk.MeshConvert.build_visibility_tracks([{"node": name} for name in targets], curves=curves)
        for entry in effects["curves"]:
            if targets[entry["target"]]:
                entry["target_path"] = [targets[entry["target"]]]
        report = ptk.UsdDelivery.package(
            layer, self.package, _texts(render_effects=effects), places=places, plain=plain
        )
        stage = Usd.Stage.Open(self.package)
        found = {}
        for path in places:
            shown = UsdGeom.Imageable(stage.GetPrimAtPath(path)).GetVisibilityAttr()
            found[path.rsplit("/", 1)[-1]] = [code for code in (25, 49) if shown.Get(code) == "invisible"]
        self.assertEqual([p for p in stage.Traverse() if plain and p.GetAttribute("userProperties:data_export_id")], [])
        return found, report["timed"]["nodes"]

    def test_the_presence_of_two_names_the_file_spells_alike_is_each_ones_own(self):
        """Bug (2026-12-29): the presence was joined to a prim by the name alone. Two
        names a USD spells alike (``lamp.001``, ``lamp_001``) played on one prim, the
        other's lost, and a name read as a path (``c|d``) met the prim of another
        (``d``): the export stopped."""
        for names in (("lamp.001", "lamp_001"), ("c|d", "d")):
            for plain in (False, True):
                with self.subTest(names=names, plain=plain):
                    places = {"/crate/first": f"||{names[0]}", "/crate/c/d": f"||{names[1]}"}
                    if names[1] != "d":
                        places = {"/crate/lamp_001": f"||{names[0]}", "/crate/lamp_001_1": f"||{names[1]}"}
                    first, second = (path.rsplit("/", 1)[-1] for path in places)
                    shown, nodes = self._shown(dict(zip(names, places.values())), places, plain)
                    self.assertEqual(nodes, 2)
                    self.assertEqual(shown, {first: [25, 49], second: [49]})

    def test_two_names_met_on_one_prim_never_stop_the_package(self):
        """Where the record does not say which object it means, it is of none."""
        shown, nodes = self._shown({"c|d": "", "d": ""}, {"/crate/c/d": "||d"})
        self.assertEqual((shown["d"], nodes), ([], 0))

    def test_the_presence_of_a_joint_hides_no_skeleton(self):
        """A joint is no prim: the effect of one was played on its whole ``Skeleton``."""
        from pxr import Usd, UsdSkel

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        UsdSkel.Skeleton.Define(stage, "/crate/arm").CreateJointsAttr(["root", "root/hand"])
        stage.GetRootLayer().Save()
        curve = {"clip": "", "target": "hand", "target_path": ["|/crate/arm/root/hand"], "channel": "visibility"}
        curve["keys"] = [[0.0, 1.0, "step"], [1.0, 0.0, "step"]]
        effects = ptk.MeshConvert.build_visibility_tracks([{"node": "hand"}], curves=[curve])
        with self.assertLogs("pythontk", "WARNING") as logs:
            report = ptk.UsdDelivery.package(layer, self.package, _texts(render_effects=effects))
        self.assertEqual(report["timed"]["nodes"], 0)
        self.assertTrue(any("hand is a joint" in line for line in logs.output), logs.output)
        stage = Usd.Stage.Open(self.package)
        self.assertFalse(stage.GetPrimAtPath("/crate/arm").GetAttribute("visibility").HasAuthoredValue())

    def test_the_note_at_the_head_describes_the_package_its_source_kept(self):
        """The scene's carrier holds the FBX's note; the package states its
        own at the head of its root layer (``customLayerData``), naming the
        records the prim holds by size (``HandoffRecord.CARRIERS["usd"]``),
        its source and what was left out kept; the prim holds no copy, and the
        ``rendering`` record rides as the FBX holds it. Added: 2026-12-05"""
        from pxr import Sdf

        layer = self._layer()
        source = {"application": "Modeler", "version": "1.0", "scene": "crate.scene"}
        held = {
            "lods": LODS,
            "rendering": ptk.HandoffRecord.rendering_record(
                {"environment": {"intensity": 0.5}}, {"lods": LODS}
            ),
        }
        left_out = ["audio: excluded by the exporter's settings"]
        fbx = ptk.HandoffRecord.block("fbx", held, source, left_out)
        ptk.UsdDelivery.package(layer, self.package, _texts(**held, handoff=fbx))
        read = ptk.UsdDelivery.records(self.package)
        self.assertEqual(by_name(read), held, "the prim holds the records, no note")
        note = ptk.UsdDelivery.note(self.package)
        self.assertEqual(note, ptk.HandoffRecord.block("usd", read, source, left_out))
        self.assertIn("userProperties:", note["instructions"])
        root = Sdf.Layer.FindOrOpen(self.package)
        self.assertEqual(
            json.loads(root.customLayerData[ptk.HandoffRecord.KEY]), note, "at the head"
        )

    def test_a_package_written_before_states_its_note_on_the_prim(self):
        """A package written before the note moved to the head holds it on
        the ``data_export`` prim: read there. Added: 2026-12-05"""
        layer = self._layer(name="written_before.usda")
        note = ptk.HandoffRecord.block("usd", {"lods": LODS})
        UsdLayers.author_records(layer, "/crate/data_export", _texts(lods=LODS, handoff=note))
        self.assertEqual(ptk.UsdDelivery.note(layer), note)
        self.assertIsNone(ptk.UsdDelivery.note(self._layer(name="plain.usda")))

    def test_a_file_outside_the_layers_folder_is_brought_in_under_the_name_the_layer_then_gives_it(self):
        from pxr import Usd

        far = self._file("elsewhere", "far.png")
        layer = self._layer(texture=far.replace("\\", "/"))
        before = _sha(layer)
        report = ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        self.assertEqual(self._entries(), ["crate.usda", "crate.usdc", "textures/far.png"])
        self.assertEqual(_sha(layer), before, "the host's layer was edited")
        self.assertEqual(report["unresolved"], [])
        stage = Usd.Stage.Open(self.package)
        value = stage.GetPrimAtPath("/crate/mtl/wood/image").GetAttribute("inputs:file").Get()
        self.assertEqual(value.path, "./textures/far.png")
        self.assertIn("crate.usdz[textures/far.png]", value.resolvedPath.replace("\\", "/"))
        with open(far, "rb") as fh:
            self.assertEqual(self._map(stage), ("./textures/far.png", fh.read()))

    def test_two_files_of_one_name_each_ride_at_a_path_of_their_own_whichever_the_layer_names_first(self):
        from pxr import Usd

        near, far = b"\x89PNG\r\n\x1a\nnear", b"\x89PNG\r\n\x1a\nfar"
        outside = self._file("elsewhere", "wood.png", data=far).replace("\\", "/")
        for case, (first, second) in enumerate((("./textures/wood.png", outside), (outside, "./textures/wood.png"))):
            with self.subTest(first=first):
                layer = self._layer(texture=first, more=(second,), name=f"crate{case}.usdc")
                self._file("work", "textures", "wood.png", data=near)
                self.package = os.path.join(self.out, f"crate{case}.usdz")
                ptk.UsdDelivery.package(layer, self.package)
                stage = Usd.Stage.Open(self.package)
                held = dict(self._map(stage, image) for image in ("image", "image_1"))
                # The file in the layer's folder keeps its path; the one brought in is numbered.
                self.assertEqual(held, {"./textures/wood.png": near, "./textures/wood_1.png": far})

    def test_a_tile_sets_files_ride_inside_from_in_or_out_of_the_layers_folder(self):
        from pxr import Usd

        for case, where in enumerate((("work", "textures"), ("elsewhere",))):
            with self.subTest(where=where):
                tiles = [self._file(*where, f"skin.{tile}.png") for tile in (1001, 1002)]
                self._file(*where, "skin.10021.png")  # five digits: no tile
                authored = (
                    "./textures/skin.<UDIM>.png"
                    if case == 0
                    else os.path.join(os.path.dirname(tiles[0]), "skin.<UDIM>.png").replace("\\", "/")
                )
                layer = self._layer(texture=authored, name=f"crate{case}.usdc")
                self.package = os.path.join(self.out, f"crate{case}.usdz")
                report = ptk.UsdDelivery.package(layer, self.package)
                self.assertEqual(report["unresolved"], [])
                self.assertEqual(self._entries()[2:], ["textures/skin.1001.png", "textures/skin.1002.png"])
                stage = Usd.Stage.Open(self.package)
                value = stage.GetPrimAtPath("/crate/mtl/wood/image").GetAttribute("inputs:file").Get()
                self.assertEqual(value.path, "./textures/skin.<UDIM>.png")

    def test_a_tile_set_with_no_tile_on_disk_is_said_and_left_as_written(self):
        layer = self._layer(texture="./textures/skin.<UDIM>.png")
        report = ptk.UsdDelivery.package(layer, self.package)
        self.assertEqual(report["unresolved"], ["./textures/skin.<UDIM>.png"])

    def test_an_asset_arrays_empty_entries_keep_their_places_in_the_packaged_copy(self):
        """An entry's place is its meaning (the second map of a set), so the
        copy keeps every one where it stood, on every USD: 23.11's
        ModifyAssetPaths drops the empty ones, and so does 26.11's with its
        flag to keep them set (CI, 2026-12-06), where 26.05's keeps them."""
        from pxr import Usd

        far = self._file("elsewhere", "far.png").replace("\\", "/")
        layer = self._layer(files=["./textures/wood.png", "", far])
        ptk.UsdDelivery.package(layer, self.package)
        stage = Usd.Stage.Open(self.package)
        self.assertEqual(
            [each.path for each in stage.GetPrimAtPath("/crate").GetAttribute("files").Get()],
            ["./textures/wood.png", "", "./textures/far.png"],
        )

    def test_a_value_whose_name_is_no_usd_property_name_is_left_and_named(self):
        layer = self._layer()
        records = dict(_texts(lods=LODS), **{"my note": '"a"', "a.b": '"b"', "1x": '"c"'})
        with self.assertLogs("pythontk", "WARNING") as logged:
            report = ptk.UsdDelivery.package(
                layer, self.package, records, logger=logging.getLogger("pythontk.test_usd_delivery")
            )
        self.assertEqual(report["records"], ["lods"])
        said = "\n".join(logged.output)
        for name in ("my note", "a.b", "1x"):
            self.assertIn(repr(name), said)
        self.assertEqual(by_name(ptk.UsdDelivery.records(self.package)), {"lods": LODS})

    def test_a_file_of_a_type_a_package_does_not_take_stops_the_write_and_is_named(self):
        from unittest import mock

        self._file("work", "textures", "wood.tga")
        layer = self._layer(texture="./textures/wood.tga")
        # Refused before anything is staged: no scratch is left to say so of. A
        # store that raises, so a write past the refusal fails here, never
        # writing into a mock's name as a folder.
        staging = AssertionError("staged before the refusal")
        with mock.patch("pythontk.file_utils.usd.delivery.TempArtifacts", side_effect=staging):
            with self.assertRaises(ValueError) as refused:
                ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        message = str(refused.exception)
        self.assertIn("textures/wood.tga", message)
        for taken in (".png", ".jpg", ".exr", ".wav"):
            self.assertIn(taken, message)
        self.assertNotIn("beside its files", message)
        self.assertFalse(os.path.exists(self.package))

    def test_a_layer_that_composes_another_is_refusedby_name(self):
        from pxr import Sdf

        Sdf.Layer.CreateNew(os.path.join(self.work, "more.usda")).Save()
        layer = self._layer(sublayer="./more.usda")
        with self.assertRaises(ValueError) as refused:
            ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        self.assertIn("more.usda", str(refused.exception))
        self.assertFalse(os.path.exists(self.package))

    def test_a_path_that_names_no_file_is_said_and_left_as_written(self):
        from pxr import Usd

        layer = self._layer(texture="./textures/gone.png")
        with self.assertLogs("pythontk", "WARNING") as logged:
            report = ptk.UsdDelivery.package(
                layer, self.package, logger=logging.getLogger("pythontk.test_usd_delivery")
            )
        self.assertEqual(report["unresolved"], ["./textures/gone.png"])
        self.assertIn("gone.png", "\n".join(logged.output))
        stage = Usd.Stage.Open(self.package)
        value = stage.GetPrimAtPath("/crate/mtl/wood/image").GetAttribute("inputs:file").Get()
        self.assertEqual(value.path, "./textures/gone.png")
        # No records: the same package, with no node.
        self.assertEqual(report["records"], [])
        self.assertFalse(stage.GetPrimAtPath("/crate/data_export").IsValid())
        self.assertEqual(self._entries(), ["crate.usda", "crate.usdc"])

    def _framed(self, scheme="none", name="crate.usdc"):
        """:meth:`_layer` with a second mesh: a quad, a window frame open at its left, and a triangle, each corner and
        each face numbered by what it holds, the frame and the triangle in a subset each."""
        from pxr import Sdf, Usd, UsdGeom, Vt

        path = self._layer(name=name)
        stage = Usd.Stage.Open(path)
        mesh = UsdGeom.Mesh.Define(stage, "/crate/frame")
        mesh.CreatePointsAttr(
            [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0), (1, 3, 0), (3, 3, 0), (3, 1, 0), (1, 1, 0), (9, 0, 0), (9, 4, 0)]
        )
        mesh.CreateFaceVertexCountsAttr([4, 8, 3])
        mesh.CreateFaceVertexIndicesAttr([1, 8, 9, 2, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 2])
        mesh.CreateSubdivisionSchemeAttr(scheme)
        mesh.CreateHoleIndicesAttr([2])
        mesh.CreateNormalsAttr([(0, 0, float(i)) for i in range(15)])
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        api = UsdGeom.PrimvarsAPI(mesh)
        st = api.CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
        st.Set([(float(i), 0.0) for i in range(15)])
        st.SetIndices(Vt.IntArray(list(reversed(range(15)))))
        api.CreatePrimvar("face", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform).Set([10, 11, 12])
        api.CreatePrimvar("point", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.vertex).Set(list(range(10)))
        pair = api.CreatePrimvar("pair", Sdf.ValueTypeNames.IntArray, UsdGeom.Tokens.uniform, 2)
        pair.GetAttr().Set([0, 1, 2, 3, 4, 5], 1)
        pair.GetAttr().Set([5, 4, 3, 2, 1, 0], 9)
        api.CreatePrimvar("kind", Sdf.ValueTypeNames.TokenArray, UsdGeom.Tokens.uniform).Set(["a", "b", "c"])
        for part, faces in (("wood", [1]), ("glass", [0, 2])):
            UsdGeom.Subset.CreateGeomSubset(mesh, part, UsdGeom.Tokens.face, faces, "materialBind")
        stage.GetRootLayer().Save()
        return path

    def test_a_face_that_turns_inward_is_triangles_with_all_its_corners_hold(self):
        """USD's renderers draw a face as a fan from its first corner, which fills a window frame's window (a cabinet's
        windows, 2026-12-07): the package holds such a face as the triangles it is; every other face stays whole."""
        from pxr import Usd, UsdGeom

        layer = self._framed()
        before = _sha(layer)
        ptk.UsdDelivery.package(layer, self.package)
        self.assertEqual(_sha(layer), before, "the host's own file is never edited")
        stage = Usd.Stage.Open(self.package)
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/crate/frame"))
        self.assertEqual(list(mesh.GetFaceVertexCountsAttr().Get()), [4] + [3] * 6 + [3])
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        self.assertEqual((indices[:4], indices[-3:]), ([1, 8, 9, 2], [8, 9, 2]))
        points = mesh.GetPointsAttr().Get()
        area = 0.0
        for at in range(4, 22, 3):
            a, b, c = (points[i] for i in indices[at : at + 3])
            signed = ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) / 2.0
            self.assertGreaterEqual(signed, 0.0)
            area += signed
        self.assertAlmostEqual(area, 9.0)
        # Each corner holds what it held: the frame's eight corners were its points 0 to 7, at corners 4 to 11.
        held = [0, 1, 2, 3] + [4 + i for i in indices[4:22]] + [12, 13, 14]
        self.assertEqual([int(n[2]) for n in mesh.GetNormalsAttr().Get()], held)
        api = UsdGeom.PrimvarsAPI(mesh)
        self.assertEqual([int(uv[0]) for uv in api.GetPrimvar("st").ComputeFlattened()], [14 - i for i in held])
        self.assertEqual(len(api.GetPrimvar("st").Get()), 15, "the values stay: the corners name them")
        self.assertEqual(list(api.GetPrimvar("face").Get()), [10] + [11] * 6 + [12])
        self.assertEqual(list(api.GetPrimvar("kind").Get()), ["a"] + ["b"] * 6 + ["c"])
        self.assertEqual(list(api.GetPrimvar("point").Get()), list(range(10)))
        self.assertEqual(list(api.GetPrimvar("pair").Get(1)), [0, 1] + [2, 3] * 6 + [4, 5])
        self.assertEqual(list(api.GetPrimvar("pair").Get(9)), [5, 4] + [3, 2] * 6 + [1, 0])
        subsets = {s.GetPrim().GetName(): list(s.GetIndicesAttr().Get()) for s in UsdGeom.Subset.GetAllGeomSubsets(mesh)}
        self.assertEqual(subsets, {"wood": [1, 2, 3, 4, 5, 6], "glass": [0, 7]})
        self.assertEqual(list(mesh.GetHoleIndicesAttr().Get()), [7])
        self.assertEqual(list(UsdGeom.Mesh(stage.GetPrimAtPath("/crate/box")).GetFaceVertexCountsAttr().Get()), [4])

    def _leaf(self, file="./textures/leaf.png", image="wood.png", mode="RGBA"):
        """:meth:`_layer` whose surface reads its opacity off *file*'s alpha, half of it, the map of *mode*."""
        from PIL import Image
        from pxr import Gf, Sdf, Usd, UsdShade

        path = self._layer(name="crate.usda")
        for name in [image] if "<UDIM>" not in file else [image, "leaf.1001.png", "leaf.1002.png"]:
            picture = Image.new("RGBA", (2, 1), (200, 100, 50, 0))
            picture.putpixel((1, 0), (200, 100, 50, 102))
            picture.convert(mode).save(os.path.join(self.work, "textures", name))
        stage = Usd.Stage.Open(path)
        texture = UsdShade.Shader(stage.GetPrimAtPath("/crate/mtl/wood/image"))
        texture.GetInput("file").Set(Sdf.AssetPath(file))
        texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("clamp")
        texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(1, 1, 1, 0.5))
        texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        surface = UsdShade.Shader(stage.GetPrimAtPath("/crate/mtl/wood/surface"))
        surface.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(
            texture.CreateOutput("a", Sdf.ValueTypeNames.Float)
        )
        stage.GetRootLayer().Save()
        return path

    def _opacity(self):
        """``(the packaged stage, the shader the surface's opacity reads, its output)``."""
        from pxr import Usd, UsdShade

        stage = Usd.Stage.Open(self.package)
        surface = UsdShade.Shader(stage.GetPrimAtPath("/crate/mtl/wood/surface"))
        source, output, _ = surface.GetInput("opacity").GetConnectedSource()
        return stage, UsdShade.Shader(source.GetPrim()), str(output)

    def test_an_opacity_read_off_a_pictures_alpha_is_a_gray_map_of_its_own(self):
        """An importer may keep no picture's alpha, and drew a soft shadow as an even gray sheet (2026-12-07): every
        reader reads a gray map's red. The color reads the picture it did, and reads back as one image."""
        import io

        from PIL import Image

        layer = self._leaf("./textures/wood.png")
        before = _sha(layer)
        ptk.UsdDelivery.package(layer, self.package)
        self.assertEqual(_sha(layer), before, "the host's own file is never edited")
        stage, opacity, output = self._opacity()
        self.assertEqual((output, opacity.GetInput("file").Get().path), ("r", "./textures/wood_opacity.png"))
        held = {key: opacity.GetInput(key).Get() for key in ("sourceColorSpace", "wrapS", "scale")}
        self.assertEqual((held["sourceColorSpace"], held["wrapS"], held["scale"][0]), ("raw", "clamp", 0.5))
        self.assertEqual(self._entries(), ["crate.usda", "crate_layer.usda", "textures/wood.png", "textures/wood_opacity.png"])
        with zipfile.ZipFile(self.package) as zf, Image.open(io.BytesIO(zf.read("textures/wood_opacity.png"))) as gray:
            self.assertEqual((gray.mode, list(gray.getdata())), ("L", [0, 102]))
        color = stage.GetPrimAtPath("/crate/mtl/wood/image").GetAttribute("inputs:file").Get()
        self.assertEqual(color.path, "./textures/wood.png")
        document = ptk.UsdMaterials.read(self.package)
        (material,) = document["materials"]
        self.assertEqual((material["alphaMode"], material["pbrMetallicRoughness"]["baseColorFactor"][3]), ("BLEND", 0.5))
        self.assertEqual([i["uri"] for i in document["images"]], ["./textures/wood.png"])

    def test_two_pictures_of_one_name_are_not_taken_for_one_image(self):
        """The color's picture and another folder's of its name: joined by the name alone, the color's, with no alpha,
        stood for both, and a surface to see through came back solid (2026-12-07)."""
        import shutil

        from PIL import Image
        from pxr import Sdf, Usd, UsdShade

        layer = self._leaf("./textures/wood.png")
        os.makedirs(os.path.join(self.work, "masks"))
        shutil.copy(os.path.join(self.work, "textures", "wood.png"), os.path.join(self.work, "masks", "wood.png"))
        Image.new("RGB", (2, 1), (200, 100, 50)).save(os.path.join(self.work, "textures", "wood.png"))
        stage = Usd.Stage.Open(layer)
        Sdf.CopySpec(stage.GetRootLayer(), "/crate/mtl/wood/image", stage.GetRootLayer(), "/crate/mtl/wood/mask")
        mask = UsdShade.Shader(stage.GetPrimAtPath("/crate/mtl/wood/mask"))
        mask.GetInput("file").Set(Sdf.AssetPath("./masks/wood.png"))
        UsdShade.Shader(stage.GetPrimAtPath("/crate/mtl/wood/surface")).GetInput("opacity").ConnectToSource(mask.GetOutput("a"))
        stage.GetRootLayer().Save()
        del stage, mask
        ptk.UsdDelivery.package(layer, self.package)
        asked = []
        stage = Usd.Stage.Open(self.package)
        document = {}
        ptk.UsdMaterials.read_material(
            stage.GetPrimAtPath("/crate/mtl/wood"), document, pack_alpha=lambda *maps: asked.append(maps[:3]) or "joined.png"
        )
        self.assertEqual([tuple(m.rsplit("[")[-1].rstrip("]") for m in maps) for maps in asked], [("textures/wood.png", "textures/wood_opacity.png", "r")])
        self.assertEqual([i["uri"] for i in document["images"]], ["joined.png"])

    def test_a_picture_past_pillows_limit_gives_its_alpha(self):
        from unittest import mock

        from PIL import Image

        layer = self._leaf("./textures/wood.png")
        with mock.patch.object(Image, "MAX_IMAGE_PIXELS", 0.5):  # two pixels are a bomb
            ptk.UsdDelivery.package(layer, self.package)
        self.assertIn("textures/wood_opacity.png", self._entries())

    def test_each_tile_of_a_set_gives_its_alpha(self):
        ptk.UsdDelivery.package(self._leaf("./textures/leaf.<UDIM>.png"), self.package)
        _stage, opacity, _output = self._opacity()
        self.assertEqual(opacity.GetInput("file").Get().path, "./textures/leaf_opacity.<UDIM>.png")
        self.assertEqual(
            [n for n in self._entries() if "opacity" in n],
            ["textures/leaf_opacity.1001.png", "textures/leaf_opacity.1002.png"],
        )

    def test_a_picture_with_no_alpha_is_read_as_it_was(self):
        ptk.UsdDelivery.package(self._leaf("./textures/wood.png", mode="RGB"), self.package)
        _stage, opacity, output = self._opacity()
        self.assertEqual((output, opacity.GetInput("file").Get().path), ("a", "./textures/wood.png"))
        self.assertNotIn("textures/wood_opacity.png", self._entries())

    def test_a_mesh_a_reader_subdivides_keeps_its_faces(self):
        from pxr import Usd, UsdGeom

        ptk.UsdDelivery.package(self._framed(scheme="catmullClark"), self.package)
        stage = Usd.Stage.Open(self.package)
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/crate/frame"))
        self.assertEqual(list(mesh.GetFaceVertexCountsAttr().Get()), [4, 8, 3])

    def test_a_host_layer_named_as_the_root_layer_keeps_both(self):
        layer = self._layer(name="crate.usda")
        ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        self.assertEqual(self._entries(), ["crate.usda", "crate_layer.usda", "textures/wood.png"])
        self.assertEqual(by_name(ptk.UsdDelivery.records(self.package)), {"lods": LODS})

    def test_a_package_written_again_replaces_the_first_whole(self):
        layer = self._layer()
        ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        newer = dict(LODS, groups=[])
        ptk.UsdDelivery.package(layer, self.package, _texts(lods=newer))
        self.assertEqual(ptk.UsdDelivery.records(self.package), {"lods": newer})
        self.assertEqual(os.listdir(self.out).count("crate.usdz"), 1)
        self.assertEqual([n for n in os.listdir(self.out) if n not in ("crate.usdz", "work")], [])


@unittest.skipUnless(_HAVE, "pxr is not importable (pythontk[usd])")
class TestRecords(unittest.TestCase):
    """The read: the scene's records off the stage's ``data_export`` prims, by
    the precedence every reader of a delivered file applies."""

    AUDIO = {"version": 3, "cues": [{"sound": "beep.wav", "time": 0.5}]}

    def setUp(self):
        self.out = _out_dir("records")
        self.addCleanup(shutil.rmtree, self.out, ignore_errors=True)

    def _layer(self, *prims, name="delivery.usda"):
        """A layer whose default prim ``/delivery`` holds *prims* (paths under it)."""
        from pxr import Usd, UsdGeom

        path = os.path.join(self.out, name)
        stage = Usd.Stage.CreateNew(path)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/delivery").GetPrim())
        for prim in prims:
            UsdGeom.Xform.Define(stage, "/delivery/" + prim)
        stage.GetRootLayer().Save()
        return path

    def test_written_records_are_read_back_as_the_fbx_reader_gives_them(self):
        path = self._layer("data_export", "crate")
        texts = _texts(lods=LODS, audio=self.AUDIO)
        UsdLayers.author_records(path, "/delivery/data_export", texts)
        self.assertEqual(ptk.UsdDelivery.records(path), {"lods": LODS, "audio": self.AUDIO})
        self.assertEqual(ptk.UsdDelivery.records(path, keys=["audio"]), {"audio": self.AUDIO})

    def test_the_scenes_own_carrier_wins_and_a_modules_fills_what_it_lacks(self):
        path = self._layer("data_export", "module", "module/data_export")
        module = dict(LODS, groups=[])
        UsdLayers.author_records(
            path,
            "/delivery/module/data_export",
            _texts(lods=module, audio=self.AUDIO, handoff={"version": 1}),
        )
        UsdLayers.author_records(path, "/delivery/data_export", _texts(lods=LODS))
        # The module's handoff describes the module, never the file.
        self.assertEqual(ptk.UsdDelivery.records(path), {"lods": LODS, "audio": self.AUDIO})

    def test_a_node_that_is_no_carrier_is_not_read(self):
        path = self._layer("crate")
        UsdLayers.author_records(path, "/delivery/crate", _texts(lods=LODS))
        self.assertEqual(ptk.UsdDelivery.records(path), {})

    def test_a_value_that_is_not_json_is_not_a_record(self):
        path = self._layer("data_export")
        UsdLayers.author_records(path, "/delivery/data_export", {"lods": "not json", "audio": ""})
        self.assertEqual(ptk.UsdDelivery.records(path), {})

    def test_a_reader_says_what_the_stage_holds_against_its_note(self):
        """``UsdDelivery.report``, ``FbxMedia.report``'s twin: a plain stage,
        a record its note names and it lacks, and records with no note.
        Added: 2026-12-06"""
        from pxr import Sdf

        path = self._layer("data_export", "crate")
        self.assertEqual(ptk.UsdDelivery.report(path), [ptk.HandoffRecord.PLAIN])
        UsdLayers.author_records(path, "/delivery/data_export", _texts(lods=LODS))
        self.assertEqual(ptk.UsdDelivery.report(path), [ptk.HandoffRecord.UNNOTED])
        layer = Sdf.Layer.FindOrOpen(path)
        note = ptk.HandoffRecord.block("usd", {"lods": LODS, "audio": self.AUDIO})
        layer.customLayerData = dict(layer.customLayerData, handoff=json.dumps(note))
        layer.Save()
        self.assertEqual(ptk.UsdDelivery.report(path), [f"audio: {ptk.HandoffRecord.MISSING}"])
        # A record a newer writer declared, named by the note, is held by name.
        newer = {"version": 1}
        UsdLayers.author_records(path, "/delivery/data_export", _texts(newer=newer))
        note = ptk.HandoffRecord.block("usd", {"lods": LODS, "newer": newer})
        layer = Sdf.Layer.FindOrOpen(path)
        layer.customLayerData = dict(layer.customLayerData, handoff=json.dumps(note))
        layer.Save()
        self.assertEqual(ptk.UsdDelivery.report(path), [])

    def test_a_file_that_is_no_stage_is_refusedby_name(self):
        path = os.path.join(self.out, "empty.usda")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("not a layer")
        with self.assertRaises(ValueError) as refused:
            ptk.UsdDelivery.records(path)
        self.assertIn("empty.usda", str(refused.exception))


if __name__ == "__main__":
    unittest.main()

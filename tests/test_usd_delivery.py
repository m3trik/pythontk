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
from pythontk.file_utils.usd.layers import UsdLayers

_HAVE = UsdLayers.available()
_HERE = os.path.dirname(os.path.abspath(__file__))

LODS = {"version": 1, "groups": [{"name": "crate", "levels": ["crate_LOD0"]}]}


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
        from pxr import Usd, UsdGeom

        layer = self._layer()
        before = _sha(layer)
        texts = _texts(lods=LODS)
        report = ptk.UsdDelivery.package(layer, self.package, texts)
        self.assertEqual(report["path"], self.package)
        self.assertEqual(report["records"], ["lods"])
        # The root layer leads, a text layer; the host's layer rides as written.
        self.assertEqual(self._entries(), ["crate.usda", "crate.usdc", "textures/wood.png"])
        self.assertEqual(_sha(layer), before, "the host's layer was edited")
        with zipfile.ZipFile(self.package) as zf:
            self.assertEqual(hashlib.sha256(zf.read("crate.usdc")).hexdigest(), before)
            root = zf.read("crate.usda").decode("utf-8")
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
        self.assertEqual((attr.Get(), str(attr.GetTypeName())), (texts["lods"], "string"))
        self.assertEqual(ptk.UsdDelivery.records(self.package), {"lods": LODS})
        # The map resolves inside the package.
        file_input = stage.GetPrimAtPath("/crate/mtl/wood/image").GetAttribute("inputs:file")
        self.assertIn("crate.usdz[textures/wood.png]", file_input.Get().resolvedPath.replace("\\", "/"))
        # USD's own validator, the reference one for the format.
        self.assertEqual(self._validation_errors(stage), [])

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

    def test_a_packages_files_are_written_out_by_name(self):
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
                {"clip": "", "target": "box", "channel": "visibility",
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

    def test_a_shotless_stage_starts_where_its_records_count_from(self):
        """A host samples only the frames that move (1 to 48 here), and its records
        count from its playback range's start: the stage stated the samples' range,
        so a cue and an effect landed early by the difference. Added: 2026-12-06"""
        from pxr import Usd

        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "box"}],
            curves=[{"clip": "", "target": "box", "channel": "visibility", "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"]]}],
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

    def test_every_prim_of_a_shared_name_shows_as_its_record_says(self):
        """A name several objects share is all of them, as a GLB's gate and an
        FBX's visibility take it: a USD stated none of them. Added: 2026-12-06"""
        from pxr import Usd, UsdGeom

        layer = self._layer()
        stage = Usd.Stage.Open(layer)
        for side in ("left", "right"):
            UsdGeom.Xform.Define(stage, f"/crate/{side}/knob")
        stage.GetRootLayer().Save()
        effects = ptk.MeshConvert.build_visibility_tracks(
            [{"node": "knob"}],
            curves=[{"clip": "", "target": "knob", "channel": "visibility", "keys": [[0.0, 1.0, "step"], [1.0, 0.0, "step"]]}],
        )
        report = ptk.UsdDelivery.package(layer, self.package, _texts(render_effects=effects))
        self.assertEqual(report["timed"]["nodes"], 2)
        stage = Usd.Stage.Open(self.package)
        for side in ("left", "right"):
            shown = stage.GetPrimAtPath(f"/crate/{side}/knob").GetAttribute("visibility")
            self.assertEqual([shown.Get(1), shown.Get(25)], ["inherited", "invisible"], side)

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
        self.assertEqual(read, held, "the prim holds the records, no note")
        note = ptk.UsdDelivery.note(self.package)
        self.assertEqual(note, ptk.HandoffRecord.block("usd", held, source, left_out))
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
        self.assertEqual(ptk.UsdDelivery.records(self.package), {"lods": LODS})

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

    def test_a_layer_that_composes_another_is_refused_by_name(self):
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

    def test_a_host_layer_named_as_the_root_layer_keeps_both(self):
        layer = self._layer(name="crate.usda")
        ptk.UsdDelivery.package(layer, self.package, _texts(lods=LODS))
        self.assertEqual(self._entries(), ["crate.usda", "crate_layer.usda", "textures/wood.png"])
        self.assertEqual(ptk.UsdDelivery.records(self.package), {"lods": LODS})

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

    def test_a_file_that_is_no_stage_is_refused_by_name(self):
        path = os.path.join(self.out, "empty.usda")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("not a layer")
        with self.assertRaises(ValueError) as refused:
            ptk.UsdDelivery.records(path)
        self.assertIn("empty.usda", str(refused.exception))


if __name__ == "__main__":
    unittest.main()

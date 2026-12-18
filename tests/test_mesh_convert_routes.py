# !/usr/bin/python
# coding=utf-8
"""MeshConvert's conversions, declared once (``mesh_convert/_routes.py``): the
formats it reads and writes, each single step between two of them, and a
conversion planned as the shortest chain of steps and run by
``MeshConvert.convert``.

The planning and a chain's placement run on stand-in steps (a subclass's own
methods, which the facade's part reads through); the real chains (CAD to FBX,
USD to FBX) run where OpenCascade and ``pxr`` import. Added: 2026-12-14
"""

import os
import shutil
import unittest

import pythontk as ptk
from pythontk.file_utils.cad_import._cad_import import CadImport
from pythontk.file_utils.mesh_convert._gltf_scene import GLTF_EXTENSIONS
from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.file_utils.usd._usd import USD_EXTENSIONS
from pythontk.file_utils.usd.layers import UsdLayers

_HERE = os.path.dirname(os.path.abspath(__file__))
#: The first bytes of every binary FBX.
_FBX_MAGIC = b"Kaydara FBX Binary"


def _out_dir(name):
    path = os.path.join(_HERE, "temp_tests", f"mesh_routes_{name}")
    shutil.rmtree(path, ignore_errors=True)
    os.makedirs(path)
    return path


def _touch(path, data=b"stand-in"):
    with open(path, "wb") as fh:
        fh.write(data)
    return path


class _Steps(MeshConvert):
    """MeshConvert with stand-in steps: each writes a file where the real one
    does by default (beside its input; CAD into ``<stem>_cad``) and records
    how it was called."""

    calls = []

    @classmethod
    def _record(cls, method, src, dst, options):
        cls.calls.append({"method": method, "src": src, "dst": dst, "options": options})

    @classmethod
    def _beside(cls, src, dst, extension):
        return dst or os.path.splitext(src)[0] + extension

    @classmethod
    def fbx_to_glb(cls, src, dst=None, **options):
        cls._record("fbx_to_glb", src, dst, options)
        return _touch(cls._beside(src, dst, ".glb"))

    @classmethod
    def usd_to_glb(cls, src, dst=None, **options):
        cls._record("usd_to_glb", src, dst, options)
        return _touch(cls._beside(src, dst, ".glb"))

    @classmethod
    def gltf_to_fbx(cls, src, dst=None, **options):
        cls._record("gltf_to_fbx", src, dst, options)
        return _touch(cls._beside(src, dst, ".fbx"))

    @classmethod
    def cad_to_glb(cls, src, output_dir=None, **options):
        cls._record("cad_to_glb", src, output_dir, options)
        stem = os.path.splitext(os.path.basename(src))[0]
        folder = output_dir or os.path.join(os.path.dirname(src), f"{stem}_cad")
        os.makedirs(folder, exist_ok=True)
        return _touch(os.path.join(folder, f"{stem}_0-02mm.glb"))


class TestTheTable(unittest.TestCase):
    def test_each_format_reads_the_extensions_its_reader_declares(self):
        formats = MeshConvert.FORMATS
        self.assertEqual(formats["cad"].extensions, tuple(CadImport.EXTENSIONS))
        self.assertEqual(formats["usd"].extensions, tuple(USD_EXTENSIONS))
        self.assertEqual(formats["glb"].extensions, tuple(GLTF_EXTENSIONS))
        self.assertEqual(formats["fbx"].extensions, (".fbx",))

    def test_each_step_is_a_method_between_two_formats(self):
        for step in MeshConvert.STEPS:
            self.assertIn(step.source, MeshConvert.FORMATS, step)
            self.assertIn(step.target, MeshConvert.FORMATS, step)
            self.assertTrue(callable(getattr(MeshConvert, step.method, None)), step)

    def test_a_steps_package_is_named_by_the_class_that_installs_it(self):
        named = {step.method: step.requires for step in MeshConvert.STEPS if step.requires}
        self.assertEqual(named, {"cad_to_glb": "CadImport", "usd_to_glb": "UsdLayers"})
        for name in named.values():
            backend = getattr(ptk, name)
            self.assertIsInstance(backend.available(), bool, name)
            self.assertTrue(backend.MODULE, name)
            self.assertTrue(backend.requirement(), name)

    def test_usd_installs_from_the_usd_extras_row(self):
        self.assertEqual(UsdLayers.MODULE, "pxr")
        self.assertTrue(UsdLayers.requirement().startswith(UsdLayers.DISTRIBUTION))


class TestPlanning(unittest.TestCase):
    def test_the_formats_read_and_written_in_step_order(self):
        self.assertEqual(MeshConvert.sources(), ("fbx", "cad", "usd", "glb"))
        self.assertEqual(MeshConvert.targets(), ("glb", "fbx"))

    def test_what_each_source_reaches(self):
        reached = {source: MeshConvert.targets(source) for source in MeshConvert.sources()}
        self.assertEqual(
            reached,
            {"fbx": ("glb",), "cad": ("glb", "fbx"), "usd": ("glb", "fbx"), "glb": ("fbx",)},
        )

    def test_a_route_is_the_shortest_chain_of_steps(self):
        def methods(source, target):
            return [step.method for step in MeshConvert.route(source, target)]

        self.assertEqual(methods("fbx", "glb"), ["fbx_to_glb"])
        self.assertEqual(methods("cad", "fbx"), ["cad_to_glb", "gltf_to_fbx"])
        self.assertEqual(methods("usd", "fbx"), ["usd_to_glb", "gltf_to_fbx"])

    def test_no_route_is_said_in_words(self):
        with self.assertRaisesRegex(ValueError, "no FBX to FBX"):
            MeshConvert.route("fbx", "fbx")
        with self.assertRaisesRegex(ValueError, "'obj'"):
            MeshConvert.route("obj", "glb")
        with self.assertRaisesRegex(ValueError, "'obj'"):
            MeshConvert.targets("obj")

    def test_a_files_format_is_read_off_its_extension(self):
        self.assertEqual(MeshConvert.format_of("C:/parts/pump.STEP"), "cad")
        self.assertEqual(MeshConvert.format_of("scene.usdz"), "usd")
        self.assertEqual(MeshConvert.format_of("crate.gltf"), "glb")
        self.assertIsNone(MeshConvert.format_of("crate.obj"))


class TestAChain(unittest.TestCase):
    def setUp(self):
        _Steps.calls = []
        self.out = _out_dir(self._testMethodName)

    def test_a_cad_file_converts_to_fbx_beside_its_glb_in_its_own_folder(self):
        src = _touch(os.path.join(self.out, "pump.step"))
        fbx = _Steps.convert(src, "fbx", cad_to_glb={"up_axis": "y"}, gltf_to_fbx={"overwrite": True})
        folder = os.path.join(self.out, "pump_cad")
        self.assertEqual(fbx, os.path.join(folder, "pump_0-02mm.fbx"))
        cad, gltf = _Steps.calls
        self.assertEqual((cad["method"], cad["options"]), ("cad_to_glb", {"up_axis": "y"}))
        self.assertEqual(gltf["src"], os.path.join(folder, "pump_0-02mm.glb"))
        self.assertEqual((gltf["dst"], gltf["options"]), (None, {"overwrite": True}))
        self.assertTrue(os.path.isfile(gltf["src"]))  # the CAD folder's GLB stays: its record names it

    def test_a_glb_between_two_steps_is_scratch_and_the_fbx_lands_beside_the_source(self):
        src = _touch(os.path.join(self.out, "scene.usda"))
        fbx = _Steps.convert(src, "fbx")
        usd, gltf = _Steps.calls
        self.assertTrue(TempArtifacts.contains(usd["dst"]), usd["dst"])
        self.assertEqual(gltf["src"], usd["dst"])
        self.assertEqual(fbx, os.path.join(self.out, "scene.fbx"))
        self.assertEqual(gltf["dst"], fbx)
        self.assertFalse(os.path.exists(usd["dst"]))  # removed with the route
        self.assertEqual(sorted(os.listdir(self.out)), ["scene.fbx", "scene.usda"])

    def test_a_source_under_the_temp_root_is_no_scratch(self):
        """Scratch is only what the route itself handed out: a person's file under the temp root (a download)
        converts as any other (2026-12-14: the FBX of such a CAD file landed beside it, not in its folder)."""
        temp = TempArtifacts.scoped("mesh_routes_test")
        self.addCleanup(temp.cleanup, force=True)
        folder = temp.dir_path()
        src = _touch(os.path.join(folder, "pump.step"))
        self.assertEqual(
            _Steps.convert(src, "fbx"), os.path.join(folder, "pump_cad", "pump_0-02mm.fbx")
        )
        glb = _touch(os.path.join(folder, "crate.glb"))
        _Steps.calls = []
        self.assertEqual(_Steps.convert(glb, "fbx"), os.path.join(folder, "crate.fbx"))
        self.assertIsNone(_Steps.calls[0]["dst"])  # one step: called as it is

    def test_one_step_is_called_as_it_is(self):
        src = _touch(os.path.join(self.out, "crate.fbx"))
        glb = _Steps.convert(src, "glb", fbx_to_glb={"overwrite": True}, cad_to_glb={"up_axis": "y"})
        self.assertEqual(glb, os.path.join(self.out, "crate.glb"))
        (call,) = _Steps.calls
        self.assertEqual((call["method"], call["dst"], call["options"]), ("fbx_to_glb", None, {"overwrite": True}))

    def test_a_dst_given_for_the_last_step_is_kept(self):
        src = _touch(os.path.join(self.out, "scene.usda"))
        mine = os.path.join(self.out, "out", "mine.fbx")
        os.makedirs(os.path.dirname(mine))
        self.assertEqual(_Steps.convert(src, "fbx", gltf_to_fbx={"dst": mine}), mine)

    def test_options_for_no_step_are_refused(self):
        src = _touch(os.path.join(self.out, "crate.fbx"))
        with self.assertRaisesRegex(TypeError, "fbx2glb"):
            _Steps.convert(src, "glb", fbx2glb={"overwrite": True})
        self.assertEqual(_Steps.calls, [])

    def test_a_file_of_no_format_it_reads_is_refused(self):
        with self.assertRaisesRegex(ValueError, "crate.obj"):
            _Steps.convert(os.path.join(self.out, "crate.obj"), "glb")
        self.assertEqual(_Steps.calls, [])


@unittest.skipUnless(CadImport.available(), "OpenCascade (pythontk[cad]) not installed")
class TestARealCadToFbx(unittest.TestCase):
    def test_a_step_file_becomes_an_fbx_in_its_folder(self):
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer

        out = _out_dir("real_cad")
        step = os.path.join(out, "block.step")
        writer = STEPControl_Writer()
        writer.Transfer(BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape(), STEPControl_StepModelType.STEPControl_AsIs)
        writer.Write(step)

        fbx = MeshConvert.convert(step, "fbx")
        self.assertEqual(fbx, os.path.join(out, "block_cad", "block_standard.fbx"))
        with open(fbx, "rb") as fh:
            self.assertEqual(fh.read(len(_FBX_MAGIC)), _FBX_MAGIC)
        self.assertTrue(os.path.isfile(os.path.join(out, "block_cad", "block.cad.json")))


@unittest.skipUnless(UsdLayers.available(), "pxr is not importable (pythontk[usd])")
class TestARealUsdToFbx(unittest.TestCase):
    def test_a_stage_becomes_an_fbx_beside_it_and_leaves_no_glb(self):
        from pxr import Usd, UsdGeom

        out = _out_dir("real_usd")
        path = os.path.join(out, "panel.usda")
        stage = Usd.Stage.CreateNew(path)
        mesh = UsdGeom.Mesh.Define(stage, "/panel")
        mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
        mesh.CreateFaceVertexCountsAttr([4])
        mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        mesh.CreateSubdivisionSchemeAttr("none")
        stage.GetRootLayer().Save()

        fbx = MeshConvert.convert(path, "fbx")
        self.assertEqual(fbx, os.path.join(out, "panel.fbx"))
        with open(fbx, "rb") as fh:
            self.assertEqual(fh.read(len(_FBX_MAGIC)), _FBX_MAGIC)
        self.assertFalse(os.path.exists(os.path.join(out, "panel.glb")))


if __name__ == "__main__":
    unittest.main()

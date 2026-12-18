# !/usr/bin/python
# coding=utf-8
"""Tests for :class:`pythontk.ChildPackages` and the pip call under it
(:meth:`pythontk.PackageManager.install_apart`).

pip itself runs, offline: the index is a folder of wheels a few bytes long.
"""

import importlib.machinery
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import pythontk as ptk


def wheel(folder, name, version, *requires, body=""):
    """Write a wheel that holds ``<name>/__init__.py`` and nothing else."""
    info = f"{name}-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"
    metadata += "".join(f"Requires-Dist: {r}\n" for r in requires)
    files = {
        f"{name}/__init__.py": f"__version__ = {version!r}\n{body}",
        f"{info}/METADATA": metadata,
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    files[f"{info}/RECORD"] = "".join(f"{path},,\n" for path in [*files, f"{info}/RECORD"])
    with zipfile.ZipFile(Path(folder) / f"{name}-{version}-py3-none-any.whl", "w") as archive:
        for path, text in files.items():
            archive.writestr(path, text)


class _Index(unittest.TestCase):
    """A cache folder and a package index of this test's own."""

    TOOL = "childtoolkit"

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.index = self.tmp / "index"
        self.index.mkdir()
        env = {
            "PYTHONTK_CACHE_ROOT": str(self.tmp / "cache"),
            "PIP_NO_INDEX": "1",
            "PIP_FIND_LINKS": str(self.index),
            "PIP_NO_CACHE_DIR": "1",
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        }
        patched = mock.patch.dict(os.environ, env)
        patched.start()
        self.addCleanup(patched.stop)

    def stock(self, *toolkits):
        """The index: this pythontk, and a toolkit release for each
        ``(version, requirement on pythontk)``."""
        wheel(self.index, "pythontk", ptk.__version__)
        for version, needs in toolkits:
            wheel(self.index, self.TOOL, version, needs, "somebinary>=2")


class TestInstallApart(_Index):
    def test_only_the_named_packages_at_releases_that_fit(self):
        self.stock(("1.0.0", "pythontk>=0.1"), ("2.0.0", "pythontk>=999"))
        held = self.tmp / "held"
        wheel(self.tmp, "somebinary", "2.1")
        with zipfile.ZipFile(self.tmp / "somebinary-2.1-py3-none-any.whl") as archive:
            archive.extractall(held)
        target = self.tmp / "target"
        got = ptk.PackageManager().install_apart(
            [self.TOOL, f"pythontk=={ptk.__version__}"], str(target), beside=[str(held)]
        )
        # The newer toolkit needs a pythontk this session does not run.
        self.assertEqual(got, [f"{self.TOOL}==1.0.0", f"pythontk=={ptk.__version__}"])
        self.assertEqual(
            sorted(p.name for p in target.iterdir() if not p.name.endswith(".dist-info")),
            [self.TOOL, "pythontk"],
        )

    def test_no_release_that_fits_is_said(self):
        self.stock(("2.0.0", "pythontk>=999"))
        with self.assertRaises(RuntimeError):
            ptk.PackageManager().install_apart(
                [self.TOOL, f"pythontk=={ptk.__version__}"], str(self.tmp / "target"), beside=[]
            )


class TestChildPackages(_Index):
    """Where the toolkit comes from, in order, and what a fetch leaves."""

    def setUp(self):
        super().setUp()
        self.packages = ptk.ChildPackages(self.TOOL)
        # What the toolkit needs beyond pythontk is the child application's own,
        # and no part of a fetch; here the resolver is told it is there.
        wheel(self.index, "somebinary", "2.1")

    def home(self):
        return self.tmp / "cache" / ptk.ChildPackages.CACHE / self.TOOL

    def package_at(self, *parts):
        folder = self.tmp.joinpath(*parts)
        (folder / self.TOOL).mkdir(parents=True)
        (folder / self.TOOL / "__init__.py").write_text("", encoding="utf-8")
        return folder

    def copy_at(self, version):
        folder = self.package_at("cache", ptk.ChildPackages.CACHE, self.TOOL, version)
        (folder / "pythontk").mkdir()
        (folder / "pythontk" / "__init__.py").write_text("", encoding="utf-8")
        return folder

    def test_none_is_said_by_its_absence(self):
        self.assertEqual(list(self.packages.roots()), ["pythontk"])
        self.assertTrue(self.packages.fetchable)
        self.assertFalse(self.packages.agreed)

    def test_a_folder_given_is_the_only_answer(self):
        given = self.package_at("given")
        packages = ptk.ChildPackages(self.TOOL, at=str(given))
        self.assertEqual(packages.roots()[self.TOOL], str(given))
        self.assertFalse(packages.fetchable)
        # A folder that does not hold it is no answer, and a copy does not hide that.
        self.copy_at(ptk.__version__)
        packages = ptk.ChildPackages(self.TOOL, at=str(self.tmp))
        self.assertEqual(list(packages.roots()), ["pythontk"])
        self.assertFalse(packages.fetchable)

    def test_a_bridge_says_what_goes_on_without_it(self):
        class Bridge(ptk.HandoffBridge):
            target_package = self.TOOL

        self.assertEqual(Bridge().toolkit.without, "")
        Bridge.target_without = "it opens plain"
        self.assertEqual(Bridge().toolkit.without, "it opens plain")

    def test_what_this_session_imports_comes_before_a_copy(self):
        here = self.package_at("here")
        self.copy_at(ptk.__version__)
        with mock.patch("sys.path", [str(here), *__import__("sys").path]):
            roots = self.packages.roots()
        self.assertEqual(roots[self.TOOL], str(here))
        self.assertNotEqual(roots["pythontk"], str(here))

    def test_a_checkout_beside_pythontks_is_found(self):
        work = self.tmp / "work"
        held = self.package_at("work", self.TOOL)
        with mock.patch.object(
            ptk.HandoffBridge, "package_roots", return_value={"pythontk": str(work / "pythontk")}
        ):
            self.assertEqual(self.packages.roots()[self.TOOL], str(held))

    def test_looking_downloads_nothing(self):
        self.stock(("1.0.0", "pythontk>=0.1"))
        self.packages.roots(), self.packages.fetchable, self.packages.agreed
        self.assertFalse((self.tmp / "cache").exists())

    def test_a_fetch_brings_the_pair_once(self):
        self.stock(("1.0.0", "pythontk>=0.1"), ("1.2.0", "pythontk>=0.2"), ("2.0.0", "pythontk>=999"))
        old = self.copy_at("0.0.1")
        self.assertTrue(self.packages.agreed)  # yes was said for an earlier release
        self.assertTrue(self.packages.fetchable)
        self.assertEqual(self.packages.roots()[self.TOOL], str(old))  # offline, the old one serves
        self.copy_at("999.0")  # a session on a later release uses that one
        roots = self.packages.fetch()
        mine = self.home() / ptk.__version__
        self.assertEqual(roots, {"pythontk": str(mine), self.TOOL: str(mine)})
        self.assertIn("1.2.0", (mine / self.TOOL / "__init__.py").read_text(encoding="utf-8"))
        self.assertFalse((mine / "somebinary").exists())
        self.assertFalse(self.packages.fetchable)
        self.assertFalse(old.exists())
        self.assertEqual(sorted(p.name for p in self.home().iterdir()), [ptk.__version__, "999.0"])

    def test_a_fetch_that_fails_leaves_what_was(self):
        old = self.copy_at("0.0.1")  # and an empty index
        with self.assertRaises(RuntimeError):
            self.packages.fetch()
        self.assertEqual([p.name for p in self.home().iterdir()], ["0.0.1"])
        self.assertEqual(self.packages.roots()[self.TOOL], str(old))

    def test_half_a_copy_is_no_copy(self):
        self.package_at("cache", ptk.ChildPackages.CACHE, self.TOOL, ptk.__version__)
        self.assertEqual(list(self.packages.roots()), ["pythontk"])
        self.assertTrue(self.packages.fetchable)

    def test_the_child_imports_the_pair_and_nothing_beside_it(self):
        folder = self.copy_at(ptk.__version__)
        (folder / "numpy").mkdir()
        (folder / "numpy" / "__init__.py").write_text("raise ImportError('built for another app')", encoding="utf-8")
        script = ptk.ScriptTemplate.import_text(self.packages.roots()) + (
            f"import pythontk, {self.TOOL}, importlib.util\n"
            f"print({self.TOOL}.__file__)\n"
            "spec = importlib.util.find_spec('numpy')\n"
            "print(spec.origin if spec else None)\n"
        )
        import subprocess

        out = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True).stdout.splitlines()
        self.assertTrue(os.path.samefile(out[0], folder / self.TOOL / "__init__.py"), out)
        self.assertNotIn(str(folder), out[1])


class TestChildModule(_Index):
    """An application that is also a package. Added: 2026-12-16"""

    def setUp(self):
        super().setUp()
        wheel(self.index, "appmodule", "5.0", "numbers2<2", "scriptsonly")
        wheel(self.index, "numbers2", "1.9")
        wheel(self.index, "numbers2", "2.4")
        wheel(self.index, "scriptsonly", "1.0")
        self.module = ptk.ChildModule("appmodule", "about 1 MB", needs=("numbers2",))

    def test_a_fetch_brings_it_with_what_it_needs_for_this_python(self):
        self.assertEqual(self.module.roots(), {})
        self.assertTrue(self.module.fetchable)
        roots = self.module.fetch()
        self.assertEqual(sorted(roots), ["appmodule", "numbers2"])
        folder = Path(roots["appmodule"])
        self.assertEqual(folder.name, "python{}.{}".format(*sys.version_info[:2]))
        self.assertIn("1.9", (folder / "numbers2" / "__init__.py").read_text(encoding="utf-8"))
        self.assertFalse((folder / "scriptsonly").exists())
        self.assertFalse(self.module.fetchable)

    def test_a_copy_serves_one_python_and_every_release_of_the_toolkit(self):
        home = Path(self.module.fetch()["appmodule"]).parent
        (home / "python2.7" / "appmodule").mkdir(parents=True)
        with mock.patch.object(ptk, "__version__", "999.0"):
            self.assertFalse(self.module.fetchable)
        with mock.patch.object(sys, "version_info", (3, 99, 0)):
            self.assertEqual(self.module.roots(), {})
            self.assertFalse(self.module.agreed)  # another download: asked again
        self.assertTrue((home / "python2.7").is_dir())

    def test_a_folder_given_holds_all_of_it_or_nothing(self):
        (self.tmp / "at" / "appmodule").mkdir(parents=True)
        (self.tmp / "at" / "appmodule" / "__init__.py").write_text("", encoding="utf-8")
        self.module.at = str(self.tmp / "at")
        self.assertEqual(self.module.roots(), {})
        (self.tmp / "at" / "numbers2").mkdir()
        (self.tmp / "at" / "numbers2" / "__init__.py").write_text("", encoding="utf-8")
        self.assertEqual(self.module.roots(), dict.fromkeys(("appmodule", "numbers2"), self.module.at))

    def test_a_compiled_package_is_answered_for_once(self):
        """It cannot load twice, and an application's imports the scripts of its own name."""
        folder = self.tmp / "compiled"
        for name, file in (("appmodule", "__init__" + importlib.machinery.EXTENSION_SUFFIXES[0]), ("plain", "__init__.py")):
            (folder / name).mkdir(parents=True)
            (folder / name / file).write_bytes(b"")
        text = ptk.ScriptTemplate.import_text({"appmodule": str(folder), "plain": str(folder)})
        with mock.patch.object(sys, "meta_path", []):
            exec(text, {})
            finder = sys.meta_path[0]
        self.assertTrue(finder.find_spec("appmodule").origin.endswith(importlib.machinery.EXTENSION_SUFFIXES[0]))
        self.assertIsNone(finder.find_spec("appmodule"))
        self.assertIsNotNone(finder.find_spec("plain"))
        self.assertIsNotNone(finder.find_spec("plain"))


if __name__ == "__main__":
    unittest.main()

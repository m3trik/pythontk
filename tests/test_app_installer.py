# !/usr/bin/python
# coding=utf-8
import io
import sys
import unittest
import os
import shutil
import tempfile
import zipfile

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from unittest.mock import patch, MagicMock
from pythontk.core_utils.app_installer import AppInstaller

#: How a platform binary is spelled on disk: fixtures that stand for an
#: archive's real payload name it the way the platform's build would.
_EXE = ".exe" if sys.platform == "win32" else ""


class TestAppInstaller(unittest.TestCase):
    """Tests for AppInstaller — all network-free via mocks and local archives."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="appinstaller_test_")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        # CI points PYTHONTK_TOOLS_DIR at its tools folder for the whole job;
        # a test of where a location resolves must not inherit it.
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("PYTHONTK_TOOLS_DIR", None)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _make_zip(self, inner_path: str, content: bytes = b"fake-exe") -> str:
        """Create a zip at self.tmp/test.zip containing a file at *inner_path*."""
        zip_path = os.path.join(self.tmp, "test.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr(inner_path, content)
        return zip_path

    def _make_platforms(self, url="https://example.com/tool.zip"):
        """Return a platforms dict pointing at a fake URL."""
        return {
            "windows": {"url": url, "type": "zip"},
            "linux": {"url": url, "type": "zip"},
            "darwin": {"url": url, "type": "zip"},
        }

    def _mock_urlopen(self, archive_path):
        """Return a context-manager-compatible mock for urlopen."""
        with open(archive_path, "rb") as fh:
            data = fh.read()

        resp = MagicMock()
        resp.headers = {"Content-Length": str(len(data))}
        resp.read = MagicMock(side_effect=[data, b""])
        return resp

    # ------------------------------------------------------------------
    # _resolve_location
    # ------------------------------------------------------------------

    def test_resolve_location_user(self):
        path = AppInstaller._resolve_location("user")
        self.assertIn(".pythontk", path)
        self.assertTrue(path.endswith("tools"))

    def test_resolve_location_local(self):
        path = AppInstaller._resolve_location("local")
        self.assertTrue(path.endswith("bin"))

    def test_resolve_location_cache_is_the_per_user_cache(self):
        """A downloaded tool is durable: ``location="temp"`` put it in the
        system temp dir, which the OS and every sweep clean, so it downloaded
        again. Its home is the per-user cache (``UserConfig.cache_dir``)."""
        from pythontk.core_utils.user_config import UserConfig

        with patch.dict(os.environ, {UserConfig.CACHE_ROOT_ENV_VAR: self.tmp}):
            os.environ.pop("PYTHONTK_TOOLS_DIR", None)
            self.assertEqual(
                AppInstaller._resolve_location("cache"),
                os.path.join(self.tmp, "tools"),
            )

    def test_resolve_location_env_override(self):
        custom = os.path.join(self.tmp, "custom_tools")
        with patch.dict(os.environ, {"PYTHONTK_TOOLS_DIR": custom}):
            self.assertEqual(AppInstaller._resolve_location("user"), custom)
            self.assertEqual(AppInstaller._resolve_location("local"), custom)

    def test_resolve_location_invalid_raises(self):
        with self.assertRaises(ValueError):
            AppInstaller._resolve_location("invalid")

    # ------------------------------------------------------------------
    # _current_platform
    # ------------------------------------------------------------------

    def test_current_platform_returns_lowercase(self):
        plat = AppInstaller._current_platform()
        self.assertIn(plat, ("windows", "linux", "darwin"))

    # ------------------------------------------------------------------
    # _find_executable
    # ------------------------------------------------------------------

    def test_find_executable_nested(self):
        """Exe buried several levels deep is found."""
        nested = os.path.join(self.tmp, "a", "b", "c")
        os.makedirs(nested)
        exe = os.path.join(nested, f"mytool{_EXE}")
        with open(exe, "w") as f:
            f.write("x")
        result = AppInstaller._find_executable(self.tmp, "mytool")
        self.assertIsNotNone(result)
        self.assertTrue(result.lower().endswith(f"mytool{_EXE}"))

    def test_find_executable_exact_name(self):
        """Exact name match without .exe extension."""
        os.makedirs(os.path.join(self.tmp, "bin"))
        exe = os.path.join(self.tmp, "bin", "ffmpeg")
        with open(exe, "w") as f:
            f.write("x")
        result = AppInstaller._find_executable(self.tmp, "ffmpeg")
        self.assertIsNotNone(result)

    def test_find_executable_not_found(self):
        result = AppInstaller._find_executable(self.tmp, "nonexistent")
        self.assertIsNone(result)

    # ------------------------------------------------------------------
    # _extract (zip)
    # ------------------------------------------------------------------

    def test_extract_zip(self):
        zip_path = self._make_zip("bin/tool.exe", b"\x00" * 10)
        dest = os.path.join(self.tmp, "extracted")
        os.makedirs(dest)
        AppInstaller._extract(zip_path, dest, "zip")
        self.assertTrue(os.path.isfile(os.path.join(dest, "bin", "tool.exe")))

    # ------------------------------------------------------------------
    # _verify_hash
    # ------------------------------------------------------------------

    def test_verify_hash_pass(self):
        import hashlib

        content = b"hello world"
        path = os.path.join(self.tmp, "file.bin")
        with open(path, "wb") as f:
            f.write(content)
        h = hashlib.sha256(content).hexdigest()
        # Should not raise
        AppInstaller._verify_hash(path, h)

    def test_verify_hash_fail(self):
        path = os.path.join(self.tmp, "file.bin")
        with open(path, "wb") as f:
            f.write(b"data")
        with self.assertRaises(RuntimeError):
            AppInstaller._verify_hash(path, "0" * 64)
        # File should be deleted on mismatch
        self.assertFalse(os.path.exists(path))

    # ------------------------------------------------------------------
    # _download (mocked)
    # ------------------------------------------------------------------

    def test_download_with_callback(self):
        """Progress callback receives (downloaded, total) tuple."""
        zip_path = self._make_zip("bin/x.exe")
        resp = self._mock_urlopen(zip_path)

        progress_calls = []

        def cb(downloaded, total):
            progress_calls.append((downloaded, total))

        dest = os.path.join(self.tmp, "out.zip")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            AppInstaller._download("https://example.com/x.zip", dest, cb)

        self.assertTrue(os.path.isfile(dest))
        self.assertGreater(len(progress_calls), 0)
        # Last call should have downloaded == total
        last_dl, total = progress_calls[-1]
        self.assertEqual(last_dl, total)

    def test_download_closes_response(self):
        """Regression: _download must release the urlopen response (its
        underlying socket) deterministically via a context manager instead
        of leaving it dangling until GC finalizes the HTTPResponse."""
        zip_path = self._make_zip("bin/y.exe")
        resp = self._mock_urlopen(zip_path)

        dest = os.path.join(self.tmp, "closed.zip")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            AppInstaller._download("https://example.com/y.zip", dest)

        # The response object is entered and exited as a context manager,
        # so its socket is closed immediately rather than on GC.
        resp.__enter__.assert_called_once()
        resp.__exit__.assert_called_once()
        self.assertTrue(os.path.isfile(dest))

    def test_download_rejects_a_truncated_transfer(self):
        """A graceful mid-body close must not read as a finished download.

        ``http.client.HTTPResponse.read(amt)`` deliberately does NOT raise
        ``IncompleteRead`` when the peer closes cleanly part-way through, so an
        empty read is indistinguishable from a real EOF. Left unreconciled, a
        half-received file returned as success -- and for the ``nsis`` installer
        type, which RUNS the download and re-runs it elevated on WinError 740,
        that put a truncated binary behind a UAC prompt.
        """
        body = b"x" * 80_000
        resp = MagicMock()
        resp.headers = {"Content-Length": "200000"}  # server promised more
        resp.read = MagicMock(side_effect=[body, b""])

        dest = os.path.join(self.tmp, "truncated.bin")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            with self.assertRaisesRegex(RuntimeError, "80000 of 200000"):
                AppInstaller._download("https://example.com/big.exe", dest)

    def test_download_allows_a_response_with_no_declared_length(self):
        """A chunked response has no Content-Length; the check must not fire."""
        body = b"y" * 1024
        resp = MagicMock()
        resp.headers = {}  # chunked: nothing declared
        resp.read = MagicMock(side_effect=[body, b""])

        dest = os.path.join(self.tmp, "chunked.bin")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            AppInstaller._download("https://example.com/chunked.bin", dest)
        self.assertEqual(os.path.getsize(dest), len(body))

    def test_download_accepts_an_exactly_complete_transfer(self):
        """The guard must not reject the normal case."""
        body = b"z" * 4096
        resp = MagicMock()
        resp.headers = {"Content-Length": str(len(body))}
        resp.read = MagicMock(side_effect=[body, b""])

        dest = os.path.join(self.tmp, "complete.bin")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            AppInstaller._download("https://example.com/complete.bin", dest)
        self.assertEqual(os.path.getsize(dest), len(body))

    def test_a_corrupt_archive_surfaces_as_the_documented_runtime_error(self):
        """ensure() promises RuntimeError; the stdlib raises something else.

        A truncated or HTML-error-page download raises tarfile.ReadError /
        zipfile.BadZipFile / EOFError, none of which derive from RuntimeError,
        OSError or LookupError -- the trio every resolve_* consumer catches
        precisely because this method documents RuntimeError. They escaped all
        three and reached the artist as a raw tar error instead of the
        fix-shaped "install it by hand" message.
        """

        def fake_download(url, dest, progress_callback=None):
            with open(dest, "wb") as fh:
                fh.write(b"BZh91AY&SY" + b"\x00" * 500)

        platforms = {
            "linux": {"url": "https://example.invalid/x.tar.bz2", "type": "tar.bz2"}
        }
        with (
            patch.object(AppInstaller, "_download", staticmethod(fake_download)),
            patch.object(
                AppInstaller, "_resolve_location", staticmethod(lambda loc: self.tmp)
            ),
            patch(
                "pythontk.core_utils.app_installer.platform.system",
                return_value="Linux",
            ),
            # a prior test may have registered a tool of this name; ensure()
            # returns early on an existing install, which would skip the extract
            patch.object(AppInstaller, "get_path", staticmethod(lambda *a, **k: None)),
        ):
            with self.assertRaisesRegex(RuntimeError, "Could not extract") as ctx:
                AppInstaller.ensure(
                    "corrupt-archive-probe",
                    platforms=platforms,
                    executable="toktx",
                    version="4.4.2",
                )
        # the real cause stays chained for anyone debugging
        self.assertIsNotNone(ctx.exception.__cause__)

    # ------------------------------------------------------------------
    # Catalog
    # ------------------------------------------------------------------

    def test_catalog_roundtrip(self):
        AppInstaller._catalog_write(self.tmp, "mytool", "/path/to/exe", "1.0")
        entry = AppInstaller._catalog_read(self.tmp, "mytool")
        self.assertIsNotNone(entry)
        self.assertEqual(entry["path"], "/path/to/exe")
        self.assertEqual(entry["version"], "1.0")

    def test_catalog_read_missing(self):
        entry = AppInstaller._catalog_read(self.tmp, "nothere")
        self.assertIsNone(entry)

    def test_catalog_multiple_tools(self):
        AppInstaller._catalog_write(self.tmp, "a", "/a", "1")
        AppInstaller._catalog_write(self.tmp, "b", "/b", "2")
        self.assertEqual(AppInstaller._catalog_read(self.tmp, "a")["path"], "/a")
        self.assertEqual(AppInstaller._catalog_read(self.tmp, "b")["path"], "/b")

    # ------------------------------------------------------------------
    # get_path
    # ------------------------------------------------------------------

    def test_get_path_finds_on_system_path(self):
        """If shutil.which finds it, get_path returns the result."""
        with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
            result = AppInstaller.get_path("ffmpeg")
        self.assertEqual(result, "/usr/bin/ffmpeg")

    def test_get_path_finds_in_catalog(self):
        """Falls back to managed catalog when not on PATH."""
        exe = os.path.join(self.tmp, "mytool.exe")
        with open(exe, "w") as f:
            f.write("x")
        AppInstaller._catalog_write(self.tmp, "mytool", exe, "1.0")

        with patch("shutil.which", return_value=None):
            with patch.object(AppInstaller, "_resolve_location", return_value=self.tmp):
                result = AppInstaller.get_path("mytool")
        self.assertEqual(result, exe)

    def test_get_path_returns_none_when_not_found(self):
        with patch("shutil.which", return_value=None):
            with patch.object(AppInstaller, "_resolve_location", return_value=self.tmp):
                result = AppInstaller.get_path("nonexistent")
        self.assertIsNone(result)

    # ------------------------------------------------------------------
    # add_to_path
    # ------------------------------------------------------------------

    def test_get_path_add_to_path_true(self):
        """add_to_path=True injects the exe's parent dir into os.environ PATH."""
        sub = os.path.join(self.tmp, "deep", "bin")
        os.makedirs(sub)
        exe = os.path.join(sub, "mytool.exe")
        with open(exe, "w") as f:
            f.write("x")
        AppInstaller._catalog_write(self.tmp, "mytool", exe, "1.0")

        original_path = os.environ.get("PATH", "")
        try:
            with patch("shutil.which", return_value=None):
                with patch.object(
                    AppInstaller, "_resolve_location", return_value=self.tmp
                ):
                    AppInstaller.get_path("mytool", add_to_path=True)
            self.assertIn(sub.lower(), os.environ["PATH"].lower())
        finally:
            os.environ["PATH"] = original_path

    def test_get_path_add_to_path_false(self):
        """add_to_path=False (default) does NOT modify os.environ PATH."""
        sub = os.path.join(self.tmp, "notouch", "bin")
        os.makedirs(sub)
        exe = os.path.join(sub, "mytool2.exe")
        with open(exe, "w") as f:
            f.write("x")
        AppInstaller._catalog_write(self.tmp, "mytool2", exe, "1.0")

        original_path = os.environ.get("PATH", "")
        try:
            with patch("shutil.which", return_value=None):
                with patch.object(
                    AppInstaller, "_resolve_location", return_value=self.tmp
                ):
                    AppInstaller.get_path("mytool2")
            self.assertNotIn(sub.lower(), os.environ["PATH"].lower())
        finally:
            os.environ["PATH"] = original_path

    def test_ensure_add_to_path_false(self):
        """ensure(add_to_path=False) skips PATH injection."""
        zip_path = self._make_zip(f"bin/nopath{_EXE}", b"FAKE")
        resp = self._mock_urlopen(zip_path)
        install_dir = os.path.join(self.tmp, "nopath_dir")

        original_path = os.environ.get("PATH", "")
        try:
            with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
                with patch.object(
                    AppInstaller, "_resolve_location", return_value=install_dir
                ):
                    with patch("shutil.which", return_value=None):
                        result = AppInstaller.ensure(
                            "nopath",
                            platforms=self._make_platforms(),
                            add_to_path=False,
                        )
            exe_dir = os.path.dirname(result).lower()
            self.assertNotIn(exe_dir, os.environ["PATH"].lower())
        finally:
            os.environ["PATH"] = original_path

    def test_ensure_puts_an_already_installed_tool_on_path_too(self):
        """Regression (2026-09-23): add_to_path was honored only by the call
        that DOWNLOADED the tool. A second ensure() found it in the catalog and
        returned early, leaving it on no PATH -- so a caller that then ran the
        command by name got "not found" for a tool ensure() had just vouched
        for."""
        tool_dir = os.path.join(self.tmp, "tools", "catalogued")
        os.makedirs(tool_dir)
        exe = os.path.join(tool_dir, "catalogued.exe")
        with open(exe, "wb") as fh:
            fh.write(b"FAKE")
        AppInstaller._catalog_write(self.tmp, "catalogued", exe, None)

        original_path = os.environ.get("PATH", "")
        try:
            with (
                patch("shutil.which", return_value=None),
                patch.object(AppInstaller, "_resolve_location", return_value=self.tmp),
                patch.object(AppInstaller, "_download") as download,
            ):
                result = AppInstaller.ensure(
                    "catalogued", platforms=self._make_platforms()
                )
            download.assert_not_called()
            self.assertEqual(result, exe)
            self.assertIn(tool_dir.lower(), os.environ["PATH"].lower())
        finally:
            os.environ["PATH"] = original_path

    def test_ensure_places_a_bare_binary_under_the_tools_name(self):
        """The ``binary`` type: nothing to unpack, and the file is renamed
        from its build label (``tool-windows-amd64.exe``) to the command
        discovery looks for."""
        download = os.path.join(self.tmp, "payload.bin")
        with open(download, "wb") as fh:
            fh.write(b"MZ-fake-binary")
        resp = self._mock_urlopen(download)
        install_dir = os.path.join(self.tmp, "managed")
        url = "https://example.com/releases/tunnelcli-windows-amd64.exe"
        platforms = {
            plat: {"url": url, "type": "binary"}
            for plat in ("windows", "linux", "darwin")
        }
        original_path = os.environ.get("PATH", "")
        try:
            with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
                with patch.object(
                    AppInstaller, "_resolve_location", return_value=install_dir
                ):
                    with patch("shutil.which", return_value=None):
                        result = AppInstaller.ensure("tunnelcli", platforms=platforms)
        finally:
            os.environ["PATH"] = original_path

        expected = "tunnelcli.exe" if sys.platform == "win32" else "tunnelcli"
        self.assertEqual(os.path.basename(result), expected)
        with open(result, "rb") as fh:
            self.assertEqual(fh.read(), b"MZ-fake-binary")
        self.assertFalse(
            os.path.exists(os.path.join(install_dir, "tunnelcli-windows-amd64.exe")),
            "the download was copied, not moved into place",
        )
        self.assertEqual(
            AppInstaller._catalog_read(install_dir, "tunnelcli")["path"], result
        )

    # ------------------------------------------------------------------
    # ensure (integration, mocked network)
    # ------------------------------------------------------------------

    def test_ensure_downloads_and_extracts(self):
        """Full lifecycle: download → extract → discover → catalog."""
        zip_path = self._make_zip(f"nested/bin/cooltool{_EXE}", b"FAKEBIN")
        resp = self._mock_urlopen(zip_path)
        install_dir = os.path.join(self.tmp, "managed")

        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            with patch.object(
                AppInstaller, "_resolve_location", return_value=install_dir
            ):
                with patch("shutil.which", return_value=None):
                    result = AppInstaller.ensure(
                        "cooltool",
                        platforms=self._make_platforms(),
                        version="2.0",
                    )

        self.assertTrue(os.path.isfile(result))
        self.assertIn("cooltool", result.lower())

        # Catalog entry created
        entry = AppInstaller._catalog_read(install_dir, "cooltool")
        self.assertIsNotNone(entry)
        self.assertEqual(entry["version"], "2.0")

    def test_ensure_skips_download_when_on_path(self):
        """If already on PATH, no download occurs."""
        with patch("shutil.which", return_value="/usr/bin/ffmpeg"):
            result = AppInstaller.ensure("ffmpeg", platforms=self._make_platforms())
        self.assertEqual(result, "/usr/bin/ffmpeg")

    @unittest.skipIf(sys.platform == "win32", "POSIX permission bits")
    def test_extract_zip_keeps_the_members_permission_bits(self):
        """ZipFile drops them: a tool's second binary (ffprobe beside ffmpeg)
        landed unrunnable. setuid is never granted."""
        zip_path = os.path.join(self.tmp, "modes.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name, mode in (
                ("bin/tool", 0o755),
                ("bin/helper", 0o4755),
                ("README", 0o644),
            ):
                info = zipfile.ZipInfo(name)
                info.external_attr = mode << 16
                zf.writestr(info, b"x")
        dest = os.path.join(self.tmp, "out")
        AppInstaller._extract(zip_path, dest, "zip")
        mode = lambda *p: os.stat(os.path.join(dest, *p)).st_mode & 0o7777  # noqa: E731
        self.assertEqual(mode("bin", "tool"), 0o755)
        self.assertEqual(mode("bin", "helper"), 0o755)  # the setuid bit is dropped
        self.assertEqual(mode("README"), 0o644)

    @unittest.skipIf(sys.platform == "win32", "POSIX permission bits")
    def test_extract_zip_never_grants_group_or_other_write(self):
        """The tar path's ``filter="data"`` strips group/other write; zip kept
        them, so a member recorded 0o777 landed world-writable -- a tool
        binary any local user could replace before it next ran."""
        zip_path = os.path.join(self.tmp, "writable.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            for name, mode in (("bin/tool", 0o777), ("share/data", 0o666)):
                info = zipfile.ZipInfo(name)
                info.external_attr = mode << 16
                zf.writestr(info, b"x")
        dest = os.path.join(self.tmp, "out")
        AppInstaller._extract(zip_path, dest, "zip")
        mode = lambda *p: os.stat(os.path.join(dest, *p)).st_mode & 0o7777  # noqa: E731
        self.assertEqual(mode("bin", "tool"), 0o755)
        self.assertEqual(mode("share", "data"), 0o644)

    def test_platform_entry_matches_the_cpu_not_just_the_os(self):
        """An x86_64 Linux build on an arm64 machine installs fine and then
        fails "Exec format error" at first use: an arch key wins, and a Linux
        build declared for another CPU is refused up front."""
        table = {
            "linux": {"url": "x86", "arch": "x86_64"},
            "linux-arm64": {"url": "arm"},
            "windows": {"url": "win", "arch": "x86_64"},
        }
        with patch.object(AppInstaller, "_current_platform", return_value="linux"):
            with patch("platform.machine", return_value="aarch64"):
                self.assertEqual(AppInstaller._platform_entry(table)[0], "linux-arm64")
                with self.assertRaisesRegex(LookupError, "arm64"):
                    AppInstaller._platform_entry({"linux": table["linux"]}, "tool")
            with patch("platform.machine", return_value="x86_64"):
                self.assertEqual(AppInstaller._platform_entry(table)[0], "linux")
        # Windows (and macOS) run x86_64 builds on arm64 under emulation.
        with patch.object(AppInstaller, "_current_platform", return_value="windows"):
            with patch("platform.machine", return_value="ARM64"):
                self.assertEqual(AppInstaller._platform_entry(table)[0], "windows")

    def test_ensure_raises_for_unknown_platform(self):
        with self.assertRaises(LookupError):
            AppInstaller.ensure("tool", platforms={"fakeos": {"url": "x"}})

    def test_ensure_with_hash_verification(self):
        """SHA-256 is checked when provided."""
        import hashlib

        zip_path = self._make_zip(f"bin/verified{_EXE}", b"VERIFIED")
        with open(zip_path, "rb") as f:
            h = hashlib.sha256(f.read()).hexdigest()

        resp = self._mock_urlopen(zip_path)
        install_dir = os.path.join(self.tmp, "hashed")
        plat = AppInstaller._current_platform()

        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp):
            with patch.object(
                AppInstaller, "_resolve_location", return_value=install_dir
            ):
                with patch("shutil.which", return_value=None):
                    result = AppInstaller.ensure(
                        "verified",
                        platforms=self._make_platforms(),
                        sha256={plat: h},
                    )

        self.assertTrue(os.path.isfile(result))

    def test_ensure_update_redownloads(self):
        """update=True triggers a fresh download even if already installed."""
        # First install
        zip_path = self._make_zip(f"bin/upd{_EXE}", b"V1")
        resp1 = self._mock_urlopen(zip_path)
        install_dir = os.path.join(self.tmp, "upd")

        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp1):
            with patch.object(
                AppInstaller, "_resolve_location", return_value=install_dir
            ):
                with patch("shutil.which", return_value=None):
                    AppInstaller.ensure(
                        "upd", platforms=self._make_platforms(), version="1"
                    )

        # Update
        zip_path2 = self._make_zip(f"bin/upd{_EXE}", b"V2")
        resp2 = self._mock_urlopen(zip_path2)

        with patch("pythontk.net_utils.remote_file.urlopen", return_value=resp2):
            with patch.object(
                AppInstaller, "_resolve_location", return_value=install_dir
            ):
                with patch("shutil.which", return_value=None):
                    result = AppInstaller.ensure(
                        "upd",
                        platforms=self._make_platforms(),
                        version="2",
                        update=True,
                    )

        self.assertTrue(os.path.isfile(result))
        entry = AppInstaller._catalog_read(install_dir, "upd")
        self.assertEqual(entry["version"], "2")

    # ------------------------------------------------------------------
    # A managed tool answers to its pin
    # ------------------------------------------------------------------

    def _cataloged(self, name: str, version, content: bytes = b"old") -> str:
        """A tool installed as :meth:`AppInstaller.ensure` leaves one: its
        executable in ``<name>_<version>`` under ``self.tmp``, cataloged."""
        folder = os.path.join(self.tmp, f"{name}_{version}" if version else name)
        os.makedirs(folder)
        exe = os.path.join(folder, f"{name}{_EXE}")
        with open(exe, "wb") as fh:
            fh.write(content)
        AppInstaller._catalog_write(self.tmp, name, exe, version)
        return exe

    def test_get_path_takes_a_cataloged_tool_only_at_the_version_asked(self):
        """Asked for a version, a cataloged tool of another, or of none, is
        not it; asked for none, any is. Found 2026-11-23: a bumped pin never
        reinstalled for an existing user, since every resolver asks here
        first and the catalog was read by name alone."""
        exe = self._cataloged("pinned", "1.0")
        loose = self._cataloged("loose", None)
        with patch("shutil.which", return_value=None):
            with patch.object(AppInstaller, "_resolve_location", return_value=self.tmp):
                self.assertEqual(AppInstaller.get_path("pinned"), exe)
                self.assertEqual(AppInstaller.get_path("pinned", version="1.0"), exe)
                self.assertIsNone(AppInstaller.get_path("pinned", version="2.0"))
                self.assertIsNone(AppInstaller.get_path("loose", version="2.0"))
                self.assertEqual(AppInstaller.get_path("loose"), loose)
                with patch.dict(os.environ, {"PATH": ""}):
                    AppInstaller.get_path("pinned", version="2.0", add_to_path=True)
                    self.assertEqual(os.environ["PATH"], "", "another version never joins PATH")

    def test_get_path_takes_a_tool_on_path_whatever_the_version_asked(self):
        """A tool on ``PATH`` is the person's own install: its version is not
        the installer's to know, so it answers any pin."""
        with patch("shutil.which", return_value="/usr/bin/pinned"):
            self.assertEqual(AppInstaller.get_path("pinned", version="2.0"), "/usr/bin/pinned")

    def test_ensure_installs_the_pin_over_a_cataloged_tool_of_another_version(self):
        """A pin that moved is installed without ``update``: the catalog then
        names the new version, and the old version's folder is gone (a
        ``PATH`` an earlier run left pointing at it finds nothing)."""
        old = self._cataloged("pinned", "1.0")
        zip_path = self._make_zip(f"bin/pinned{_EXE}", b"new")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=self._mock_urlopen(zip_path)):
            with patch.object(AppInstaller, "_resolve_location", return_value=self.tmp):
                with patch("shutil.which", return_value=None):
                    result = AppInstaller.ensure(
                        "pinned", platforms=self._make_platforms(), version="2.0", add_to_path=False
                    )
                    again = AppInstaller.ensure(
                        "pinned", platforms=self._make_platforms(), version="2.0", add_to_path=False
                    )
        self.assertNotEqual(result, old)
        with open(result, "rb") as fh:
            self.assertEqual(fh.read(), b"new")
        self.assertEqual(again, result, "the pin, once installed, is found")
        self.assertEqual(AppInstaller._catalog_read(self.tmp, "pinned")["version"], "2.0")
        self.assertFalse(os.path.exists(os.path.dirname(old)), "the version it replaced is removed")

    def test_ensure_keeps_a_replaced_tool_that_is_not_in_a_folder_of_its_own(self):
        """Only a folder this installer made for the tool is removed: a
        cataloged path elsewhere (written by hand, or by another layout) is
        left where it is."""
        elsewhere = os.path.join(self.tmp, "elsewhere", f"pinned{_EXE}")
        os.makedirs(os.path.dirname(elsewhere))
        with open(elsewhere, "wb") as fh:
            fh.write(b"old")
        AppInstaller._catalog_write(self.tmp, "pinned", elsewhere, "1.0")
        zip_path = self._make_zip(f"bin/pinned{_EXE}", b"new")
        with patch("pythontk.net_utils.remote_file.urlopen", return_value=self._mock_urlopen(zip_path)):
            with patch.object(AppInstaller, "_resolve_location", return_value=self.tmp):
                with patch("shutil.which", return_value=None):
                    AppInstaller.ensure(
                        "pinned", platforms=self._make_platforms(), version="2.0", add_to_path=False
                    )
        self.assertTrue(os.path.isfile(elsewhere))

    def test_a_replaced_version_goes_from_a_tools_folder_that_is_a_drives_root(self):
        """The root ends in a separator already: the path was held against it
        with a second one, matched nothing, and every old version stayed."""
        root = os.path.abspath(os.sep)
        old = os.path.join(root, "pinned_1.0")
        replaced = {"path": os.path.join(old, "pinned"), "version": "1.0"}
        with patch("pythontk.core_utils.app_installer.shutil.rmtree") as rmtree:
            AppInstaller._remove_replaced(root, "pinned", replaced, os.path.join(root, "pinned_2.0"))
        rmtree.assert_called_once_with(os.path.normcase(old), ignore_errors=True)

    def test_every_resolver_that_pins_a_version_asks_for_it(self):
        """Each ``resolve_*`` asks the catalog for the version it would
        install, so a tool cataloged at an older pin reads as not installed
        there and the install follows."""
        from pythontk.audio_utils import narrator
        from pythontk.core_utils.app_launcher import AppLauncher
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert
        from pythontk.file_utils.mesh_convert import _fbx2gltf
        from pythontk.file_utils.mesh_convert.gltf_validator import GltfValidator
        from pythontk.file_utils.uv_unwrap import UvUnwrap
        from pythontk.img_utils import ktx2_encoder

        asked = {}

        def get_path(name, *args, **kwargs):
            asked[name] = kwargs.get("version")
            return None

        engine = UvUnwrap._spec("bff")
        with (
            patch("shutil.which", return_value=None),
            patch("os.path.isfile", return_value=False),
            patch.dict(os.environ),
            patch.object(AppLauncher, "resolve_app_path", return_value=None),
            patch.object(AppInstaller, "get_path", staticmethod(get_path)),
            patch.object(AppInstaller, "consent", staticmethod(lambda *a, **k: False)),
        ):
            os.environ.pop(engine.env_var, None)
            GltfValidator.resolve(auto_install=False)
            MeshConvert.resolve_binary(required=False, auto_install=False)
            UvUnwrap.resolve_engine("bff", required=False)
            ktx2_encoder.Ktx2Encoder.resolve_toktx(required=False)
            with self.assertRaises(FileNotFoundError):
                narrator.SherpaKokoro._ensure("engine", {}, "engine", "9.9", {}, True, "The engine")
        self.assertEqual(
            asked,
            {
                GltfValidator.TOOL_NAME: GltfValidator.VERSION,
                MeshConvert.TOOL_NAME: _fbx2gltf.FBX2GLTF_VERSION,
                engine.install["tool_name"]: engine.install["version"],
                ktx2_encoder.Ktx2Encoder.TOOL_NAME: ktx2_encoder.KTX_SOFTWARE_VERSION,
                "engine": "9.9",
            },
        )

    # ------------------------------------------------------------------
    # URL handling
    # ------------------------------------------------------------------

    def test_guess_archive_type_with_query_params(self):
        """Query strings shouldn't confuse archive type detection."""
        url = "https://example.com/tool.tar.gz?token=abc&v=1"
        self.assertEqual(AppInstaller._guess_archive_type(url), "tar.gz")

    def test_filename_from_url_strips_query(self):
        url = "https://example.com/path/tool-1.0.zip?sig=xyz"
        self.assertEqual(AppInstaller._filename_from_url(url), "tool-1.0.zip")

    # ------------------------------------------------------------------
    # Tar path-traversal protection
    # ------------------------------------------------------------------

    def test_extract_tar_rejects_path_traversal(self):
        """Tar members with '../' must be rejected."""
        import io
        import tarfile as _tf

        tar_path = os.path.join(self.tmp, "evil.tar")
        with _tf.open(tar_path, "w") as tf:
            info = _tf.TarInfo(name="../../../etc/passwd")
            info.size = 5
            tf.addfile(info, io.BytesIO(b"owned"))

        dest = os.path.join(self.tmp, "safe_dest")
        os.makedirs(dest)
        # Python 3.12+ raises tarfile.OutsideDestinationError (TarError subclass)
        # before our own RuntimeError fires. Accept either.
        with self.assertRaises((RuntimeError, _tf.TarError)):
            AppInstaller._extract(tar_path, dest, "tar")

    def test_extract_zip_rejects_path_traversal(self):
        """Zip members with '../' must be rejected (zip-slip)."""
        zip_path = os.path.join(self.tmp, "evil.zip")
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("../../../etc/shadow", "owned")

        dest = os.path.join(self.tmp, "safe_dest_zip")
        os.makedirs(dest)
        with self.assertRaises(RuntimeError):
            AppInstaller._extract(zip_path, dest, "zip")

    def test_extract_tar_rejects_a_sibling_that_extends_the_destination(self):
        """A '..' hop into a sibling whose name merely EXTENDS the destination
        ('safe_dest_old' beside 'safe_dest') is still an escape.

        Specifically the TAR guard: its compare never landed on a separator
        boundary, so a bare startswith accepted this outright. (The zip guard
        always had the boundary -- asserting this through a zip would pass
        either way and prove nothing.) Only reachable on interpreters without
        ``tarfile.data_filter``, which is the branch this exercises; where the
        stdlib filter exists it rejects the member first.
        """
        import io
        import tarfile as _tf

        dest = os.path.join(self.tmp, "sibling_dest")
        os.makedirs(dest)
        # ../sibling_dest_old/x -> a real sibling directory, not a child.
        member = "../" + os.path.basename(dest) + "_old/x"

        tar_path = os.path.join(self.tmp, "sibling.tar")
        with _tf.open(tar_path, "w") as tf:
            info = _tf.TarInfo(name=member)
            info.size = 5
            tf.addfile(info, io.BytesIO(b"owned"))

        with self.assertRaises((RuntimeError, _tf.TarError)):
            AppInstaller._extract(tar_path, dest, "tar")
        # And nothing was written outside the destination.
        self.assertFalse(os.path.exists(dest + "_old"))

    def test_extract_zip_allows_normal_members(self):
        """Normal zip members still extract fine after zip-slip protection."""
        zip_path = self._make_zip("subdir/tool.exe", b"OK")
        dest = os.path.join(self.tmp, "normal_zip")
        os.makedirs(dest)
        AppInstaller._extract(zip_path, dest, "zip")
        self.assertTrue(os.path.isfile(os.path.join(dest, "subdir", "tool.exe")))

    # ------------------------------------------------------------------
    # "nsis" type: a silent installer run stands in for extraction
    # ------------------------------------------------------------------

    def test_guess_archive_type_never_infers_a_runnable_type(self):
        """``nsis`` RUNS the download, so it is opt-in only: an ``.exe`` URL
        with no explicit type must not be guessed into it."""
        self.assertNotEqual(
            AppInstaller._guess_archive_type(
                "https://x.example/Tool-1.0-Windows-x64.exe"
            ),
            "nsis",
        )

    def test_extract_nsis_runs_the_installer_silently_into_dest(self):
        """An NSIS installer is "extracted" by running it with ``/S`` and an
        UNQUOTED ``/D=<dest>`` as the LAST argument: NSIS reads the rest of
        the command line as the directory, spaces included, and a quoted
        ``/D`` is rejected -- so the command line is a string, never a list
        ``list2cmdline`` would quote."""
        installer = os.path.join(self.tmp, "Tool-Windows-x64.exe")
        dest = os.path.join(self.tmp, "with space", "tool_1.0")
        calls = []

        def fake_run(cmdline, **kw):
            calls.append(cmdline)
            return MagicMock(returncode=0)

        with patch.object(AppInstaller, "_current_platform", return_value="windows"):
            with patch(
                "pythontk.core_utils.app_installer.subprocess.run",
                side_effect=fake_run,
            ):
                AppInstaller._extract(installer, dest, "nsis")
        self.assertEqual(len(calls), 1)
        cmdline = calls[0]
        self.assertIsInstance(cmdline, str)
        self.assertTrue(cmdline.startswith(f'"{installer}" /S '), cmdline)
        self.assertTrue(cmdline.endswith(f"/D={dest}"), cmdline)
        self.assertNotIn('"/D=', cmdline)

    def test_extract_nsis_elevates_when_the_installer_requests_admin(self):
        """WinError 740 (elevation required) re-runs through the UAC path."""
        installer = os.path.join(self.tmp, "Tool.exe")
        dest = os.path.join(self.tmp, "tool")
        denied = OSError(22, "The requested operation requires elevation")
        denied.winerror = 740
        with patch.object(AppInstaller, "_current_platform", return_value="windows"):
            with patch(
                "pythontk.core_utils.app_installer.subprocess.run",
                side_effect=denied,
            ):
                with patch.object(
                    AppInstaller, "_run_elevated", return_value=0
                ) as elevated:
                    AppInstaller._extract(installer, dest, "nsis")
        elevated.assert_called_once_with(installer, f"/S /D={dest}")

    def test_extract_nsis_nonzero_exit_raises(self):
        installer = os.path.join(self.tmp, "Tool.exe")
        with patch.object(AppInstaller, "_current_platform", return_value="windows"):
            with patch(
                "pythontk.core_utils.app_installer.subprocess.run",
                return_value=MagicMock(returncode=2),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    AppInstaller._extract(
                        installer, os.path.join(self.tmp, "t"), "nsis"
                    )
        self.assertIn("exit code 2", str(ctx.exception))

    def test_extract_nsis_refuses_off_windows(self):
        with patch.object(AppInstaller, "_current_platform", return_value="linux"):
            with self.assertRaises(RuntimeError):
                AppInstaller._extract("tool.exe", self.tmp, "nsis")

    # ------------------------------------------------------------------
    # consent: the one prompt policy every resolve_*(auto_install=...) shares
    # ------------------------------------------------------------------

    def test_a_canceled_download_leaves_nothing_behind(self):
        """A progress callback stops a download by raising ``OperationCancelled``
        (a ``BaseException``): the half-written archive goes with it."""
        from pythontk import OperationCancelled

        def stop(done, total):
            raise OperationCancelled("canceled")

        archive = self._make_zip("tool")
        with (
            patch("pythontk.net_utils.remote_file.RemoteFile.open", return_value=self._mock_urlopen(archive)),
            patch.object(AppInstaller, "get_path", return_value=None),
            patch.object(AppInstaller, "_resolve_location", return_value=os.path.join(self.tmp, "tools")),
            self.assertRaises(OperationCancelled),
        ):
            AppInstaller.ensure("tool", self._make_platforms(), progress_callback=stop)
        self.assertEqual(os.listdir(os.path.join(self.tmp, "tools")), [])

    def test_every_resolver_tells_its_prompt_how_far_the_download_is(self):
        """One object asks and is told: a panel shows the progress of each
        managed download, not of the ones that thought of it."""
        import pythontk as ptk
        from pythontk.file_utils.mesh_convert.gltf_validator import GltfValidator

        class Prompt:
            def __call__(self, question):
                return True

            def progress(self, done, total):
                """Told."""

        resolvers = {
            "ktx2": lambda p: ptk.ImgUtils.resolve_ktx2_encoder(auto_install=True, prompt=p),
            "fbx2gltf": lambda p: ptk.MeshConvert.resolve_binary(auto_install=True, prompt=p),
            "ffmpeg": lambda p: ptk.VidUtils.resolve_ffmpeg(auto_install=True, prompt=p),
            "cloudflared": lambda p: ptk.ShareTunnel.settle("cloudflared", prompt=p),
            "gltf validator": lambda p: GltfValidator.resolve(auto_install=True, prompt=p),
            "narrator": lambda p: ptk.Narrator(prompt=p).engine.program(),
        }
        if sys.platform == "win32":  # BFF ships Windows builds only
            resolvers["bff"] = lambda p: ptk.UvUnwrap.resolve_engine("bff", auto_install=True, prompt=p)
        for name, resolve in resolvers.items():
            prompt = Prompt()
            with (
                self.subTest(tool=name),
                patch("shutil.which", return_value=None),
                patch("pythontk.img_utils.ktx2_encoder.Ktx2Encoder.available", return_value=False),
                patch("pythontk.core_utils.app_launcher.AppLauncher.resolve_app_path", return_value=None),
                patch.object(ptk.ShareTunnel, "executable", return_value=None),
                patch.object(AppInstaller, "get_path", return_value=None),
                patch.object(AppInstaller, "ensure", return_value="C:/tools/tool.exe") as ensure,
            ):
                resolve(prompt)
                self.assertEqual(ensure.call_args.kwargs["progress_callback"], prompt.progress)
        self.assertIsNone(AppInstaller.progress_of(lambda question: True))
        self.assertIsNone(AppInstaller.progress_of(False))

    def test_consent_policies(self):
        """``False`` = no consent needed; a callable is asked with the question
        and its answer is the verdict; ``True`` reads the console and reports
        None (not a decline) when there is no interactive console to read."""
        self.assertTrue(AppInstaller.consent(False, "Install?"))

        asked = []

        def ask(question):
            asked.append(question)
            return False

        self.assertFalse(AppInstaller.consent(ask, "Install?"))
        self.assertEqual(asked, ["Install?"])

        with patch("pythontk.core_utils.app_installer.sys") as fake_sys:
            fake_sys.stdin.isatty.return_value = False
            self.assertIsNone(AppInstaller.consent(True, "Install?"))
            with patch.object(AppInstaller, "_console_can_answer", staticmethod(lambda: True)):
                fake_sys.stdin.readline.return_value = "y\n"
                self.assertTrue(AppInstaller.consent(True, "Install?"))
                fake_sys.stdin.readline.return_value = "\n"
                self.assertFalse(AppInstaller.consent(True, "Install?"))

    def test_consent_console_proxy_without_isatty_is_nobody_to_ask(self):
        """A DCC's GUI console proxy (Maya's ``StandardInput``) has no
        ``isatty`` at all, and a closed stream raises on it. Both mean
        "nobody to ask" (None): never a traceback, never a blocking read.
        Added: 2026-09-05 (7 errors in mayatk's GUI pass)."""

        class ConsoleProxy:  # Maya GUI: readline only, no isatty
            def readline(self):
                raise AssertionError("must not block on a console proxy")

        closed = io.StringIO()
        closed.close()  # isatty() raises ValueError on a closed stream
        for label, stdin in (("no isatty", ConsoleProxy()), ("closed", closed)):
            with self.subTest(label):
                with patch("pythontk.core_utils.app_installer.sys") as fake_sys:
                    fake_sys.stdin = stdin
                    self.assertIsNone(AppInstaller.consent(True, "Install?"))

    def test_consent_with_stdin_on_the_null_device_is_nobody_to_ask(self):
        """A run with its input on the null device (``< NUL``, an agent's
        ``ops apply``) has nobody at the console. Windows calls NUL a
        character device, so ``isatty`` says yes there: the question went
        into the run's JSON on stdout and the empty read was taken for "no"
        (found 2026-11-23)."""
        with open(os.devnull, "r") as null:
            with patch("pythontk.core_utils.app_installer.sys") as fake_sys:
                fake_sys.stdin = null
                self.assertIsNone(AppInstaller.consent(True, "Install?"))
                fake_sys.stdout.write.assert_not_called()

    # ------------------------------------------------------------------
    # resolve_ffmpeg catalog fallback
    # ------------------------------------------------------------------

    def test_resolve_ffmpeg_finds_catalog_install(self):
        """resolve_ffmpeg should find ffmpeg from a previous managed install
        even when auto_install=False and ffmpeg is not on the system PATH."""
        from pythontk.audio_utils._audio_utils import AudioUtils

        exe = os.path.join(self.tmp, "ffmpeg.exe")
        with open(exe, "w") as f:
            f.write("x")

        with patch("shutil.which", return_value=None):
            with patch.object(AppInstaller, "_resolve_location", return_value=self.tmp):
                # Write a catalog entry as if a previous session installed it
                AppInstaller._catalog_write(self.tmp, "ffmpeg", exe, "7.0")
                result = AudioUtils.resolve_ffmpeg(required=False)

        self.assertEqual(result, exe)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""Tests for the generic RPC plumbing in pythontk.net_utils.

Covers the wire-protocol contract (ping/invoke/describe over HTTP),
the install/uninstall strategy (symlink-first, copytree fallback,
``__pycache__`` filter), and the batch pipeline (Call/Result/run_batch).

DCC-specific bindings (Toolbag's port, version-aware path resolver) are
tested in mayatk's ``tests/mock_tests/test_marmoset_rpc.py``.
"""

import json
import os
import shutil
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pythontk.net_utils.rpc.client import RpcClient
from pythontk.net_utils.rpc.installer import PluginInstaller, RpcPluginSpec
from pythontk.net_utils.rpc.job import RpcJob, Call


# ----------------------------------------------------------------------
# Test fixture: a tiny in-process server that speaks the wire format
# ----------------------------------------------------------------------


class _StubHandler(BaseHTTPRequestHandler):
    """Matches the marmoset_rpc plugin's wire format closely enough for
    client tests. Routes:
      GET  /health   -> 200
      POST /         -> dispatch from class.OPS table
      POST /describe -> echo back the op name (or a synthetic listing).
    """

    OPS = {
        "system.ping": lambda **kw: "pong",
        "system.list_ops": lambda **kw: ["system.ping", "echo"],
        "echo": lambda **kw: kw,
        "explode": lambda **kw: (_ for _ in ()).throw(ValueError("boom")),
    }

    def do_GET(self):
        if self.path == "/health":
            self._respond(200, {"ok": True})
        else:
            self._respond(404, {"ok": False, "error": "no"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8")
        req = json.loads(raw) if raw else {}

        if self.path == "/describe":
            op = req.get("op")
            if op == "":
                self._respond(
                    200,
                    {
                        "ok": True,
                        "value": [
                            {"name": "system.ping", "doc": "Heartbeat.", "params": []}
                        ],
                    },
                )
            elif op == "system.ping":
                self._respond(
                    200,
                    {
                        "ok": True,
                        "value": {
                            "name": "system.ping",
                            "doc": "Heartbeat.",
                            "params": [],
                        },
                    },
                )
            else:
                self._respond(200, {"ok": True, "value": None})
            return

        op = req.get("op")
        kwargs = req.get("kwargs") or {}
        fn = self.OPS.get(op)
        if fn is None:
            self._respond(
                404,
                {
                    "ok": False,
                    "error": f"Unknown op: {op!r}",
                },
            )
            return
        try:
            value = fn(**kwargs)
        except Exception as exc:
            self._respond(
                500,
                {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                },
            )
            return
        self._respond(200, {"ok": True, "value": value})

    def log_message(self, *_a, **_kw):
        pass  # silence

    def _respond(self, status, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def _free_port():
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _StubServer:
    """Context-manager wrapper around an in-process HTTPServer."""

    def __init__(self):
        self.port = _free_port()
        self._server = HTTPServer(("127.0.0.1", self.port), _StubHandler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_a):
        self._server.shutdown()
        self._server.server_close()


# ----------------------------------------------------------------------
# RpcClient: wire protocol contract
# ----------------------------------------------------------------------


class TestRpcClientWireProtocol(unittest.TestCase):
    def test_ping_succeeds_against_running_server(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            self.assertTrue(client.ping(timeout=2.0))

    def test_ping_fails_against_dead_port(self):
        client = RpcClient(port=_free_port(), app_label="stub")
        self.assertFalse(client.ping(timeout=0.5))

    def test_invoke_returns_value(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            self.assertEqual(client.invoke("system.ping"), "pong")

    def test_invoke_forwards_kwargs(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            self.assertEqual(
                client.invoke("echo", a=1, b="x"),
                {"a": 1, "b": "x"},
            )

    def test_invoke_unknown_op_raises_runtimeerror(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            with self.assertRaises(RuntimeError) as ctx:
                client.invoke("does.not.exist")
            self.assertIn("Unknown op", str(ctx.exception))

    def test_invoke_op_failure_propagates_exception_text(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            with self.assertRaises(RuntimeError) as ctx:
                client.invoke("explode")
            self.assertIn("ValueError", str(ctx.exception))
            self.assertIn("boom", str(ctx.exception))

    def test_invoke_raises_connectionerror_when_unreachable(self):
        client = RpcClient(port=_free_port(), app_label="stub")
        with self.assertRaises(ConnectionError):
            client.invoke("system.ping", timeout=0.5)

    def test_list_ops_convenience(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            ops = client.list_ops()
            self.assertIn("system.ping", ops)

    def test_describe_single_op(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            d = client.describe("system.ping")
            self.assertEqual(d["name"], "system.ping")

    def test_describe_all_ops(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            listing = client.describe("")
            self.assertIsInstance(listing, list)

    def test_a_loopback_call_never_goes_through_a_proxy(self):
        """The plugin servers bind loopback only. A proxy named in the
        environment (or the Windows registry) carried the call: it failed,
        and the bearer token and the script text went to the proxy."""
        dead = f"http://127.0.0.1:{_free_port()}"
        env = {"HTTP_PROXY": dead, "http_proxy": dead, "NO_PROXY": "", "no_proxy": ""}
        with _StubServer() as srv, unittest.mock.patch.dict(os.environ, env):
            client = RpcClient(port=srv.port, app_label="stub", token="secret")
            self.assertTrue(client.ping(timeout=2.0))
            self.assertEqual(client.invoke("system.ping", timeout=2.0), "pong")
            self.assertEqual(client.describe("system.ping")["name"], "system.ping")

    def test_app_label_surfaces_in_unreachable_error(self):
        client = RpcClient(port=_free_port(), app_label="MyDcc")
        with self.assertRaises(ConnectionError) as ctx:
            client.invoke("foo")
        self.assertIn("MyDcc", str(ctx.exception))

    def test_invoke_non_json_error_body_raises_runtimeerror(self):
        """A non-2xx response whose body is NOT our JSON envelope (e.g. an
        HTML/empty error page from a crashed plugin framework) must surface
        as the documented RuntimeError -- never leak a JSONDecodeError."""
        import io
        import urllib.error

        html = b"<html><body>500 Internal Server Error</body></html>"
        http_error = urllib.error.HTTPError(
            url="http://127.0.0.1:0/",
            code=500,
            msg="Internal Server Error",
            hdrs=None,
            fp=io.BytesIO(html),
        )
        client = RpcClient(port=_free_port(), app_label="stub")
        with unittest.mock.patch.object(RpcClient, "_open", side_effect=http_error):
            with self.assertRaises(RuntimeError) as ctx:
                client.invoke("scene.export")
        msg = str(ctx.exception)
        self.assertIn("scene.export", msg)
        self.assertIn("500", msg)


# ----------------------------------------------------------------------
# RpcClient: connect() launch path
# ----------------------------------------------------------------------


class TestRpcClientConnect(unittest.TestCase):
    def test_connect_no_finder_and_no_exe_raises(self):
        client = RpcClient(port=_free_port(), app_label="MyDcc")
        with self.assertRaises(FileNotFoundError) as ctx:
            client.connect(timeout=0.5)
        self.assertIn("MyDcc", str(ctx.exception))

    def test_connect_finder_used_when_no_exe_passed(self):
        called = []

        def _finder():
            called.append(True)
            return None  # report not found

        client = RpcClient(
            port=_free_port(),
            app_label="MyDcc",
            find_exe=_finder,
        )
        with self.assertRaises(FileNotFoundError):
            client.connect(timeout=0.5)
        self.assertEqual(called, [True])

    def test_connect_reuses_existing_when_reachable(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            self.assertTrue(client.connect(timeout=1.0))
            # The finder must not have been called -- ping succeeded.
            self.assertIsNone(client._launched_process)

    def test_connect_force_new_bypasses_reuse(self):
        """force_new=True must launch even when a server is reachable."""
        with _StubServer() as srv:
            called = []

            def _finder():
                called.append(True)
                return None  # report not found -> raises FileNotFoundError

            client = RpcClient(
                port=srv.port,
                app_label="stub",
                find_exe=_finder,
            )
            with self.assertRaises(FileNotFoundError):
                client.connect(timeout=0.5, force_new=True)
            self.assertEqual(called, [True], "force_new must skip the reuse path.")

    def test_a_launch_passes_the_clients_launch_args(self):
        """A host that loads the plugin only when told (Toolbag: ``-run`` on
        the plugin's file) gets it on the command line."""

        class _Client(RpcClient):
            LAUNCH_ARGS = ("-run", "C:/plugin/__main__.py")

        client = _Client(port=_free_port(), app_label="stub", find_exe=lambda: "stub.exe")
        dead = unittest.mock.MagicMock(pid=1, poll=lambda: 1)
        with unittest.mock.patch("pythontk.AppLauncher.launch", return_value=dead) as launch:
            self.assertFalse(client.connect(timeout=0.5, force_new=True))
        self.assertEqual(launch.call_args.kwargs.get("args"), ["-run", "C:/plugin/__main__.py"])

    def test_connect_auto_cleanup_registers_atexit(self):
        """auto_cleanup=True registers an idempotent atexit hook."""
        with _StubServer() as srv:
            with unittest.mock.patch("atexit.register") as mock_register:
                client = RpcClient(port=srv.port, app_label="stub")
                client.connect(timeout=1.0, auto_cleanup=True)
                client.connect(timeout=1.0, auto_cleanup=True)  # idempotent
                self.assertEqual(mock_register.call_count, 1)


# ----------------------------------------------------------------------
# RpcClient: shutdown + context-manager lifecycle
# ----------------------------------------------------------------------


class TestRpcClientLifecycle(unittest.TestCase):
    def test_shutdown_noop_when_nothing_launched(self):
        """shutdown() on a never-connected client is a no-op."""
        client = RpcClient(port=_free_port(), app_label="stub")
        # Patch AppLauncher.close_process so a stray import can't fire.
        with unittest.mock.patch("pythontk.AppLauncher.close_process") as mock_close:
            client.shutdown(force=True)
            mock_close.assert_not_called()

    def test_shutdown_terminates_launched_process_only(self):
        """The session-safety contract: only act on what we launched."""
        client = RpcClient(port=_free_port(), app_label="stub")
        proc = unittest.mock.MagicMock(pid=9999)
        client._launched_process = proc
        with unittest.mock.patch("pythontk.AppLauncher.close_process") as mock_close:
            client.shutdown(force=True)
            mock_close.assert_called_once_with(9999, force=True)
        # And clears the handle so a double-shutdown is a no-op.
        self.assertIsNone(client._launched_process)

    def test_context_manager_pings_and_shuts_down(self):
        """``with RpcClient() as c:`` connects on enter, shuts down on exit."""
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            with unittest.mock.patch(
                "pythontk.AppLauncher.close_process"
            ) as mock_close:
                with client as c:
                    self.assertIs(c, client)
                    self.assertTrue(client.ping(timeout=1.0))
                # Nothing was launched -> close_process must not fire.
                mock_close.assert_not_called()


# ----------------------------------------------------------------------
# Installer: symlink-first + copytree fallback
# ----------------------------------------------------------------------


class TestRpcInstaller(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.mkdtemp(prefix="rpc_install_test_")
        # Build a fake plugin source dir with the marker file.
        self.src = Path(self._tmp) / "plugin_src" / "my_plugin"
        self.src.mkdir(parents=True)
        (self.src / "__init__.py").write_text("# plugin", encoding="utf-8")
        (self.src / "extra.py").write_text("# extra", encoding="utf-8")
        # Populate __pycache__ so we can prove the filter works on copy.
        (self.src / "__pycache__").mkdir()
        (self.src / "__pycache__" / "extra.cpython-311.pyc").write_bytes(b"\x00")
        self.dest = Path(self._tmp) / "installed" / "my_plugin"

    def tearDown(self):
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_install_creates_plugin_at_dest(self):
        result = PluginInstaller.install_plugin(self.src, self.dest)
        self.assertIsNotNone(result)
        self.assertTrue((self.dest / "__init__.py").is_file())
        self.assertTrue(PluginInstaller.is_plugin_installed(self.dest))

    def test_install_idempotent_without_force(self):
        first = PluginInstaller.install_plugin(self.src, self.dest)
        marker = self.dest / "_marker.txt"
        marker.write_text("untouched", encoding="utf-8")
        second = PluginInstaller.install_plugin(self.src, self.dest)
        self.assertEqual(first, second)
        self.assertTrue(marker.is_file(), "Idempotent install wiped the dir.")

    def test_install_force_rebuilds(self):
        # Force the copytree path so the marker is a real file inside the
        # dest dir (not written through a symlink into ``self.src``, which
        # would survive force-rebuild via the recreated symlink on Linux).
        with unittest.mock.patch("os.symlink", side_effect=OSError("denied")):
            PluginInstaller.install_plugin(self.src, self.dest)
            marker = self.dest / "_marker.txt"
            marker.write_text("delete me", encoding="utf-8")
            PluginInstaller.install_plugin(self.src, self.dest, force=True)
        self.assertFalse(marker.is_file(), "force=True should rebuild.")

    def test_install_returns_none_for_missing_source(self):
        missing = Path(self._tmp) / "does_not_exist"
        self.assertIsNone(PluginInstaller.install_plugin(missing, self.dest))

    def test_copytree_fallback_filters_pycache(self):
        """Force the copytree path by patching os.symlink to raise."""
        with unittest.mock.patch("os.symlink", side_effect=OSError("denied")):
            PluginInstaller.install_plugin(self.src, self.dest)
        # Real files made it across...
        self.assertTrue((self.dest / "__init__.py").is_file())
        self.assertTrue((self.dest / "extra.py").is_file())
        # ...but __pycache__ was filtered.
        self.assertFalse(
            (self.dest / "__pycache__").exists(),
            "copytree fallback must filter __pycache__",
        )

    # -- Freshness: a copytree install is a snapshot, not a live link ----
    #
    # Regression guard. The DCC bridges call ``install_plugin`` on every
    # hand-off, and the installer used to short-circuit on mere presence.
    # On any machine without Developer Mode (so: the copytree fallback)
    # that pinned the DCC to whatever ops the plugin shipped with the very
    # first install -- a later package update that added an op left the DCC
    # answering "unknown op", which reads as the feature silently not
    # happening. Observed as Painter ignoring the panel's 4K Map
    # Resolution because ``project.set_resolution`` had never been
    # installed.

    def _install_as_copy(self, **kwargs):
        """Install via the copytree path (the drift-prone one)."""
        with unittest.mock.patch("os.symlink", side_effect=OSError("denied")):
            return PluginInstaller.install_plugin(self.src, self.dest, **kwargs)

    def test_install_refreshes_copy_when_source_gains_a_file(self):
        self._install_as_copy()
        self.assertFalse((self.dest / "new_op.py").exists())

        (self.src / "new_op.py").write_text("# added by an update", encoding="utf-8")

        self._install_as_copy()
        self.assertTrue(
            (self.dest / "new_op.py").is_file(),
            "A source file added after install must reach the destination.",
        )

    def test_install_refreshes_copy_when_a_file_changes(self):
        self._install_as_copy()
        (self.src / "extra.py").write_text("# rewritten", encoding="utf-8")

        self._install_as_copy()
        self.assertEqual(
            (self.dest / "extra.py").read_text(encoding="utf-8"),
            "# rewritten",
            "An edited source file must be refreshed at the destination.",
        )

    def test_install_refreshes_nested_source_file(self):
        """Drift below the top level counts too (the real case was ``ops/``)."""
        self._install_as_copy()
        (self.src / "ops").mkdir()
        (self.src / "ops" / "setup.py").write_text("# nested", encoding="utf-8")

        self._install_as_copy()
        self.assertTrue((self.dest / "ops" / "setup.py").is_file())

    def test_current_install_is_not_rebuilt(self):
        """No drift -> no rebuild, so per-hand-off calls stay cheap and safe."""
        self._install_as_copy()
        marker = self.dest / "_marker.txt"
        marker.write_text("untouched", encoding="utf-8")

        self._install_as_copy()
        self.assertTrue(marker.is_file(), "A matching install must not be torn down.")

    def test_is_plugin_current_tracks_drift(self):
        self.assertFalse(
            PluginInstaller.is_plugin_current(self.src, self.dest),
            "Nothing installed yet.",
        )
        self._install_as_copy()
        self.assertTrue(PluginInstaller.is_plugin_current(self.src, self.dest))

        # A file the destination doesn't have.
        (self.src / "new_op.py").write_text("# added", encoding="utf-8")
        self.assertFalse(PluginInstaller.is_plugin_current(self.src, self.dest))

    def test_is_plugin_current_ignores_extra_destination_files(self):
        """The DCC writes its own __pycache__ beside the plugin."""
        self._install_as_copy()
        (self.dest / "__pycache__").mkdir()
        (self.dest / "__pycache__" / "extra.cpython-311.pyc").write_bytes(b"\x00")
        self.assertTrue(PluginInstaller.is_plugin_current(self.src, self.dest))

    def test_ignore_patterns_drive_both_the_copy_and_the_check(self):
        """A pattern the copy honors must also be honored by the freshness check.

        If the two ever restate the exclusion list separately, a pattern added
        to one side leaves every install permanently "stale" — and since the
        bridges call install on every hand-off, that is a full rebuild each
        time, not a cosmetic bug.
        """
        from pythontk.net_utils.rpc.installer import _PluginInstallerInternal

        (self.src / "native.pyd").write_bytes(b"\x00")
        with unittest.mock.patch.object(
            _PluginInstallerInternal,
            "_IGNORE",
            ("__pycache__", "*.pyc", "*.pyo", "*.pyd"),
        ):
            self._install_as_copy()
            self.assertFalse(
                (self.dest / "native.pyd").exists(), "copy must honour _IGNORE"
            )
            self.assertTrue(
                PluginInstaller.is_plugin_current(self.src, self.dest),
                "the freshness check must honour the same _IGNORE",
            )

    def test_is_plugin_current_follows_symlink_target(self):
        try:
            PluginInstaller.install_plugin(self.src, self.dest)
        except OSError:  # pragma: no cover -- symlinks unavailable
            self.skipTest("symlinks not permitted on this machine")
        if not self.dest.is_symlink():
            self.skipTest("symlinks not permitted on this machine")
        # A symlink tracks the source, so it is current by construction.
        (self.src / "new_op.py").write_text("# added", encoding="utf-8")
        self.assertTrue(PluginInstaller.is_plugin_current(self.src, self.dest))

    def test_uninstall_removes_plugin(self):
        PluginInstaller.install_plugin(self.src, self.dest)
        self.assertTrue(PluginInstaller.is_plugin_installed(self.dest))
        self.assertTrue(PluginInstaller.uninstall_plugin(self.dest))
        self.assertFalse(PluginInstaller.is_plugin_installed(self.dest))

    def test_uninstall_missing_is_safe(self):
        # Nothing installed yet.
        self.assertFalse(PluginInstaller.uninstall_plugin(self.dest))


class _Said:
    """A logger that keeps what it was told."""

    def __init__(self):
        self.lines = []

    def info(self, msg, *a):
        self.lines.append(("info", msg % a if a else msg))

    def warning(self, msg, *a):
        self.lines.append(("warning", msg % a if a else msg))


class TestRpcPluginSpec(unittest.TestCase):
    """One installer for every bridge's plugin: the spec says where its app
    looks; installing, refreshing and removing are the same for all."""

    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix="rpc_spec_test_"))
        self.addCleanup(shutil.rmtree, self._tmp, True)
        self.src = self._tmp / "src" / "demo_rpc"
        self.src.mkdir(parents=True)
        (self.src / "__init__.py").write_text("# plugin", encoding="utf-8")
        self.plugins = self._tmp / "app" / "plugins"
        self.enabled = []
        self.spec = RpcPluginSpec(
            name="demo_rpc",
            app="Demo",
            source=self.src,
            user_dir=lambda: self.plugins,
            enable=lambda: self.enabled.append(True) or True,
            after_install="Reload plugins in Demo.",
        )

    def test_status_follows_the_install(self):
        self.assertEqual(PluginInstaller.status(self.spec), "absent")
        PluginInstaller.install(self.spec)
        self.assertEqual(PluginInstaller.status(self.spec), "current")
        with unittest.mock.patch("os.symlink", side_effect=OSError("no symlink")):
            PluginInstaller.install(self.spec, force=True)
        (self.src / "new_op.py").write_text("# new", encoding="utf-8")
        self.assertEqual(PluginInstaller.status(self.spec), "stale")
        unresolved = RpcPluginSpec(name="demo_rpc", app="Demo", source=self.src, user_dir=lambda: None)
        self.assertEqual(PluginInstaller.status(unresolved), "unresolved")

    def test_an_install_lands_in_the_apps_folder_turns_it_on_and_says_how_to_load_it(self):
        said = _Said()
        dest = PluginInstaller.install(self.spec, logger=said)
        self.assertEqual(dest, self.plugins / "demo_rpc")
        self.assertTrue((dest / "__init__.py").is_file())
        self.assertEqual(self.enabled, [True])
        (level, line), = said.lines
        self.assertEqual(level, "info")
        self.assertIn("Installed Demo's demo_rpc plugin", line)
        self.assertIn("Reload plugins in Demo.", line)

    def test_a_refresh_updates_an_install_there_and_never_makes_one(self):
        self.assertIsNone(PluginInstaller.refresh(self.spec))
        self.assertFalse((self.plugins / "demo_rpc").exists(), "a refresh never installs")
        with unittest.mock.patch("os.symlink", side_effect=OSError("no symlink")):
            PluginInstaller.install(self.spec)
        self.enabled.clear()
        self.assertIsNone(PluginInstaller.refresh(self.spec), "current: nothing to do")
        (self.src / "new_op.py").write_text("# new", encoding="utf-8")
        with unittest.mock.patch("os.symlink", side_effect=OSError("no symlink")):
            self.assertEqual(PluginInstaller.refresh(self.spec), self.plugins / "demo_rpc")
        self.assertTrue((self.plugins / "demo_rpc" / "new_op.py").is_file())
        self.assertEqual(self.enabled, [], "the app's switch is the install's alone, never a refresh's")

    def test_uninstall_removes_it_and_says_so(self):
        PluginInstaller.install(self.spec)
        said = _Said()
        self.assertTrue(PluginInstaller.uninstall(self.spec, logger=said))
        self.assertEqual(PluginInstaller.status(self.spec), "absent")
        self.assertIn("Removed Demo's demo_rpc plugin", said.lines[-1][1])
        self.assertFalse(PluginInstaller.uninstall(self.spec, logger=said))
        self.assertIn("not installed", said.lines[-1][1])

    def test_an_app_folder_that_cannot_be_found_is_said_not_raised(self):
        spec = RpcPluginSpec(name="demo_rpc", app="Demo", source=self.src, user_dir=lambda: None)
        said = _Said()
        self.assertIsNone(PluginInstaller.install(spec, logger=said))
        self.assertEqual(said.lines[-1][0], "warning")
        self.assertIn("Demo's plugins folder", said.lines[-1][1])


# ----------------------------------------------------------------------
# run_batch: pipeline behavior
# ----------------------------------------------------------------------


class TestRunBatch(unittest.TestCase):
    def test_run_batch_returns_result_per_call(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            results = RpcJob.run_batch(
                [Call("system.ping"), Call("system.list_ops")],
                client=client,
            )
            self.assertEqual(len(results), 2)
            self.assertTrue(results[0].ok)
            self.assertEqual(results[0].value, "pong")
            self.assertTrue(results[1].ok)
            self.assertIn("system.ping", results[1].value)

    def test_run_batch_records_failures_without_aborting(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            results = RpcJob.run_batch(
                [
                    Call("system.ping"),
                    Call("does.not.exist"),  # fails
                    Call("system.list_ops"),  # still runs
                ],
                client=client,
            )
            self.assertEqual(len(results), 3)
            self.assertTrue(results[0].ok)
            self.assertFalse(results[1].ok)
            self.assertIn("Unknown op", results[1].error)
            self.assertTrue(results[2].ok)

    def test_run_batch_stops_on_error_when_requested(self):
        with _StubServer() as srv:
            client = RpcClient(port=srv.port, app_label="stub")
            results = RpcJob.run_batch(
                [
                    Call("system.ping"),
                    Call("does.not.exist"),  # fails -> abort
                    Call("system.list_ops"),  # must NOT run
                ],
                client=client,
                stop_on_error=True,
            )
            self.assertEqual(len(results), 2)
            self.assertTrue(results[0].ok)
            self.assertFalse(results[1].ok)

    def test_run_batch_raises_when_plugin_unreachable(self):
        client = RpcClient(port=_free_port(), app_label="stub")
        with self.assertRaises(ConnectionError):
            RpcJob.run_batch([Call("system.ping")], client=client)


if __name__ == "__main__":
    unittest.main()

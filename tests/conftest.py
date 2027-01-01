#!/usr/bin/python
# coding=utf-8
"""
Pytest configuration and shared fixtures for pythontk tests.

This module provides:
- Shared test utilities and base classes
- Common fixtures for all test modules
- Path management for test resources
"""

import contextlib
import hashlib
import importlib.util
import json
import os
import re
import socket
import subprocess
import sys
import threading
import unittest
from pathlib import Path

# Enable OpenCV's EXR codec before any test module imports cv2 (OpenCV caches
# this flag at first codec init). Mirrors the package root's (pythontk/__init__.py).
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

# Process-level isolation -- no real browser launch, one throwaway temp root --
# before the first temp allocation. Import-time, not a fixture; and ALSO in
# ``run_tests.py``, which discovers with ``unittest`` and never loads this file.
from pythontk.core_utils.app_launcher import AppLauncher  # noqa: E402
from pythontk.core_utils.test_sandbox import TestSandbox  # noqa: E402

TestSandbox.activate()
TestSandbox.sweep_scratch(os.path.dirname(os.path.abspath(__file__)))  # its scratch folder ages out


# =============================================================================
# Session gates
# =============================================================================

#: Env var carrying how many tests pytest collected, for the collector drift
#: guard in test_test_sandbox.py. An env var rather than a module global
#: because pytest imports conftest under its own name, so a test doing
#: ``import conftest`` gets a DIFFERENT module object and would read None.
#: Absent under the unittest runner, which never loads this file.
COLLECTED_COUNT_ENV = "PYTHONTK_PYTEST_COLLECTED"


def pytest_collection_modifyitems(session, config, items):
    """Record the collected count, but only for a whole-directory run.

    A subset run (``pytest tests/test_x.py``) collects a handful of tests while
    unittest discovery still walks everything, so recording it would make the
    drift guard fail on every targeted run. Absent means "no comparable
    number", which the guard skips on.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    args = [a.split("::", 1)[0] for a in config.args]
    whole_dir = bool(args) and all(
        os.path.abspath(a).rstrip("\\/") == here for a in args
    )
    os.environ.pop(COLLECTED_COUNT_ENV, None)
    if whole_dir:
        os.environ[COLLECTED_COUNT_ENV] = str(len(items))


def pytest_sessionfinish(session, exitstatus):
    """Fail the run when the sandbox refused a browser launch and the code
    under test swallowed it.

    ``run_tests.py`` has always done this, but CI runs bare ``pytest tests/``
    (``.github/workflows/tests.yml``) and never loads that runner -- so on the
    path that actually gates a PR, five downstream suites armed the guard and
    nothing read the record. A refused launch that a broad ``except`` ate
    leaves its test green; in production the same call opened a tab.

    It sets ``session.exitstatus`` rather than printing. A print gates
    nothing, which is the mistake this replaces.
    """
    leaked = list(TestSandbox.launches)
    if not leaked:
        return
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    message = (
        f"{len(leaked)} browser launch(es) blocked by the sandbox and swallowed "
        "by the code under test: " + ", ".join(leaked)
    )
    if reporter is not None:
        reporter.write_sep("=", "BROWSER LEAK", red=True)
        reporter.write_line(message)
    else:  # -p no:terminal, or a very early failure
        print("[ERROR] " + message)
    # 0 and 5 (no tests collected) are the statuses a leak must override;
    # a real test failure already fails and keeps its own, more specific code.
    if exitstatus in (0, 5):
        session.exitstatus = 1


# =============================================================================
# Test Utilities & Base Classes
# =============================================================================


class TestPaths:
    """Centralized test path management."""

    BASE_DIR = Path(__file__).parent
    TEST_FILES_DIR = BASE_DIR / "test_files"
    IMGTK_TEST_DIR = TEST_FILES_DIR / "imgtk_test"

    @classmethod
    def get(cls, *parts: str) -> str:
        """Get absolute path to a test file."""
        return str(cls.TEST_FILES_DIR.joinpath(*parts))

    @classmethod
    def get_imgtk(cls, filename: str) -> str:
        """Get path to an image test file."""
        return str(cls.IMGTK_TEST_DIR / filename)


def find_mayapy():
    """A mayapy.exe on this machine, else None (Windows default install layout).

    Gates the tests that must run a REAL mayapy: it decodes its command line in
    the ANSI code page, which no stand-in interpreter reproduces.
    """
    if sys.platform != "win32":
        return None
    root = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Autodesk"
    found = sorted(root.glob("Maya20*/bin/mayapy.exe")) if root.is_dir() else []
    return str(found[-1]) if found else None


def gltf_validator():
    """The Khronos glTF Validator's executable, for a test that runs it.

    Never installed here: a test reads what is on ``PATH`` or in the tools
    folder (``PYTHONTK_TOOLS_DIR``, which CI points at a folder of the job's
    own and fills before the suite runs; locally the user's install). Absent,
    the test SKIPS with the reason -- and in CI (``CI`` set) it FAILS: the
    open-format rule's proof must run there, never pass by not running.

    Raises:
        unittest.SkipTest: Not installed, outside CI.
        AssertionError: Not installed, in CI.
    """
    from pythontk.file_utils.mesh_convert.gltf_validator import GltfValidator

    found = GltfValidator.resolve(auto_install=False)
    if found:
        return found
    reason = (
        "the Khronos glTF Validator is not installed (on PATH, or in "
        "PYTHONTK_TOOLS_DIR / ~/.pythontk/tools: "
        "GltfValidator.resolve(auto_install=True) installs it)"
    )
    if os.environ.get("CI"):
        raise AssertionError(f"CI runs the glTF Validator, but {reason}.")
    raise unittest.SkipTest(reason)


#: Run by a process of its own, which holds one Edge open until its stdin closes: with the run.
#: It names each step it is through. Playwright's own limit is off: past its 30 s a slow Edge read
#: as a missing one, and every live-page test skipped.
_HOLD_BROWSER = """\
import sys
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    print("driver", flush=True)
    p.chromium.launch(channel="msedge", headless=True, args=sys.argv[1:], timeout=0)
    print("open", flush=True)
    sys.stdin.read()
"""
#: Seconds it has to open one. The slowest start measured on a machine with no core free took 43.
BROWSER_OPENS_WITHIN = 180.0
_BROWSERS = {}


def _has_opened(holder):
    """Whether *holder* opened its Edge; False where it ended without (none is installed).

    Raises:
        TimeoutError: Neither within :data:`BROWSER_OPENS_WITHIN`; names the step that hung.
    """
    said = []

    def listen():
        for line in holder.stdout:
            said.append(line.strip())
            if said[-1] == "open":
                break

    listener = threading.Thread(target=listen, daemon=True)
    listener.start()
    listener.join(BROWSER_OPENS_WITHIN)
    if listener.is_alive():
        holder.kill()
        hung = "Edge" if "driver" in said else "Playwright's driver"
        raise TimeoutError(
            f"{hung} did not start within {BROWSER_OPENS_WITHIN:.0f} s, so no live-page test can "
            "run: look at what else keeps this machine's processor busy."
        )
    return "open" in said


def _browser_address(args=()):
    """Where the run's Edge started with *args* answers, started if none is yet; None without one.

    Raises:
        TimeoutError: It did not open in time (:func:`_has_opened`); said again, without another
            wait, to every module that asks.
    """
    if args not in _BROWSERS:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        # Software WebGL: with no GPU in a test runner the renderer never initializes and a test
        # would read as a viewer bug rather than a missing device.
        flags = ["--enable-unsafe-swiftshader", f"--remote-debugging-port={port}", *args]
        holder = subprocess.Popen(
            [sys.executable, "-c", _HOLD_BROWSER, *flags],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        AppLauncher.share_cores(holder.pid)
        try:
            address = f"http://127.0.0.1:{port}" if _has_opened(holder) else None
        except TimeoutError as hung:
            address = hung
        _BROWSERS[args] = holder, address
    address = _BROWSERS[args][1]
    if isinstance(address, TimeoutError):
        raise address
    return address


def browser_runtime_available():
    """Playwright installed AND an Edge channel it can drive; probed once.

    Gates the live-page tests (the preview viewer, the shadow and articulated
    rig scripts). The probe is the browser those tests then use (:func:`live_browser`).
    """
    return importlib.util.find_spec("playwright") is not None and bool(_browser_address())


@contextlib.contextmanager
def live_browser(*args):
    """The run's Edge, for the pages of one test; *args* are flags it needs beside the usual.

    One is kept for the whole run and ends after it, with nobody waiting: each test opened its
    own, and on a loaded Windows machine any Chromium takes a minute and more to end, even killed
    (its processes have exited, but Windows gives their last threads no processor time: they run at
    background priority on the efficiency cores, behind everything else there).
    A page is still the test's alone, in a context of its own (cache, storage), which goes as the
    test leaves. One that ended before the run did is replaced.
    """
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            browser = p.chromium.connect_over_cdp(_browser_address(args))
        except PlaywrightError:
            _BROWSERS.pop(args)[0].stdin.close()
            browser = p.chromium.connect_over_cdp(_browser_address(args))
        try:
            yield browser
        finally:
            browser.close()  # the connection and what was opened over it, not Edge


def serve_cdn_from_cache(page):
    """Answer *page*'s unpkg.com requests from a cache each run fills once.

    The viewer imports three.js and its loaders from unpkg.com, and each
    live-page test has a context of its own, whose empty HTTP cache fetched them
    for every page: some 2,400 requests a run. One failed response leaves the
    viewer's kernel unrun, so the page never asks for its manifest and the
    test waits out its 180 s (a failed ``GLTFLoader.js`` gives exactly the
    requests of the pages that stalled so: every local module, then
    nothing). The cache is the run's (``UserConfig.cache_dir``,
    which the sandbox keeps inside it), and a file's one fetch is bounded and
    tried twice. A route the test adds after this one (a blocked CDN) still
    wins.
    """
    page.route("https://unpkg.com/**", _answer_from_cdn_cache)


def _answer_from_cdn_cache(route):
    from playwright.sync_api import Error as PlaywrightError
    from pythontk.core_utils.user_config import UserConfig

    key = hashlib.sha1(route.request.url.encode("utf-8")).hexdigest()
    folder = UserConfig.cache_dir("unpkg", create=True)
    body, meta = folder / key, folder / f"{key}.json"
    if not meta.exists():
        response = None
        for _ in range(2):
            try:
                response = route.fetch(timeout=30_000)
                break
            except PlaywrightError:  # stalled or dropped: once more
                continue
        if response is None:
            route.abort()
            return
        if response.status != 200:
            route.fulfill(response=response)
            return
        body.write_bytes(response.body())
        meta.write_text(json.dumps(response.headers.get("content-type", "")))
    route.fulfill(
        status=200,
        body=body.read_bytes(),
        # A module script loads cross-origin, so it needs the CORS header.
        headers={
            "content-type": json.loads(meta.read_text()),
            "access-control-allow-origin": "*",
        },
    )


class X11Window:
    """A real top-level X11 window owned by a child process -- the fixture for
    window lookups by PID, with no GUI toolkit needed.

    Maps a window, sets ``_NET_WM_PID`` and ``WM_NAME`` as Qt/GTK apps (Maya,
    Blender, browsers) do -- Tk 9 sets no ``_NET_WM_PID`` -- prints ``up``, and
    holds the window until its stdin closes. Run :meth:`script` with
    ``python -c``.
    """

    _SCRIPT = """
import ctypes, os, sys
x = ctypes.cdll.LoadLibrary("libX11.so.6")
vp, ul, i = ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int
for name, args, res in (
    ("XOpenDisplay", [ctypes.c_char_p], vp),
    ("XDefaultRootWindow", [vp], ul),
    ("XCreateSimpleWindow", [vp, ul, i, i, ctypes.c_uint, ctypes.c_uint,
                             ctypes.c_uint, ul, ul], ul),
    ("XInternAtom", [vp, ctypes.c_char_p, i], ul),
    ("XChangeProperty", [vp, ul, ul, ul, i, i, vp, i], i),
    ("XStoreName", [vp, ul, ctypes.c_char_p], i),
    ("XMapWindow", [vp, ul], i),
    ("XSync", [vp, i], i),
):
    fn = getattr(x, name)
    fn.argtypes, fn.restype = args, res
d = x.XOpenDisplay(None)
w = x.XCreateSimpleWindow(d, x.XDefaultRootWindow(d), 10, 10, 120, 80, 0, 0, 0)
pid = ctypes.c_long(os.getpid())  # format-32 data travels as C longs
x.XChangeProperty(d, w, x.XInternAtom(d, b"_NET_WM_PID", 0), 6, 32, 0,
                  ctypes.byref(pid), 1)
x.XStoreName(d, w, TITLE.encode())
x.XMapWindow(d, w)
x.XSync(d, 0)
print("up", flush=True)
sys.stdin.readline()
"""

    @classmethod
    def script(cls, title: str) -> str:
        return f"TITLE = {title!r}\n" + cls._SCRIPT


class BaseTestCase(unittest.TestCase):
    """Base test case with common utilities and assertions."""

    @staticmethod
    def replace_mem_address(obj: object) -> str:
        """Normalize memory addresses in string representations for comparison.

        Parameters:
            obj: Object to convert and normalize.

        Returns:
            String with memory addresses replaced by '0x00000000000'.

        Example:
            >>> replace_mem_address("<Widget at 0x1ebe2677e80>")
            "<Widget at 0x00000000000>"
        """
        return re.sub(r"0x[a-fA-F\d]+", "0x00000000000", str(obj))

    def assertImageMode(self, image, expected_mode: str, msg: str = None):
        """Assert that a PIL Image has the expected mode."""
        self.assertEqual(image.mode, expected_mode, msg)

    def assertImageSize(self, image, expected_size: tuple, msg: str = None):
        """Assert that a PIL Image has the expected size."""
        self.assertEqual(image.size, expected_size, msg)

    def assertPathExists(self, path: str, msg: str = None):
        """Assert that a file or directory exists."""
        self.assertTrue(os.path.exists(path), msg or f"Path does not exist: {path}")

    #: Executes a file the way ``m3trik/scripts/check_api_surface.py`` does
    #: (off disk, registered before exec), with ``import pythontk`` failing, and
    #: reports the top-level modules the exec pulled in beyond the stdlib (the
    #: list needs ``sys.stdlib_module_names``, 3.10+).
    _STANDALONE_LOAD = """
import importlib.util, json, sys
sys.modules["pythontk"] = None
before = set(sys.modules)
spec = importlib.util.spec_from_file_location("_standalone", sys.argv[1])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
try:
    spec.loader.exec_module(module)
except Exception as exc:
    print(json.dumps({"error": f"{type(exc).__name__}: {exc}", "foreign": []}))
    raise SystemExit(0)
stdlib = getattr(sys, "stdlib_module_names", None)
roots = {name.partition(".")[0] for name in set(sys.modules) - before}
foreign = sorted(roots - {spec.name} - set(stdlib)) if stdlib else []
print(json.dumps({"error": None, "foreign": foreign}))
"""

    def assertLoadsStandalone(self, path: str):
        """Assert that *path* imports with the stdlib alone, pythontk absent.

        For a module ``check_api_surface.py`` loads off disk, on a CI box
        with nothing installed: executed in a fresh interpreter where
        ``import pythontk`` fails.
        """
        proc = subprocess.run(
            [sys.executable, "-c", self._STANDALONE_LOAD, str(path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        result = json.loads(proc.stdout.strip().splitlines()[-1])
        self.assertIsNone(result["error"], f"{path} does not load standalone")
        self.assertEqual(result["foreign"], [], f"{path} imports beyond the stdlib")


def hard_edge_normal_map(size=(64, 64), mode="RGB"):
    """A tangent-space normal map with one hard vertical crease, as a PIL image.

    Left half leans -X, right half +X, both unit length: a resample across the
    crease is where a plain 8-bit Lanczos overshoots past 0/255 and clips,
    bending the blended normals off unit length.
    """
    import numpy as np
    from PIL import Image

    w, h = size
    lean = np.array([0.95, 0.0, (1 - 0.95**2) ** 0.5])
    texels = np.empty((h, w, 3))
    texels[:, : w // 2] = lean * [-1, 1, 1]
    texels[:, w // 2 :] = lean
    rgb = np.rint((texels + 1) * 127.5).astype(np.uint8)
    image = Image.fromarray(rgb)
    if mode == "RGBA":
        image.putalpha(Image.new("L", size, 200))
    return image


@contextlib.contextmanager
def shown_by_default(cls):
    """What *cls* reports that its OWN default handler shows, for the block.

    The class logger's stock stream handler (WARNING and above, plus the
    custom RESULT level) is pointed at a buffer: a line a user would see in a
    DCC's script editor is in it, and a line only a configured host would see
    is not -- which a capture handler of its own (level NOTSET) cannot tell.
    """
    import io
    import logging

    handlers = [
        h for h in cls.logger.handlers if type(h) is logging.StreamHandler
    ]
    if not handlers:
        raise AssertionError(f"{cls.__name__}.logger has no default stream handler")
    buffer = io.StringIO()
    # At the stock level (LoggerExt's WARNING): another test's assertLogs
    # restores the logger through LoggerExt's level sync, which can leave the
    # stock handler at NOTSET for the rest of the process.
    levels = [h.level for h in handlers]
    for handler in handlers:
        handler.setLevel(logging.WARNING)
    previous = [h.setStream(buffer) for h in handlers]
    try:
        yield buffer
    finally:
        for handler, stream, level in zip(handlers, previous, levels):
            if stream is not None:
                handler.setStream(stream)
            handler.setLevel(level)


def cutout_map(size=(16, 16), color=(200, 100, 50), mode="RGBA"):
    """A cutout, as a PIL image: its left half *color* and opaque, its right
    half a hole (alpha 0) over black. ``mode`` is RGBA, or LA (which takes
    *color*'s first value)."""
    import numpy as np
    from PIL import Image

    w, h = size
    bands = 3 if mode == "RGBA" else 1
    texels = np.zeros((h, w, bands + 1), np.uint8)
    texels[:, : w // 2, :bands] = color[:bands]
    texels[:, : w // 2, bands] = 255
    return Image.fromarray(texels)


def edge_darkening(image, color=(200, 100, 50)):
    """How far below *color*, in 8-bit levels, the darkest visible texel
    (alpha above 0) of a resized :func:`cutout_map` falls: 0 when its edge
    kept its color, tens of levels at a dark fringe."""
    import numpy as np

    texels = np.asarray(image, dtype=np.int32)
    visible = texels[..., -1] > 0
    wanted = np.asarray(color[: texels.shape[-1] - 1])
    return int((wanted - texels[visible][:, :-1]).max())


def unit_length_error(image):
    """Worst ``| |n| - 1 |`` over *image*'s texels decoded as normals."""
    import numpy as np

    rgb = np.asarray(image.convert("RGB"), dtype=np.float64) / 255.0 * 2 - 1
    return float(np.abs(np.linalg.norm(rgb, axis=-1) - 1).max())


def pointed(objects, records):
    """What an export writes of a fixture's *objects*, ``(name, parent index)`` each, that
    its *records* name: ``{index: id}``, each entry of *records* given its ``<field>_id``.
    A fixture's own names say which is meant (the exact one, else its leaf, of several the
    one its ``hierarchy`` follows best), as no reader is let do; an id reads as the
    object's name, or its path where two share one. An entry that has an id keeps it."""
    from pythontk import SceneRecords
    from pythontk.core_utils.engines.scene_export.scene_records import NodeNames

    def line(index):
        steps = []
        while index is not None and len(steps) <= len(objects):
            steps.append(str(objects[index][0]))
            index = objects[index][1]
        return steps[::-1]

    names = [name for name, _parent in objects]
    ids = {}

    def id_of(name, hierarchy):
        found = NodeNames.resolve(str(name), [str(held) for held in names])[0]
        if len(found) > 1:
            found = [max(found, key=lambda index: NodeNames.hierarchy_score(hierarchy or [], line(index)))]
        for index in found:
            ids[index] = names[index] if names.count(names[index]) == 1 else "/".join(line(index))
            return ids[index]
        return None

    for key, record in records.items():
        spec = SceneRecords.by_key(key)
        for entry, field in spec.pointers(record) if spec and spec.names else ():
            if entry.get(field + "_id"):
                continue
            if isinstance(entry[field], list):
                held = [id_of(name, None) or "" for name in entry[field]]
            else:
                held = id_of(entry[field], entry.get("hierarchy"))
            if held:
                entry[field + "_id"] = held
    return ids


def point_gltf(gltf):
    """*gltf* with its records pointing at its nodes, as an export leaves them (:func:`pointed`)."""
    from pythontk import SceneRecords

    nodes = gltf.get("nodes") or []
    parents = {child: index for index, node in enumerate(nodes) for child in node.get("children") or ()}
    objects = [(node.get("name") or "", parents.get(index)) for index, node in enumerate(nodes)]

    def held(block, key):
        """The record under *key* of *block*, as a dict, and what writes it back."""
        value = block[key]
        text = value["value"] if isinstance(value, dict) and set(value) == {"type", "value"} else value
        record = json.loads(text) if isinstance(text, str) else text

        def put():
            said = json.dumps(record) if isinstance(text, str) else record
            block[key] = {**value, "value": said} if text is not value else said

        return record, put

    ids = {}
    for holder in (gltf, *(node for node in nodes if node.get("name") == "data_export")):
        extras = holder.get("extras") or {}
        for block in (extras, (extras.get("fromFBX") or {}).get("userProperties") or {}):
            for key in [key for key in block if SceneRecords.by_key(key)]:
                try:
                    record, put = held(block, key)
                except ValueError:
                    continue
                if isinstance(record, dict):
                    ids.update(pointed(objects, {key: record}))
                    put()
    for index, id in ids.items():
        nodes[index]["extras"] = {SceneRecords.OBJECT_ID: id, **(nodes[index].get("extras") or {})}
    return gltf


def placed(records):
    """*records* as a maker states them, each entry saying where its node stands: a
    fixture's by its own name alone, which no two of its objects share, or by the whole
    path the fixture names it by."""
    from pythontk import RecordSpec, SceneRecords

    for key, record in records.items():
        for entry, field in SceneRecords.by_key(key).pointers(record):
            named = entry[field]
            at = [[RecordSpec.place(n.split("|"), "|" not in n)] for n in ([named] if isinstance(named, str) else named)]
            entry[field + RecordSpec.PATH] = at[0] if isinstance(named, str) else at
    return records


def by_name(records):
    """*records* of a delivered file (``{key: payload}``) without the ids their entries
    point by, nor the file's stamp, which are new in every file (``test_record_ids``
    holds those)."""
    from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords

    specs = {key: SceneRecords.by_key(key) for key in records if key != SceneRecords.OBJECT_ID}
    return {key: spec.without_ids(records[key]) if spec else records[key] for key, spec in specs.items()}

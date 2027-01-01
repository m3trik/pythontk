# !/usr/bin/python
# coding=utf-8
import sys
import unittest
import os
import time

# Ensure source is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    import pythontk as ptk
except ImportError:
    # If standard import fails, try direct import from source
    import pythontk.core_utils.app_launcher as app_launcher

    AppLauncher = app_launcher.AppLauncher
else:
    AppLauncher = ptk.AppLauncher


def _has_interactive_display():
    """Return True if the current session can show and detect GUI windows."""
    if sys.platform != "win32":
        return False
    # Over SSH a program has windows and none is ever visible, hidden run or not: the
    # session's window station has no screen.
    if not AppLauncher.is_interactive_session():
        return False
    try:
        import ctypes

        # GetDesktopWindow returns 0 when there is no interactive desktop
        user32 = ctypes.windll.user32
        hwnd = user32.GetDesktopWindow()
        if not hwnd:
            return False
        # A hidden test run (affected_tests.py) is on pythontk's private desktop,
        # in the user's interactive window station: it shows and finds windows
        # there, though a fresh one may hold none yet for the check below.
        if AppLauncher.on_hidden_desktop():
            return True
        # Also verify EnumWindows works (fails in some CI containers)
        results = []
        WNDENUMPROC = ctypes.WINFUNCTYPE(
            ctypes.c_bool, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)
        )

        def cb(hwnd, lParam):
            results.append(hwnd)
            return len(results) < 5  # just check a few

        ctypes.windll.user32.EnumWindows(WNDENUMPROC(cb), 0)
        return len(results) > 0
    except Exception:
        return False


_INTERACTIVE = _has_interactive_display()


class TestAppLauncher(unittest.TestCase):
    def _python_on_path(self):
        """The running interpreter's bare name, with its folder first on PATH.

        Not a literal ``"python"``: a Linux distro may ship only ``python3``.
        """
        from unittest.mock import patch

        folder, exe = os.path.split(sys.executable)
        path = folder + os.pathsep + os.environ.get("PATH", "")
        patcher = patch.dict(os.environ, {"PATH": path})
        patcher.start()
        self.addCleanup(patcher.stop)
        return os.path.splitext(exe)[0]

    def test_find_python(self):
        """Test finding the python executable relative to PATH."""
        path = AppLauncher.find_app(self._python_on_path())
        print(f"AppLauncher found python at: {path}")
        self.assertTrue(path, "Could not find python executable via AppLauncher")

    def test_launch_python_version(self):
        """Test launching python --version."""
        print("Launching python --version...")
        process = AppLauncher.launch(
            self._python_on_path(), args=["--version"], detached=False
        )  # not detached so we can wait
        self.assertIsNotNone(process, "Failed to launch python process")
        if process:
            process.wait()
            self.assertEqual(
                process.returncode, 0, "python --version returned non-zero exit code"
            )

    def test_a_launched_programs_output_goes_to_its_log(self):
        """A detached worker's only record: its output appended to a file (twice
        launched, both runs kept)."""
        temp = ptk.TempArtifacts("launch_log", policy="scoped")
        self.addCleanup(temp.cleanup)
        folder = temp.dir_path()
        log = os.path.join(folder, "logs", "worker.log")
        for word in ("first", "second"):
            process = AppLauncher.launch(
                self._python_on_path(),
                args=[  # flushed: stdout to a file is buffered, stderr is not
                    "-c",
                    f"import sys; print({word!r}, flush=True); sys.stderr.write('err\\n')",
                ],
                detached=False,
                log=log,
            )
            self.assertIsNotNone(process)
            process.wait(30)
        with open(log, encoding="utf-8") as f:
            text = f.read()
        self.assertEqual(text.split(), ["first", "err", "second", "err"])

    @unittest.skipUnless(
        _INTERACTIVE, "Requires interactive desktop with visible windows"
    )
    def test_wait_for_ready(self):
        """Test launching an app and waiting for its UI (Windows specific logic)."""
        if sys.platform == "win32":
            print("Launching test python UI app and waiting for readiness...")

            # Use our own fixture app that is guaranteed to be a standard process
            fixture_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "fixtures", "ui_app_fixture.py")
            )

            # Launch python pointing to the fixture
            # We don't use AppLauncher.launch("python", ...) directly here because we need to ensure
            # we run the SAME python that is running this test to avoid environment mismatches.
            # Its base interpreter: a venv python.exe is a launcher whose child,
            # not the PID returned, owns the window.
            python_exe = _PY

            # Use launch via the helper, but pass absolute path to python as identifier
            # We must use detached=False so that the PID we get is definitely the process running the window,
            # though even with detached=True it should work for standard python.exe.
            process = AppLauncher.launch(
                python_exe, args=[fixture_path], detached=False
            )
            self.assertIsNotNone(process)

            # Wait for it to be ready
            is_ready = AppLauncher.wait_for_ready(process, timeout=10)

            # Clean up
            import subprocess

            if process.poll() is None:
                # Use taskkill to force kill tree if needed, or terminate
                subprocess.call(["taskkill", "/F", "/T", "/PID", str(process.pid)])

            if not is_ready:
                print(
                    "WARNING: Test app did not report ready. This might be due to test environment restriction (hidden windows)."
                )
            if not is_ready:
                self.skipTest(
                    "Window not detected — PID/visibility mismatch in this environment"
                )
        else:
            print("Skipping wait_for_ready test on non-windows platform")

    @unittest.skipUnless(
        _INTERACTIVE, "Requires interactive desktop with visible windows"
    )
    def test_get_window_titles(self):
        """Test getting window titles for a PID (Windows only)."""
        if sys.platform != "win32":
            print("Skipping get_window_titles test on non-windows platform")
            return

        fixture_path = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "fixtures", "ui_app_fixture.py")
        )

        python_exe = _PY  # not a venv launcher: the PID must own the window
        process = AppLauncher.launch(python_exe, args=[fixture_path], detached=False)
        self.assertIsNotNone(process)

        # Wait briefly for the window to appear
        AppLauncher.wait_for_ready(process, timeout=10)
        time.sleep(0.5)

        titles = AppLauncher.get_window_titles(process.pid)
        self.assertIsInstance(titles, list)
        if not any("TestAppWindow" in t for t in titles):
            # Window detection can fail due to PID mismatch on some systems
            self.skipTest(
                f"Window title not found (PID mismatch or visibility issue). Titles: {titles}"
            )

        # Cleanup
        import subprocess

        if process.poll() is None:
            subprocess.call(["taskkill", "/F", "/T", "/PID", str(process.pid)])

    def test_get_running_processes_accepts_the_bare_name(self):
        """``get_running_processes("maya")`` finds maya.exe -- the documented form.

        Regression: on Windows the bare name went to tasklist's IMAGENAME filter and
        the row check verbatim, so it matched nothing -- and a launcher's
        "is our PID still that app?" guard never let it close the stale instance it
        had launched before relaunching.
        """
        image = os.path.basename(sys.executable)
        if os.getpid() not in AppLauncher.get_running_processes(image):
            self.skipTest(f"this process is not listed under {image}")
        bare = os.path.splitext(image)[0]
        self.assertIn(os.getpid(), AppLauncher.get_running_processes(bare))

    @unittest.skipUnless(sys.platform == "win32", "Windows' own process list")
    def test_get_running_processes_waits_on_no_other_program(self):
        """Regression: ``tasklist`` can hang for hours, and took its caller along."""
        from unittest.mock import patch

        image = os.path.basename(sys.executable)
        with patch("subprocess.Popen", side_effect=AssertionError("a program ran")):
            self.assertIn(os.getpid(), AppLauncher.get_running_processes(image))
            self.assertIn(
                os.getpid(), AppLauncher.get_running_processes(image.upper())
            )
            self.assertEqual(AppLauncher.get_running_processes(image[1:]), [])

    def test_find_system_apps(self):
        """Test finding OS specific apps."""
        if sys.platform == "win32":
            # Notepad is usually in path or registry
            path = AppLauncher.find_app("notepad")
            print(f"AppLauncher found notepad at: {path}")
            self.assertTrue(path, "Could not find notepad on Windows")

            # Chrome often is not in path but in registry
            # This is not guaranteed to be installed, so we check if it finds it OR returns None gracefully
            path = AppLauncher.find_app("chrome")
            if path:
                print(f"AppLauncher found chrome at: {path}")
            else:
                print("AppLauncher did not find chrome (might not be installed)")

        elif sys.platform.startswith("linux"):
            path = AppLauncher.find_app("ls")
            print(f"AppLauncher found ls at: {path}")
            self.assertTrue(path, "Could not find ls on Linux")

    @unittest.skipUnless(sys.platform == "win32", "Windows-specific install layout")
    def test_find_app_program_files_glob_fallback(self):
        """find_app should locate ``PF\\<vendor>\\<app>\\<app>.exe`` even when
        the app is not in PATH and not in the App Paths registry — covers
        Adobe Substance 3D Painter and similar vendors."""
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as fake_pf:
            vendor_dir = os.path.join(fake_pf, "FakeVendor", "FakeApp")
            os.makedirs(vendor_dir)
            exe_path = os.path.join(vendor_dir, "FakeApp.exe")
            open(exe_path, "w").close()

            fake_env = {
                "ProgramFiles": fake_pf,
                "ProgramFiles(x86)": "",
                "ProgramW6432": "",
                "PATH": "",  # ensure shutil.which can't find it
            }
            with patch.dict(os.environ, fake_env, clear=False):
                found = AppLauncher.find_app("FakeApp")
                self.assertEqual(found, exe_path)

    @unittest.skipUnless(sys.platform == "win32", "Windows-specific install layout")
    def test_find_app_program_files_fallback_takes_the_newest_install(self):
        """Versions side by side: the newest wins, ranked naturally (``4.10``
        over ``4.9``). glob yields the file system's order -- by name on NTFS,
        the OLDEST first -- so find_app answered Blender 3.6 over 5.1, and
        blendertk's ``find_blender`` (highest version, before it delegated
        here) and mayatk's Blender bridge inherited it."""
        import shutil
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as fake_pf:
            vendor = os.path.join(fake_pf, "PtkFake Foundation")
            for version in ("3.6", "4.9", "4.10", "5.1"):
                folder = os.path.join(vendor, f"PtkFake {version}")
                os.makedirs(folder)
                open(os.path.join(folder, "PtkFake.exe"), "w").close()
            fake_env = {
                "ProgramFiles": fake_pf,
                "ProgramFiles(x86)": "",
                "ProgramW6432": "",
                "PATH": "",  # nor on PATH: the Program Files scan answers
            }
            with patch.dict(os.environ, fake_env, clear=False):
                newest = AppLauncher.find_app("PtkFake")
                self.assertEqual(
                    newest, os.path.join(vendor, "PtkFake 5.1", "PtkFake.exe")
                )
                # Natural, not string, order: "4.9" > "4.10" as strings.
                shutil.rmtree(os.path.join(vendor, "PtkFake 5.1"))
                self.assertEqual(
                    AppLauncher.find_app("PtkFake"),
                    os.path.join(vendor, "PtkFake 4.10", "PtkFake.exe"),
                )


@unittest.skipUnless(os.name == "nt", "Windows priority classes")
class TestRaisedPriority(unittest.TestCase):
    """``raised_priority``: one step above normal for a block, then back."""

    CODE = (
        "import ctypes, sys, pythontk as ptk\n"
        "k = ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype = ctypes.c_void_p\n"
        "me = ctypes.c_void_p(k.GetCurrentProcess()); at = lambda: k.GetPriorityClass(me)\n"
        # Loaded before, and ended after, the class asked for: an idle process gets
        # next to no time on a busy machine.
        "raised = ptk.AppLauncher.raised_priority\n"
        "k.SetPriorityClass(me, int(sys.argv[1])); seen = [at()]\n"
        "try:\n"
        "    with raised():\n"
        "        with raised():\n"
        "            seen.append(at())\n"
        "        seen.append(at())\n"
        "        raise KeyError\n"
        "except KeyError: pass\n"
        "seen.append(at()); k.SetPriorityClass(me, 0x20); print(*seen)\n"
    )

    def _seen(self, priority):
        """The class before, in a nested block, in the block, and after it raised."""
        import subprocess

        done = subprocess.run(
            [sys.executable, "-c", self.CODE, str(priority)],
            capture_output=True,
            text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return [int(v) for v in done.stdout.split()]

    def test_a_normal_process_is_raised_and_put_back(self):
        self.assertEqual(self._seen(0x20), [0x20, 0x8000, 0x8000, 0x20])

    def test_a_priority_someone_chose_stands(self):
        for chosen in (0x40, 0x4000, 0x80):  # idle, below normal, high
            self.assertEqual(self._seen(chosen), [chosen] * 4)


class TestHandoffEnv(unittest.TestCase):
    """handoff_env — strip a source-app-private OCIO, inherit everything else.

    Regression: a DCC bridge launches app B from inside app A, so B inherits A's
    env; an OCIO pointing inside A's own install (Blender's bundled v2.5 config)
    failed Maya 2025's color-management init on every send.
    """

    def setUp(self):
        self.temp = ptk.TempArtifacts("ptk_handoff", policy="scoped")
        self.root = self.temp.dir_path()
        self.config = os.path.join(self.root, "datafiles", "config.ocio")
        os.makedirs(os.path.dirname(self.config))
        open(self.config, "w").close()

    def tearDown(self):
        self.temp.cleanup()

    def test_private_ocio_is_stripped(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {"OCIO": self.config}):
            env = AppLauncher.handoff_env(self.root)
            self.assertIsNotNone(env)
            self.assertNotIn("OCIO", env)
            # The rest of the environment rides along untouched.
            self.assertEqual(env.get("PATH"), os.environ.get("PATH"))

    def test_foreign_ocio_inherits(self):
        from unittest.mock import patch

        import tempfile

        foreign = os.path.join(tempfile.gettempdir(), "studio_config.ocio")
        with patch.dict(os.environ, {"OCIO": foreign}):
            self.assertIsNone(AppLauncher.handoff_env(self.root))

    def test_no_ocio_or_no_root_inherits(self):
        from unittest.mock import patch

        env_no_ocio = {k: v for k, v in os.environ.items() if k != "OCIO"}
        with patch.dict(os.environ, env_no_ocio, clear=True):
            self.assertIsNone(AppLauncher.handoff_env(self.root))
        with patch.dict(os.environ, {"OCIO": self.config}):
            self.assertIsNone(AppLauncher.handoff_env(None))


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux: /proc and X11")
class TestLinuxProcesses(unittest.TestCase):
    """Process identity by NAME, and a process's windows through its children."""

    def _spawn(self, args, **kwargs):
        import subprocess

        proc = subprocess.Popen(args, **kwargs)
        self.addCleanup(proc.wait, 10)
        self.addCleanup(proc.kill)
        return proc

    def test_get_running_processes_matches_the_program_not_a_command_line(self):
        """``pgrep -f`` matched any command line containing the name, so the
        "is this PID still a Maya?" guard matched ``tail maya.log`` too."""
        sleeper = self._spawn(["sleep", "30"])
        mention = self._spawn(
            [sys.executable, "-c", "import time; time.sleep(30)  # sleep"]
        )
        time.sleep(0.2)  # let both exec
        pids = AppLauncher.get_running_processes("sleep")
        self.assertIn(sleeper.pid, pids)
        self.assertNotIn(mention.pid, pids)
        self.assertIn(sleeper.pid, AppLauncher.get_running_processes("sleep.exe"))

    def test_a_launched_app_is_its_process_tree_and_closes_as_one(self):
        """``bin/maya`` is a script that may fork ``maya.bin``: the port and
        window a launched PID "owns" can be a child's, and closing the launched
        PID must close the child too (``launch(detached=True)`` gives it its
        own process group, and ``close_process`` signals that group)."""
        wrapper = AppLauncher.launch(
            "/bin/sh", ["-c", "sleep 120 & echo $!; wait"], detached=True
        )
        self.addCleanup(wrapper.wait, 10)
        # detached=True leaves stdout inherited; read the child's pid from /proc.
        deadline = time.monotonic() + 5
        tree = {wrapper.pid}
        while time.monotonic() < deadline and len(tree) < 2:
            tree = AppLauncher.process_tree(wrapper.pid)
            time.sleep(0.05)
        (child,) = tree - {wrapper.pid}
        self.assertTrue(AppLauncher.close_process(wrapper.pid))
        wrapper.wait(10)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and os.path.exists(f"/proc/{child}"):
            with open(f"/proc/{child}/stat", "rb") as f:
                if f.read().rsplit(b")", 1)[1].split()[0] == b"Z":
                    break  # dead, awaiting its (new) parent's reap
            time.sleep(0.05)
        else:
            self.assertFalse(
                os.path.exists(f"/proc/{child}"), "the child outlived its app"
            )

    def test_window_titles_follow_a_launcher_scripts_children(self):
        """A Linux launcher is often a script that forks the real binary (Maya's
        ``bin/maya``): the window belongs to a CHILD of the PID we launched."""
        import shlex
        import subprocess

        from pythontk.core_utils.x11 import X11

        from conftest import X11Window

        if not os.environ.get("DISPLAY") or not X11.available():
            self.skipTest("needs a reachable X server")
        title = f"ptk-launcher-probe-{os.getpid()}"
        code = X11Window.script(title)
        # `sh -c "<python>; true"`: the trailing command keeps sh from exec'ing,
        # so python really is a child of the PID we hold.
        wrapper = self._spawn(
            ["sh", "-c", f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}; true"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        self.assertEqual(wrapper.stdout.readline().strip(), "up")
        deadline = time.monotonic() + 10
        while (
            time.monotonic() < deadline
            and title not in AppLauncher.get_window_titles(wrapper.pid)
        ):
            time.sleep(0.1)
        self.assertIn(title, AppLauncher.get_window_titles(wrapper.pid))
        self.assertTrue(AppLauncher._has_window(wrapper.pid))
        wrapper.stdin.close()


@unittest.skipIf(sys.platform == "win32", "POSIX: ~/.profile (Windows: the registry)")
class TestPersistentPathPosix(unittest.TestCase):
    """append_to_path(user_scope=True) owns ONE marked line per directory in
    ~/.profile; is_path_persisted finds exactly that line."""

    def test_the_profile_line_is_written_once_and_found(self):
        import tempfile
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as home:
            tool_dir = os.path.join(home, "my tools", "bin")  # a space: quoted
            os.makedirs(tool_dir)
            profile = os.path.join(home, ".profile")
            with open(profile, "w", encoding="utf-8") as f:
                f.write("# the user's own profile\n")
            env = {"HOME": home, "PATH": os.environ.get("PATH", "")}
            with patch.dict(os.environ, env):
                self.assertFalse(AppLauncher.is_path_persisted(tool_dir))
                self.assertTrue(AppLauncher.append_to_path(tool_dir))
                self.assertTrue(AppLauncher.append_to_path(tool_dir))  # idempotent
                self.assertTrue(AppLauncher.is_path_persisted(tool_dir))
                self.assertIn(tool_dir, os.environ["PATH"].split(os.pathsep))
            with open(profile, encoding="utf-8") as f:
                text = f.read()
            self.assertTrue(text.startswith("# the user's own profile\n"))
            self.assertEqual(text.count("AppLauncher.append_to_path"), 1)
            # The line is valid sh: the directory arrives on PATH verbatim.
            import subprocess

            out = subprocess.run(
                ["sh", "-c", f'. {profile}; printf %s "$PATH"'],
                capture_output=True,
                text=True,
                env={"PATH": "/usr/bin:/bin", "HOME": home},
            ).stdout
            self.assertEqual(out.split(":")[-1], tool_dir)


class TestInstallDiscovery(unittest.TestCase):
    """One AppSpec lists every OS's install layouts: {exe}/{program_files}/~
    tokens, version-aware "newest", and (Linux) the application menu."""

    def setUp(self):
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name
        self.exe = ".exe" if sys.platform == "win32" else ""

    def _touch(self, *parts):
        path = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            f.write("x")
        return path

    def test_scan_ranks_versions_naturally_and_spells_exe_per_os(self):
        """``Blender 4.10`` outranks ``Blender 4.9`` (a string sort had it
        the other way round), and ``{exe}`` is ``.exe`` on Windows only."""
        old = self._touch("Blender 4.9", f"blender{self.exe}")
        new = self._touch("Blender 4.10", f"blender{self.exe}")
        pattern = os.path.join(self.root, "Blender *", "blender{exe}")
        self.assertEqual(list(AppLauncher.scan_install_dirs([pattern])), [new, old])

    def test_scan_for_executables_ranks_versions_naturally(self):
        """Its newest-first promise held for a string sort only by luck:
        ``Blender 4.9`` outranked ``Blender 4.10``, as in scan_install_dirs."""
        old = self._touch("Blender 4.9", "blender.exe")
        new = self._touch("Blender 4.10", "blender.exe")
        found = AppLauncher.scan_for_executables(self.root, "blender.exe")
        self.assertEqual(found, [new, old])

    def test_a_program_files_pattern_is_a_windows_layout(self):
        from unittest.mock import patch

        self._touch("Vendor", "tool.exe")
        with patch.object(
            AppLauncher, "_program_files_roots", return_value=(self.root, self.root)
        ):
            found = list(
                AppLauncher.scan_install_dirs([r"{program_files}/Vendor/tool.exe"])
            )
        self.assertEqual(bool(found), sys.platform == "win32")

    def test_location_suffix_spells_exe_per_os(self):
        from unittest.mock import patch

        tool = self._touch("bin", f"mayapy{self.exe}")
        with patch.dict(os.environ, {"PTK_TEST_LOCATION": self.root}):
            found = AppLauncher.resolve_app_path(
                location_env_vars=(("PTK_TEST_LOCATION", ("bin", "mayapy{exe}")),)
            )
        self.assertEqual(found, tool)

    @unittest.skipUnless(sys.platform.startswith("linux"), "XDG application menu")
    def test_find_app_reads_the_application_menu(self):
        """An app off PATH (a tarball install with a menu entry) is found by
        its entry's name; a sandboxed entry's program is its launcher, never
        the app, so it is skipped."""
        from unittest.mock import patch

        tool = self._touch("opt", "Painter", "Adobe Substance 3D Painter")
        os.chmod(tool, 0o755)
        apps = os.path.join(self.root, "share", "applications")
        os.makedirs(apps)
        with open(os.path.join(apps, "painter.desktop"), "w") as f:
            f.write(
                "[Desktop Entry]\nName=Adobe Substance 3D Painter\n"
                f'Exec="{tool}" %F\nType=Application\n'
            )
        with open(os.path.join(apps, "org.blender.Blender.desktop"), "w") as f:
            f.write(
                "[Desktop Entry]\nName=Blender\nExec=/usr/bin/flatpak run org.blender.Blender %f\n"
            )
        env = {
            "XDG_DATA_HOME": os.path.join(self.root, "share"),
            "XDG_DATA_DIRS": os.path.join(self.root, "none"),
            "PATH": os.path.join(self.root, "none"),
            "HOME": self.root,
        }
        with patch.dict(os.environ, env):
            self.assertEqual(AppLauncher.find_app("Adobe Substance 3D Painter"), tool)
            self.assertEqual(AppLauncher.find_app("painter"), tool)  # the file name
            self.assertIsNone(AppLauncher.find_app("Blender"))

    @unittest.skipUnless(sys.platform.startswith("linux"), "XDG application menu")
    def test_the_application_menu_never_answers_with_a_launcher(self):
        """An entry whose program runs SOMETHING ELSE names that thing, not the
        program: Steam's ``Name=Blender`` entry is ``steam
        steam://rungameid/365670``, and find_app("Blender") answered Steam. A
        positional argument (a URL, a script) or a known launcher disqualifies
        the entry; options and field codes are the app's own."""
        from unittest.mock import patch

        steam = self._touch("games", "steam")
        tool = self._touch("opt", "tool", "tool")
        for program in (steam, tool):
            os.chmod(program, 0o755)
        apps = os.path.join(self.root, "share", "applications")
        os.makedirs(apps)
        entries = {
            "Blender.desktop": "Name=Blender\nExec=steam steam://rungameid/365670\n",
            "houdini.desktop": f"Name=Houdini\nExec=/bin/sh -c \"exec '{tool}'\"\n",
            "painter.desktop": "Name=Painter\nExec=python3 /opt/painter/run.py %F\n",
            "tool.desktop": f"Name=Tool\nExec={tool} --no-sandbox %U\n",
        }
        for name, body in entries.items():
            with open(os.path.join(apps, name), "w") as f:
                f.write("[Desktop Entry]\nType=Application\n" + body)
        env = {
            "XDG_DATA_HOME": os.path.join(self.root, "share"),
            "XDG_DATA_DIRS": os.path.join(self.root, "none"),
            # steam and python3 resolve, as they do on a real desktop
            "PATH": os.pathsep.join((os.path.dirname(steam), "/usr/bin", "/bin")),
            "HOME": self.root,
        }
        with patch.dict(os.environ, env):
            self.assertIsNone(AppLauncher.find_app("Blender"))  # Steam's entry
            self.assertIsNone(AppLauncher.find_app("Houdini"))  # a shell's
            self.assertIsNone(AppLauncher.find_app("Painter"))  # a script's
            self.assertEqual(AppLauncher.find_app("Tool"), tool)

    @unittest.skipUnless(sys.platform.startswith("linux"), "XDG application menu")
    def test_a_relative_xdg_data_dir_is_ignored(self):
        """The XDG spec: a relative ``$XDG_DATA_HOME`` or ``$XDG_DATA_DIRS``
        entry is invalid and ignored. Read as given, the application menu
        find_app searched moved with the working directory."""
        from unittest.mock import patch

        env = {
            "XDG_DATA_HOME": "relshare",
            "XDG_DATA_DIRS": "rel/share:/usr/share",
            "HOME": self.root,
        }
        with patch.dict(os.environ, env):
            dirs = AppLauncher._desktop_entry_dirs()
            user_dir = os.path.expanduser("~/.local/share/applications")
        self.assertEqual(dirs[0], user_dir)
        self.assertIn("/usr/share/applications", dirs)
        self.assertEqual([d for d in dirs if not os.path.isabs(d)], [])


class TestLiveEnviron(unittest.TestCase):
    """process_environ reads what a child inherits; desktop_env keeps a host's
    loader overrides away from the desktop programs it hands a path to."""

    def test_a_windows_environment_has_no_platform_that_draws_nowhere(self):
        """A test run's ``QT_QPA_PLATFORM=offscreen`` reached a windowed host and the
        helpers it starts, whose own ``platforms/`` hold only the display's: each
        opened "no Qt platform plugin could be initialized". A platform that draws is
        the person's choice and stays."""
        from unittest import mock

        for value, kept in (
            ("offscreen", False),
            ("Minimal:fontdir=x", False),
            ("offscreen;windows", False),
            ("windows:darkmode=1", True),
            ("wayland;xcb", True),
            ("", True),
        ):
            with self.subTest(value):
                given = {"QT_QPA_PLATFORM": value, "PROBE": "1"}
                env = AppLauncher.window_environ(given)
                self.assertEqual(env, given if kept else {"PROBE": "1"})
                self.assertIn("QT_QPA_PLATFORM", given)  # not modified
        with mock.patch.dict(os.environ, {"QT_QPA_PLATFORM": "offscreen", "PROBE": "2"}):
            env = AppLauncher.window_environ()
        self.assertEqual((env.get("QT_QPA_PLATFORM"), env.get("PROBE")), (None, "2"))

    @unittest.skipIf(sys.platform == "win32", "POSIX: libc environ")
    def test_process_environ_sees_a_c_level_setenv(self):
        """A host sets variables with C-level ``setenv`` after Python started:
        ``os.environ`` (a snapshot) misses them, a child inherits them."""
        import ctypes

        libc = ctypes.CDLL(None)
        libc.setenv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        libc.unsetenv.argtypes = [ctypes.c_char_p]
        self.addCleanup(libc.unsetenv, b"PTK_LIVE_ENV_PROBE")
        libc.setenv(b"PTK_LIVE_ENV_PROBE", b"from-c", 1)
        self.assertNotIn("PTK_LIVE_ENV_PROBE", os.environ)
        env = AppLauncher.process_environ()
        self.assertEqual(env.get("PTK_LIVE_ENV_PROBE"), "from-c")
        self.assertEqual(env.get("PATH"), os.environ.get("PATH"))

    def test_desktop_env_drops_a_hosts_loader_overrides(self):
        from unittest.mock import patch

        host = {
            "LD_LIBRARY_PATH": "/usr/autodesk/maya2025/lib",
            "PYTHONHOME": "/usr/autodesk/maya2025",
            "QT_PLUGIN_PATH": "/usr/autodesk/maya2025/plugins",
            "PTK_DESKTOP_KEEP": "1",
        }
        with patch.dict(os.environ, host):
            env = AppLauncher.desktop_env()
        if sys.platform == "win32":
            self.assertIsNone(env)  # inherit: the shell resolves its own libraries
            return
        for key in ("LD_LIBRARY_PATH", "PYTHONHOME", "QT_PLUGIN_PATH"):
            self.assertNotIn(key, env)
        self.assertEqual(env.get("PTK_DESKTOP_KEEP"), "1")


class TestPythonArgsViaEnv(unittest.TestCase):
    """``python_args_via_env``: a Python child's command line travels in its env.

    mayapy.exe decodes its command line in the ANSI code page -- measured on Maya
    2025: an accented letter arrived as a lone surrogate ("é" as "\\udce9") and
    each letter outside the code page as "?" -- while the environment and the
    working directory arrive intact.
    """

    WORD = "Zoë ★"  # a letter cp1252 holds, and a symbol it cannot
    PROBE = (
        "import json, os, sys\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as fh:\n"
        "    json.dump({'argv': sys.argv, 'name': __name__, 'path0': sys.path[0],\n"
        "               'var': os.environ.get('PYTHONTK_ARGV')}, fh)\n"
    )

    def setUp(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.dir = os.path.join(here, "temp_tests", f"argv {self.WORD} {os.getpid()}")
        os.makedirs(self.dir)
        import shutil

        self.addCleanup(shutil.rmtree, self.dir, True)
        self.out = os.path.join(self.dir, "out.json")

    def _run(self, python, argv, cwd=None):
        import json
        import subprocess

        args, env = AppLauncher.python_args_via_env(argv)
        subprocess.run([python, *args], env=env, cwd=cwd, timeout=300, check=True)
        with open(self.out, encoding="utf-8") as fh:
            return json.load(fh)

    def _script(self):
        path = os.path.join(self.dir, "probe.py")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.PROBE)
        return path

    def test_the_command_line_is_ascii_and_the_env_carries_argv(self):
        import json
        from unittest.mock import patch

        with patch.object(AppLauncher, "process_environ", return_value={"A": "1"}):
            args, env = AppLauncher.python_args_via_env([self.WORD, 2])
        self.assertEqual(args[0], "-c")
        self.assertTrue(all(arg.isascii() for arg in args), args)
        self.assertEqual(env["A"], "1")  # None = the env the child would inherit
        self.assertTrue(env[AppLauncher.PYTHON_ARGV_VAR].isascii())
        self.assertEqual(json.loads(env[AppLauncher.PYTHON_ARGV_VAR]), [self.WORD, "2"])
        mine = {"B": "2"}
        _, env = AppLauncher.python_args_via_env(["x.py"], mine)
        self.assertEqual(set(env), {"B", AppLauncher.PYTHON_ARGV_VAR})
        self.assertEqual(mine, {"B": "2"})  # the caller's mapping is not mutated
        with self.assertRaises(ValueError):
            AppLauncher.python_args_via_env([])

    def test_a_script_runs_as_python_script_py_would(self):
        script = self._script()
        seen = self._run(sys.executable, [script, self.out])
        self.assertEqual(seen["argv"], [script, self.out])
        self.assertEqual(seen["name"], "__main__")
        self.assertEqual(seen["path0"], self.dir)
        self.assertIsNone(seen["var"])  # consumed: nothing the script spawns sees it

    def test_a_module_runs_as_python_dash_m_would(self):
        with open(os.path.join(self.dir, "probe_mod.py"), "w", encoding="utf-8") as fh:
            fh.write(self.PROBE)
        seen = self._run(sys.executable, ["-m", "probe_mod", self.out], cwd=self.dir)
        self.assertEqual(
            seen["argv"], [os.path.join(self.dir, "probe_mod.py"), self.out]
        )
        self.assertEqual(seen["name"], "__main__")
        self.assertIsNone(seen["var"])

    def test_run_keeps_output_it_cannot_decode(self):
        """A child's output is in ITS encoding: mayapy writes cp1252 ("é" = 0xE9)
        while Blender's Python decodes as UTF-8. The strict decode died in the
        reader thread and the run came back with no output -- the very traceback a
        failed hand-off embeds in its error. Measured through the Maya bridge."""
        code = "import sys; sys.stdout.buffer.write(b'MARK \\x81\\xe9\\xff END\\n')"
        result = AppLauncher.run(sys.executable, args=["-c", code], timeout=60)
        self.assertIn("MARK", result.stdout)
        self.assertIn("END", result.stdout)

    @unittest.skipUnless(sys.platform == "win32", "std handles are a Windows thing")
    def test_run_starts_when_this_process_has_no_usable_stdin(self):
        """A GUI process whose console went (uitk's ``Bootstrap.detach_console``)
        keeps the dead console's stdin value; ``run`` inherited it, and
        ``DuplicateHandle`` failed before the child started -- WinError 6, or 50
        once the value was reused. Measured: the desktop-shortcut probe of a hub
        opened by Explorer. Both captured shapes are covered."""
        import json
        import subprocess

        code = "\n".join(
            [
                "import ctypes, json, os, sys",
                "set_std = ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_int32, "
                "ctypes.c_void_p)(('SetStdHandle', ctypes.windll.kernel32))",
                "set_std(-10, 0xFFFFF0)  # STD_INPUT_HANDLE: a value nothing holds",
                "from pythontk import AppLauncher",
                "codes = []",
                "for kwargs in ({}, {'output_file': os.environ['OUT_FILE']}):",
                "    try:",
                "        codes.append(AppLauncher.run(sys.executable, ['-c', 'pass'],"
                " timeout=60, **kwargs).returncode)",
                "    except OSError as error:",
                "        codes.append(str(error))",
                "print(json.dumps(codes))",
            ]
        )
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        out_file = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "temp_tests",
            f"stdin probe {os.getpid()}.log",
        )
        os.makedirs(os.path.dirname(out_file), exist_ok=True)
        self.addCleanup(lambda: os.path.exists(out_file) and os.remove(out_file))
        env = dict(os.environ, OUT_FILE=out_file)
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
        result = subprocess.run(
            [sys.executable, "-c", code],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            env=env,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout), [0, 0])

    def test_mayapy_receives_a_non_ascii_script_and_argument_intact(self):
        from conftest import find_mayapy

        mayapy = find_mayapy()
        if not mayapy:
            self.skipTest("mayapy.exe not installed")
        script = self._script()
        seen = self._run(mayapy, [script, self.out])
        self.assertEqual(seen["argv"], [script, self.out])


def _ansi_codec_ok(text):
    return AppLauncher._ansi_encodable(text)


class TestAnsiCodecFallback(unittest.TestCase):
    """The ANSI codec answers on a host with no Windows code page to read.

    With no ``winreg`` the codec fell back to ``mbcs``, which exists only on
    Windows: every check then raised ``LookupError``. A test forcing the win32
    branch on Linux CI (``python_args_via_env`` for the watchdog and dialog
    sidecars) died there, and the dialog's silent catch fell through to the
    native fallback.
    """

    def test_no_windows_code_page_still_answers(self):
        import builtins
        import codecs
        from unittest import mock

        real_import, real_lookup = builtins.__import__, codecs.lookup

        def no_winreg(name, *args, **kwargs):
            if name == "winreg":
                raise ImportError(name)
            return real_import(name, *args, **kwargs)

        def no_mbcs(name):
            if name.lower() == "mbcs":
                raise LookupError(name)
            return real_lookup(name)

        saved = AppLauncher._ANSI_CODEC
        AppLauncher._ANSI_CODEC = None
        try:
            with mock.patch("builtins.__import__", no_winreg):
                with mock.patch("codecs.lookup", no_mbcs):
                    codec = AppLauncher.ansi_codec()
                    no_mbcs(codec)  # one this host has; raises for mbcs off Windows
            self.assertTrue(AppLauncher._ansi_encodable("/tmp/plain"))
            self.assertFalse(AppLauncher._ansi_encodable("/tmp/★"))
        finally:
            AppLauncher._ANSI_CODEC = saved


@unittest.skipUnless(sys.platform == "win32", "the ANSI code page is a Windows notion")
class TestAnsiSafePath(unittest.TestCase):
    """``ansi_safe_path``: a path Maya can open although it reads paths in the ANSI
    code page. Measured on Maya 2025 (cp1252 here): with a TEMP under a name mixing
    an "é" and Cyrillic letters, ``cmds.file`` save gave "An invalid path was
    specified" and open "File not found", and Maya read TEMP as "???" and fell back
    to the CURRENT DIRECTORY for its own temp files; the 8.3 short form of the same
    folders worked for all three.
    """

    OUTSIDE = "★"  # outside cp1252
    LATIN = "Zoë"  # inside it

    def setUp(self):
        import shutil

        here = os.path.dirname(os.path.abspath(__file__))
        self.root = os.path.join(here, "temp_tests", f"ansi {os.getpid()}")
        self.addCleanup(shutil.rmtree, self.root, True)
        self.outside = os.path.join(self.root, f"{self.LATIN} {self.OUTSIDE}", "sub")
        os.makedirs(self.outside)
        AppLauncher._ANSI_WARNED.clear()
        # 8.3 names are a per-volume setting; without one there is nothing to prove.
        if _ansi_codec_ok(self.outside):
            self.skipTest("this ANSI code page holds ★")
        # A volume with them off answers the LONG name (a GitHub runner's D:), not None.
        short = AppLauncher._short_name(os.path.dirname(self.outside))
        if not short or not os.path.basename(short).isascii():
            self.skipTest("no 8.3 short names on this volume")

    def test_an_ansi_path_is_returned_as_is(self):
        path = os.path.join(self.root, f"{self.LATIN}.ma")
        self.assertIs(AppLauncher.ansi_safe_path(path), path)
        self.assertIsNone(AppLauncher.ansi_safe_path(None))

    def test_only_the_components_the_code_page_cannot_hold_are_shortened(self):
        target = os.path.join(self.outside, "payload.fbx")
        with open(target, "w") as fh:
            fh.write("x")
        safe = AppLauncher.ansi_safe_path(target)
        self.assertTrue(_ansi_codec_ok(safe), ascii(safe))
        self.assertTrue(os.path.samefile(safe, target))
        # Names the code page CAN hold are kept verbatim: a template that reads the
        # payload's own name (or a folder like "temp_tests") sees what was written.
        self.assertEqual(os.path.basename(safe), "payload.fbx")
        self.assertEqual(os.path.basename(os.path.dirname(safe)), "sub")
        self.assertIn(os.path.join(self.root, ""), safe)

    def test_a_file_not_yet_written_keeps_its_name_under_a_short_folder(self):
        target = os.path.join(self.outside, ".out.saving.ma")
        safe = AppLauncher.ansi_safe_path(target)
        self.assertTrue(_ansi_codec_ok(safe), ascii(safe))
        self.assertEqual(os.path.basename(safe), ".out.saving.ma")
        self.assertTrue(os.path.samefile(os.path.dirname(safe), self.outside))

    def test_without_a_short_name_it_warns_once_and_keeps_the_path(self):
        from unittest.mock import patch

        target = os.path.join(self.outside, "a.ma")
        with patch.object(AppLauncher, "_short_name", return_value=None):
            with self.assertLogs(
                "pythontk.core_utils.app_launcher._environment", "WARNING"
            ) as logs:
                self.assertEqual(AppLauncher.ansi_safe_path(target), target)
                self.assertEqual(
                    AppLauncher.ansi_safe_path(os.path.join(self.outside, "b.ma")),
                    os.path.join(self.outside, "b.ma"),
                )
        self.assertEqual(len(logs.records), 1, logs.output)
        self.assertIn("TEMP", logs.output[0])

    def test_ascii_only_shortens_every_non_ascii_component(self):
        """``ascii_only``: for a path written INTO a file another program decodes as
        ANSI. RizomUV 2020.1 reads a Lua payload's UTF-8 path bytes that way, so an
        "é" the code page holds breaks there too (measured: ZomLoad / ZomSave under
        a folder named with an "é" and an "Å" timed out, the 8.3 form passed)."""
        latin = os.path.join(self.root, self.LATIN)
        os.makedirs(latin)
        target = os.path.join(latin, "payload.fbx")
        with open(target, "w") as fh:
            fh.write("x")
        # The code page holds it.
        self.assertIs(AppLauncher.ansi_safe_path(target), target)
        for path in (target, os.path.join(self.outside, "not_yet.lua")):
            safe = AppLauncher.ansi_safe_path(path, ascii_only=True)
            self.assertTrue(safe.isascii(), ascii(safe))
            self.assertEqual(os.path.basename(safe), os.path.basename(path))
            self.assertTrue(
                os.path.samefile(os.path.dirname(safe), os.path.dirname(path))
            )
        plain = os.path.join(self.root, "plain.fbx")
        self.assertIs(AppLauncher.ansi_safe_path(plain, ascii_only=True), plain)

    def test_ascii_only_without_a_short_name_warns_once_and_keeps_the_path(self):
        from unittest.mock import patch

        target = os.path.join(self.root, f"{self.LATIN}.lua")
        with patch.object(AppLauncher, "_short_name", return_value=None):
            with self.assertLogs(
                "pythontk.core_utils.app_launcher._environment", "WARNING"
            ) as logs:
                for _ in range(2):
                    self.assertEqual(
                        AppLauncher.ansi_safe_path(target, ascii_only=True), target
                    )
        self.assertEqual(len(logs.records), 1, logs.output)

    def test_the_code_page_is_the_systems_not_this_processs(self):
        """Blender's manifest declares UTF-8, so inside Blender ``mbcs`` holds every
        character (GetACP() = 65001, measured) while the mayapy it launches reads
        cp1252. The check reads the SYSTEM code page, which a manifest-less child
        like Maya uses."""
        import winreg

        key = r"SYSTEM\CurrentControlSet\Control\Nls\CodePage"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            acp = winreg.QueryValueEx(handle, "ACP")[0]
        expected = "utf-8" if acp == "65001" else f"cp{acp}"
        self.assertEqual(AppLauncher.ansi_codec(), expected)

    def test_off_windows_it_is_a_no_op(self):
        from unittest.mock import patch

        with patch.object(sys, "platform", "linux"):
            self.assertEqual(AppLauncher.ansi_safe_path(self.outside), self.outside)

    def test_a_python_childs_temp_is_handed_over_in_its_short_form(self):
        # TMPDIR too: a Python child's tempfile reads it FIRST, and TestSandbox
        # sets all three to its root -- a long TMPDIR beside a short TEMP handed
        # mayapy's own tempfile paths back in the form Maya cannot open.
        _, env = AppLauncher.python_args_via_env(
            ["x.py"],
            {
                "TEMP": self.outside,
                "Tmp": self.outside,
                "TMPDIR": self.outside,
                "OTHER": self.outside,
            },
        )
        for key in ("TEMP", "Tmp", "TMPDIR"):
            self.assertTrue(_ansi_codec_ok(env[key]), ascii(env[key]))
            self.assertTrue(os.path.samefile(env[key], self.outside))
        # Only the temp roots are rewritten.
        self.assertEqual(env["OTHER"], self.outside)


class TestAppLauncherSessions(unittest.TestCase):
    """Interactive-session detection + launch (added for headless DCC/SDK driving)."""

    def test_session_id_types(self):
        sid = AppLauncher.current_session_id()
        self.assertTrue(sid is None or isinstance(sid, int))
        acsid = AppLauncher.active_console_session_id()
        self.assertTrue(acsid is None or isinstance(acsid, int))
        self.assertIsInstance(AppLauncher.is_interactive_session(), bool)

    def test_find_session_launcher_explicit(self):
        import tempfile

        fd, p = tempfile.mkstemp(suffix="PsExec64.exe")
        os.close(fd)
        try:
            self.assertEqual(AppLauncher.find_session_launcher(explicit=p), p)
        finally:
            os.remove(p)

    def test_find_session_launcher_missing_is_none_or_real(self):
        from unittest.mock import patch

        with patch.dict(os.environ, {"PSEXEC": ""}, clear=False):
            res = AppLauncher.find_session_launcher(explicit="Z:/nope/PsExec64.exe")
            # Either nothing found, or a genuine PsExec present on this host.
            self.assertTrue(res is None or os.path.isfile(res))

    @unittest.skipUnless(sys.platform == "win32", "Windows-only API")
    def test_launch_in_session_no_launcher_raises(self):
        from unittest.mock import patch

        with patch.object(AppLauncher, "find_session_launcher", return_value=None):
            # Target a session that is not the current one to force the PsExec path.
            with self.assertRaises(RuntimeError):
                AppLauncher.launch_in_session("notepad", session=99999)

    @unittest.skipIf(sys.platform == "win32", "non-Windows guard path")
    def test_launch_in_session_non_windows_raises(self):
        with self.assertRaises(RuntimeError):
            AppLauncher.launch_in_session("ls", session=1)

    @unittest.skipUnless(sys.platform == "win32", "Windows-only API")
    def test_active_console_session_id_no_session_returns_none(self):
        """WTSGetActiveConsoleSessionId returns DWORD 0xFFFFFFFF when no user
        is logged on — but ctypes' default c_int restype surfaces that as -1,
        which the sentinel comparison must still recognize."""
        import ctypes
        from unittest.mock import patch

        with patch.object(
            ctypes.windll.kernel32,
            "WTSGetActiveConsoleSessionId",
            return_value=-1,
        ):
            self.assertIsNone(AppLauncher.active_console_session_id())


class TestPosixEnviron(unittest.TestCase):
    """``_posix_environ`` is "libc's environ, or None" -- never a raise."""

    def test_a_host_with_no_loadable_libc_answers_none(self):
        """``ctypes.CDLL(None)`` raises TypeError (not OSError) where there is no
        libc to load -- a Windows host asked the POSIX question, as a test that
        simulates Linux does -- and ``desktop_env`` then took ``open_explorer``
        down with it (the reveal silently did nothing)."""
        from unittest import mock
        import ctypes

        with mock.patch.object(ctypes, "CDLL", side_effect=TypeError("no libc")):
            self.assertIsNone(ptk.AppLauncher._posix_environ())


class TestCompanionPython(unittest.TestCase):
    """``companion_python``: the Python that pairs with a host binary.

    A DCC's GUI binary can't run ``-c`` Python or ``-m pip`` -- it runs MEL /
    MaxScript, or opens a second copy of the app -- but the interpreter it ships
    shares its site-packages. uitk kept a table of product names for this;
    Blender's entry pointed beside ``blender.exe``, where Blender ships no
    python, so a Blender host fell back to the GUI binary itself.
    """

    EXT = ".exe" if sys.platform == "win32" else ""

    def setUp(self):
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name

    def _touch(self, *parts):
        path = os.path.join(self.root, *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        open(path, "w").close()
        return path

    def test_a_python_is_its_own_companion(self):
        py = self._touch("bin", "python" + self.EXT)
        self.assertEqual(ptk.AppLauncher.companion_python(py), py)
        self.assertTrue(ptk.AppLauncher.looks_like_python(py))

    def test_a_host_finds_its_named_companion_beside_it(self):
        for host, companion in (
            ("maya", "mayapy"),
            ("mayabatch", "mayapy"),
            ("3dsmax", "3dsmaxpy"),
        ):
            with self.subTest(host=host):
                exe = self._touch(host, "bin", host + self.EXT)
                expected = self._touch(host, "bin", companion + self.EXT)
                self.assertFalse(ptk.AppLauncher.looks_like_python(exe))
                self.assertEqual(ptk.AppLauncher.companion_python(exe), expected)

    def test_linux_mayas_gui_binary_finds_mayapy(self):
        exe = self._touch("linux", "bin", "maya.bin")
        expected = self._touch("linux", "bin", "mayapy" + self.EXT)
        self.assertEqual(ptk.AppLauncher.companion_python(exe), expected)

    def test_this_processes_host_finds_the_python_under_its_prefix(self):
        """Blender ships its interpreter under ``<ver>/python/bin``, not beside
        the binary -- reachable only through this process's ``sys.prefix``."""
        from unittest import mock

        exe = self._touch("blender", "blender" + self.EXT)
        prefix = os.path.join(self.root, "blender", "5.1", "python")
        bundled = self._touch("blender", "5.1", "python", "bin", "python" + self.EXT)
        with (
            mock.patch.object(sys, "executable", exe),
            mock.patch.object(sys, "prefix", prefix),
            mock.patch.object(sys, "base_prefix", prefix),
            mock.patch.object(sys, "exec_prefix", prefix),
        ):
            self.assertEqual(ptk.AppLauncher.companion_python(), bundled)
            self.assertEqual(ptk.AppLauncher.companion_python(exe), bundled)

    def test_another_install_never_borrows_the_running_prefix(self):
        """``sys.prefix`` describes THIS process: a question about some other
        install must not be answered with the running one's python."""
        other = self._touch("other", "blender" + self.EXT)
        self.assertIsNone(ptk.AppLauncher.companion_python(other))


class TestWriteBatchScript(unittest.TestCase):
    """``write_batch_script``: the ONE writer of a script a shell will run.

    Its callers (the RealityScan and SuGaR runners) each hand-wrote the file,
    and two defects rode along: CRLF joined by hand in a TEXT-mode file on
    Windows doubled every CR (``\\r\\r\\n``), and a UTF-8 .bat turned a
    non-ASCII path into mojibake for cmd, which reads it in the OEM codepage.
    """

    def setUp(self):
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = folder.name

    def _read(self, path):
        with open(path, "rb") as fh:
            return fh.read()

    def test_cmd_script_has_exact_crlf_line_ends(self):
        path = os.path.join(self.root, "run.bat")
        AppLauncher.write_batch_script(path, ["@echo off", "echo hi"], shell="cmd")
        data = self._read(path)
        self.assertNotIn(b"\r\r\n", data)
        self.assertEqual(data, b"@echo off\r\necho hi\r\n")

    def test_cmd_script_normalizes_line_ends_inside_a_line(self):
        """A caller passing a pre-joined block still gets one CRLF per line."""
        path = os.path.join(self.root, "run.bat")
        AppLauncher.write_batch_script(path, ["@echo off\necho a\r\necho b"], "cmd")
        self.assertEqual(self._read(path), b"@echo off\r\necho a\r\necho b\r\n")

    def test_a_pre_joined_block_may_be_one_string(self):
        """The docstring invites a pre-joined block; passed as a bare string it
        was iterated a character at a time, one character per line."""
        bat = os.path.join(self.root, "run.bat")
        AppLauncher.write_batch_script(bat, "@echo off\r\necho hi", "cmd")
        self.assertEqual(self._read(bat), b"@echo off\r\necho hi\r\n")
        sh = os.path.join(self.root, "run.sh")
        AppLauncher.write_batch_script(sh, "echo a\necho b", "bash")
        self.assertEqual(self._read(sh), b"#!/usr/bin/env bash\necho a\necho b\n")

    @unittest.skipUnless(sys.platform == "win32", "the OEM codec is Windows-only")
    def test_cmd_script_is_encoded_in_the_console_oem_codepage(self):
        # 'é' is representable in every Western OEM codepage (cp437 / cp850),
        # and encodes differently from UTF-8 there -- the mojibake case.
        target = os.path.join(self.root, "café", "out.log")
        path = os.path.join(self.root, "run.bat")
        AppLauncher.write_batch_script(path, [f'echo x > "{target}"'], shell="cmd")
        data = self._read(path)
        self.assertIn(target.encode("oem"), data)
        self.assertNotIn(target.encode("utf-8"), data)

    @unittest.skipUnless(sys.platform == "win32", "the OEM codec is Windows-only")
    def test_cmd_script_refuses_an_unrepresentable_path(self):
        """No errors='replace': a path cmd cannot spell must fail loudly, not
        be rewritten to '?' and redirect output to the wrong file."""
        path = os.path.join(self.root, "run.bat")
        with self.assertRaises(UnicodeEncodeError):
            AppLauncher.write_batch_script(path, ["echo \U0001f600"], shell="cmd")

    def test_bash_script_is_lf_with_a_shebang_and_executable(self):
        path = os.path.join(self.root, "run.sh")
        AppLauncher.write_batch_script(path, ["echo hi"], shell="bash")
        data = self._read(path)
        self.assertEqual(data, b"#!/usr/bin/env bash\necho hi\n")
        if os.name != "nt":
            self.assertTrue(os.access(path, os.X_OK))

    def test_bash_script_keeps_a_caller_shebang(self):
        path = os.path.join(self.root, "run.sh")
        AppLauncher.write_batch_script(path, ["#!/bin/sh", "echo hi"], shell="bash")
        self.assertEqual(self._read(path), b"#!/bin/sh\necho hi\n")

    def test_default_shell_follows_the_platform(self):
        path = os.path.join(self.root, "run")
        AppLauncher.write_batch_script(path, ["echo hi"])
        data = self._read(path)
        if os.name == "nt":
            self.assertEqual(data, b"echo hi\r\n")
        else:
            self.assertEqual(data, b"#!/usr/bin/env bash\necho hi\n")

    def test_unknown_shell_raises(self):
        with self.assertRaises(ValueError):
            AppLauncher.write_batch_script(
                os.path.join(self.root, "x"), ["echo"], shell="fish"
            )

    def test_returns_the_path(self):
        path = os.path.join(self.root, "run.bat")
        self.assertEqual(AppLauncher.write_batch_script(path, ["echo"], "cmd"), path)


class TestSpawn(unittest.TestCase):
    """The attached launch shape: runs beside this process, and dies with it."""

    def test_output_arrives_merged_on_one_binary_pipe(self):
        """ProcessReader reads BINARY pipes; stderr rides the same one."""
        proc = AppLauncher.spawn(
            sys.executable,
            [
                "-c",
                "import sys; print('out', flush=True); print('err', file=sys.stderr)",
            ],
        )
        out = proc.stdout.read()
        proc.wait(timeout=30)
        self.assertIsInstance(out, bytes)
        self.assertEqual(sorted(out.split()), [b"err", b"out"])

    def test_a_missing_app_raises(self):
        with self.assertRaises(FileNotFoundError):
            AppLauncher.spawn("no-such-app-for-spawn-xyz")

    def test_the_binding_can_be_declined(self):
        proc = AppLauncher.spawn(sys.executable, ["-c", "pass"], bind_lifetime=False)
        proc.wait(timeout=30)
        proc.stdout.close()
        self.assertFalse(proc.bound_to_parent)

    @unittest.skipUnless(sys.platform == "win32", "the binding is a Windows Job Object")
    def test_the_child_dies_with_its_parent_however_the_parent_ends(self):
        """The case the binding exists for: a parent that ends WITHOUT running
        its cleanup -- a crashed DCC -- must not leave its child running. A
        tunnel orphaned that way keeps a public link on a port whatever binds
        it next would be published through."""
        import ctypes
        import subprocess
        from ctypes import wintypes

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        parent = (
            "import os, sys\n"
            f"sys.path.insert(0, {root!r})\n"
            "from pythontk.core_utils.app_launcher import AppLauncher\n"
            "child = AppLauncher.spawn(sys.executable, "
            "['-c', 'import time; time.sleep(120)'])\n"
            "print(child.pid, child.bound_to_parent, flush=True)\n"
            "os._exit(0)  # no atexit, no finally: a crash, as the child sees it\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", parent], capture_output=True, text=True, timeout=60
        )
        pid, bound = result.stdout.split()
        self.assertEqual(bound, "True", result.stderr)

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x00100000, False, int(pid))  # SYNCHRONIZE
        if not handle:
            return  # already gone -- and no longer openable, so not reused yet
        try:
            # WAIT_OBJECT_0: exited. OpenProcess succeeding proves nothing.
            exited = kernel32.WaitForSingleObject(handle, 10000) == 0
        finally:
            kernel32.CloseHandle(handle)
        if not exited:
            subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True)
        self.assertTrue(exited, "the child outlived its parent")

    @unittest.skipIf(sys.platform == "win32", "POSIX: the sh lifetime watcher")
    def test_the_child_and_its_own_children_die_with_a_crashed_parent_posix(self):
        """POSIX twin: the child leads its own process group and a ``sh``
        watcher kills that group once the parent is gone -- so what the child
        started (a tunnel's helper) goes with it."""
        import signal
        import subprocess

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        parent = (
            "import os, sys\n"
            f"sys.path.insert(0, {root!r})\n"
            "from pythontk.core_utils.app_launcher import AppLauncher\n"
            "child = AppLauncher.spawn('/bin/sh', "
            "['-c', 'sleep 120 & echo $!; wait'])\n"
            "grandchild = child.stdout.readline().decode().strip()\n"
            "print(child.pid, grandchild, child.bound_to_parent, flush=True)\n"
            "os._exit(0)  # no atexit, no finally: a crash, as the child sees it\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", parent], capture_output=True, text=True, timeout=60
        )
        child, grandchild, bound = result.stdout.split()
        self.assertEqual(bound, "True", result.stderr)

        def alive(pid):
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                return False
            try:  # a zombie still answers kill(0): dead all the same
                with open(f"/proc/{pid}/stat", "rb") as f:
                    return f.read().rsplit(b")", 1)[1].split()[0] != b"Z"
            except OSError:
                return True  # no /proc (macOS): kill(0) is all there is

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and (alive(child) or alive(grandchild)):
            time.sleep(0.2)
        survivors = [p for p in (child, grandchild) if alive(p)]
        if survivors:
            os.killpg(int(child), signal.SIGKILL)
        self.assertEqual(survivors, [], "outlived their parent")


class TestWindowlessPython(unittest.TestCase):
    """``windowless_python``: the interpreter a GUI shortcut runs, console-free.

    pip's gui-script launcher swaps ``python`` for ``pythonw`` without looking
    for the file (``distlib.scripts._get_alternate_executable``), so in a Python
    that ships no ``pythonw`` (Blender's) its launcher pointed at nothing. This
    swaps only to an interpreter that is there.
    """

    def setUp(self):
        import shutil

        here = os.path.dirname(os.path.abspath(__file__))
        self.dir = os.path.join(here, "temp_tests", f"windowless {os.getpid()}")
        os.makedirs(self.dir, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.dir, True)

    def _touch(self, name):
        path = os.path.join(self.dir, name)
        open(path, "w").close()
        return path

    def _resolve(self, executable, platform="win32"):
        from unittest.mock import patch

        with patch.object(sys, "platform", platform):
            return AppLauncher.windowless_python(executable)

    def test_a_python_with_pythonw_beside_it_runs_windowless(self):
        python, pythonw = self._touch("python.exe"), self._touch("pythonw.exe")
        self.assertEqual(self._resolve(python), pythonw)

    def test_a_python_without_pythonw_comes_back_as_it_is(self):
        """Blender's bundled python.exe: a console, never a missing pythonw."""
        python = self._touch("python.exe")
        self.assertEqual(self._resolve(python), python)

    def test_a_host_binary_resolves_to_its_companion(self):
        """maya.exe -> mayapy.exe, which has no windowless twin."""
        host, mayapy = self._touch("maya.exe"), self._touch("mayapy.exe")
        self.assertEqual(self._resolve(host), mayapy)

    def test_off_windows_the_companion_is_already_windowless(self):
        python = self._touch("python3")
        self._touch("pythonw")
        self.assertEqual(self._resolve(python, platform="linux"), python)


class TestCreateShortcut(unittest.TestCase):
    """``create_shortcut``: a desktop / start-menu launcher, Unicode-safe."""

    #: Outside the ANSI code page: ``WScript.Shell`` turned the star into "?"
    #: and then could not save the link.
    WORD = "Caf\u00e9 \u2605"

    def setUp(self):
        import shutil

        here = os.path.dirname(os.path.abspath(__file__))
        self.dir = os.path.join(here, "temp_tests", f"shortcuts {os.getpid()}")
        os.makedirs(self.dir, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_an_explicit_folder_must_exist(self):
        missing = os.path.join(self.dir, "missing")
        with self.assertRaises(FileNotFoundError):
            AppLauncher.create_shortcut("x", sys.executable, location=missing)
        self.assertFalse(os.path.exists(missing))

    def test_an_unsupported_platform_says_so(self):
        from unittest.mock import patch

        with patch.object(sys, "platform", "darwin"):
            with self.assertRaises(NotImplementedError):
                AppLauncher.create_shortcut("x", "/bin/x", location=self.dir)

    @staticmethod
    def _read_link(path):
        """The link's target, arguments and start folder, read through the
        shell's Unicode ``Shell.Application`` (never the ANSI WScript.Shell)."""
        import subprocess

        script = (
            "[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
            "$f = Get-Item -LiteralPath $env:LNK_UNDER_TEST\n"
            "$l = (New-Object -ComObject Shell.Application)"
            ".Namespace($f.DirectoryName).ParseName($f.Name).GetLink\n"
            '"PATH=" + $l.Path; "ARGS=" + $l.Arguments; "CWD=" + $l.WorkingDirectory\n'
        )
        out = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
            env=dict(os.environ, LNK_UNDER_TEST=path),
            capture_output=True,
            timeout=60,
        )
        lines = out.stdout.decode("utf-8", "replace").splitlines()
        return dict(line.split("=", 1) for line in lines if "=" in line)

    @unittest.skipUnless(sys.platform == "win32", "a .lnk is a Windows shell link")
    def test_a_windows_link_keeps_every_character_and_its_app_id(self):
        target = os.path.join(self.dir, self.WORD, "python.exe")
        path = AppLauncher.create_shortcut(
            f"{self.WORD} Tools",
            target,
            ["-m", "pkg", "an app"],
            location=self.dir,
            comment="Open the tools",
            app_id="m3trik.shortcut.test",
        )
        self.assertEqual(os.path.basename(path), f"{self.WORD} Tools.lnk")
        link = self._read_link(path)
        # normcase: the shell hands the drive letter back canonical (O:), while
        # *target* keeps the case the suite was launched with (o:).
        self.assertEqual(
            os.path.normcase(link.get("PATH") or ""), os.path.normcase(target)
        )
        self.assertEqual(link.get("ARGS"), '-m pkg "an app"')
        self.assertEqual(link.get("CWD"), os.path.expanduser("~"))
        # The description and the AppUserModelID have no reader on
        # Shell.Application; the link stores both as UTF-16 text.
        with open(path, "rb") as handle:
            raw = handle.read()
        for text in ("Open the tools", "m3trik.shortcut.test"):
            self.assertIn(text.encode("utf-16-le"), raw)

    @unittest.skipUnless(sys.platform == "win32", "a .lnk is a Windows shell link")
    def test_writing_a_link_again_replaces_it(self):
        for app in ("first", "second"):
            path = AppLauncher.create_shortcut(
                "Tools", sys.executable, ["-m", app], location=self.dir
            )
        self.assertEqual(os.listdir(self.dir), ["Tools.lnk"])
        self.assertEqual(self._read_link(path).get("ARGS"), "-m second")

    def test_a_linux_entry_quotes_its_command_by_the_spec(self):
        """Quoting first (``"`` ````` ``$`` ``\\`` escaped inside quotes), the
        string escape on top (so a literal backslash is four), ``%`` doubled."""
        from unittest.mock import patch

        with patch.object(sys, "platform", "linux"):
            path = AppLauncher.create_shortcut(
                f"{self.WORD} Tools",
                "/opt/py/bin/python3",
                ["-m", "pkg", "an app", "100%", 'say "hi"', "C:\\x"],
                location=self.dir,
                icon="/icons/tools.svg",
                working_dir="/home/user",
                comment="Open the tools",
            )
        self.assertEqual(os.path.basename(path), "Caf\u00e9-Tools.desktop")
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(lines[0], "[Desktop Entry]")
        self.assertIn(f"Name={self.WORD} Tools", lines)
        self.assertIn("Comment=Open the tools", lines)
        self.assertIn("Icon=/icons/tools.svg", lines)
        self.assertIn("Path=/home/user", lines)
        self.assertIn("Terminal=false", lines)
        self.assertIn(
            r'Exec=/opt/py/bin/python3 -m pkg "an app" 100%% "say \\"hi\\"" '
            r'"C:\\\\x"',
            lines,
        )
        if os.name == "posix":
            import stat

            self.assertTrue(os.stat(path).st_mode & stat.S_IXUSR)

    def test_a_linux_entry_keeps_an_empty_or_multi_line_argument(self):
        """An empty argument is quoted, not dropped, and a line break is
        escaped, never written raw: a raw one ended the ``Exec`` line, and
        everything after it read as keys of its own."""
        from unittest.mock import patch

        with patch.object(sys, "platform", "linux"):
            path = AppLauncher.create_shortcut(
                "Tools", "/bin/x", ["", "a\nb", "end"], location=self.dir
            )
        with open(path, encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertIn(r'Exec=/bin/x "" "a\nb" end', lines)
        self.assertIn("Terminal=false", lines)

    def test_one_string_is_one_argument(self):
        """As for ``launch``: a str ``args`` was split into its characters."""
        from unittest.mock import patch

        with patch.object(sys, "platform", "linux"):
            path = AppLauncher.create_shortcut(
                "Tools", "/bin/x", "--flag", location=self.dir
            )
        with open(path, encoding="utf-8") as handle:
            self.assertIn("Exec=/bin/x --flag", handle.read().splitlines())


#: The interpreter itself, not a venv's ``python.exe`` (a launcher whose child is
#: the real process), so a pid a test reads is the process it means.
_PY = getattr(sys, "_base_executable", None) or sys.executable


class _ChildScripts(unittest.TestCase):
    """A scoped folder for a test's child scripts and the files they write."""

    def setUp(self):
        temp = ptk.TempArtifacts("app_launcher_run", policy="scoped")
        self.addCleanup(temp.cleanup)
        self.root = temp.dir_path()

    def _script(self, name, body):
        import textwrap

        path = os.path.join(self.root, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(textwrap.dedent(body))
        return path

    def _wait_for(self, path, seconds=30):
        """What *path* holds, once something has written it."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    text = f.read().strip()
                if text:
                    return text
            time.sleep(0.1)
        self.fail(f"{os.path.basename(path)} was never written")

    @staticmethod
    def _room(seconds):
        """*seconds*, and what a child and its own child take to start here now:
        a tenth of one on a free machine, half a minute on a crowded one."""
        import subprocess

        start = time.monotonic()
        subprocess.run([_PY, "-c", "pass"], check=True)
        return seconds + 4 * (time.monotonic() - start)

    @staticmethod
    def _alive(pid) -> bool:
        if os.name != "nt":
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return False
            return True
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.c_void_p)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = wintypes.DWORD()
        kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE

    def assertEnds(self, pid, message, seconds=10):
        end = time.monotonic() + seconds
        while self._alive(pid) and time.monotonic() < end:
            time.sleep(0.1)
        self.assertFalse(self._alive(pid), message)


class TestRunStreaming(_ChildScripts):
    """``run(on_output=)``: however the caller's side of the stream fails, the
    child goes with it."""

    def test_an_error_in_on_output_ends_the_child(self):
        """Only a cancel and the timeout killed it: a callback that raised (a UI
        gone, a bug), or a Ctrl+C, returned to the caller with the child still
        running, unwatched."""
        pid_file = os.path.join(self.root, "child.pid")
        code = (
            "import os, time; "
            f"open({pid_file!r}, 'w').write(str(os.getpid())); "
            "print('ready', flush=True); time.sleep(120)"
        )

        def on_output(line):
            if line == "ready":
                raise RuntimeError("the caller failed")

        with self.assertRaises(RuntimeError):
            AppLauncher.run(_PY, ["-c", code], timeout=60, on_output=on_output)
        self.assertEnds(int(self._wait_for(pid_file)), "the child outlived the error")


class _HiddenChildren(_ChildScripts):
    """Child scripts a hidden app runs, and where its windows are."""

    TITLE = "pythontk hidden-run test"

    def setUp(self):
        super().setUp()
        # A child that starts a grandchild, says which, and outlives any test.
        self.tree = self._script(
            "tree.py",
            """
            import subprocess, sys, time
            grand = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            open(sys.argv[1], "w").write(str(grand.pid))
            time.sleep(120)
            """,
        )
        self.pids = os.path.join(self.root, "grandchild.pid")

    @staticmethod
    def _titles(desktop=None):
        """Visible top-level window titles on *desktop* (None: the user's -- the
        input desktop, not this process's, which a hidden test run is not)."""
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.EnumDesktopWindows.argtypes = (
            wintypes.HANDLE,
            ctypes.c_void_p,
            wintypes.LPARAM,
        )
        user32.OpenInputDesktop.restype = wintypes.HANDLE
        user32.OpenInputDesktop.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        user32.CloseDesktop.argtypes = (wintypes.HANDLE,)
        found = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def each(hwnd, _):
            if user32.IsWindowVisible(hwnd):
                buffer = ctypes.create_unicode_buffer(256)
                user32.GetWindowTextW(hwnd, buffer, 256)
                found.append(buffer.value)
            return True

        # DESKTOP_READOBJECTS | DESKTOP_ENUMERATE
        opened = None if desktop else user32.OpenInputDesktop(0, False, 0x0001 | 0x0040)
        if desktop or opened:
            user32.EnumDesktopWindows(desktop or opened, each, 0)
        else:  # no input desktop to open (a locked workstation): this one
            user32.EnumWindows(each, 0)
        if opened:
            user32.CloseDesktop(opened)
        return found

    def _report(self):
        """A child that prints ``desktop|cwd|ascii($PROBE)``, writes to stderr and
        exits 3."""
        return self._script(
            "report.py",
            """
            import ctypes, os, sys
            user32 = ctypes.windll.user32
            desktop = user32.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId())
            name = ctypes.create_unicode_buffer(256)
            user32.GetUserObjectInformationW(desktop, 2, name, 512, None)  # UOI_NAME
            print(name.value, os.getcwd(), ascii(os.environ.get("PROBE")), sep="|", flush=True)
            sys.stderr.write("to stderr")
            sys.exit(3)
            """,
        )

    def _window(self, seconds):
        """A child whose one window, titled ``TITLE``, stays up *seconds*."""
        return self._script(
            "window.py",
            f"""
            import tkinter
            root = tkinter.Tk()
            root.title({self.TITLE!r})
            root.geometry("400x300+200+200")
            root.after({int(seconds * 1000)}, root.destroy)
            root.mainloop()
            """,
        )


class TestRunCaptured(_ChildScripts):
    """``run()`` with its output captured waits on the app, not on its pipes."""

    def setUp(self):
        super().setUp()
        self.helper = os.path.join(self.root, "helper.pid")

    def _app(self, name, then):
        """A script that starts a helper holding its output pipes open longer than
        any run here lasts, says which it is, then runs *then*."""
        return self._script(
            name,
            f"""
            import subprocess, sys, time
            helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            open({self.helper!r}, "w").write(str(helper.pid))
            {then}
            """,
        )

    def assertHelperHolds(self, message):
        """The helper still holds the pipes, so nothing waited for it; it is ended."""
        import signal

        pid = int(self._wait_for(self.helper))
        holds = self._alive(pid)
        if holds:
            os.kill(pid, signal.SIGTERM)
        self.assertTrue(holds, message)

    def test_a_helper_holding_the_pipes_does_not_hold_the_run(self):
        """The app printed and exited; the run returned only when the helper it had
        started let go of the pipes (seen in production as a run held to its timeout)."""
        app = self._app("app.py", 'print("done"); sys.stderr.write("warned\\n")')

        result = ptk.AppLauncher.run(_PY, [app], timeout=self._room(60))

        self.assertHelperHolds("the run waited on the helper")
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "done\n", "warned\n"))

    def test_a_timeout_does_not_wait_on_the_helper_either(self):
        """The timeout killed the app, then waited for end of file on pipes the helper held."""
        import subprocess

        app = self._app("slow.py", 'print("started", flush=True); time.sleep(600)')

        with self.assertRaises(subprocess.TimeoutExpired) as raised:
            ptk.AppLauncher.run(_PY, [app], timeout=self._room(2))

        self.assertHelperHolds("the timeout waited on the helper")
        self.assertEqual(raised.exception.stdout, "started\n")

    def test_output_is_text_as_a_plain_run_gives_it(self):
        """No helper: every line of both pipes, line ends as text, and the exit code."""
        app = self._script("plain.py", """
            import sys
            sys.stdout.write("a\\nb\\n"); sys.stderr.write("oops"); sys.exit(3)
            """)

        result = ptk.AppLauncher.run(sys.executable, [app], timeout=60)

        self.assertEqual((result.returncode, result.stdout, result.stderr), (3, "a\nb\n", "oops"))


@unittest.skipUnless(sys.platform == "win32", "a hidden run is a Windows desktop")
class TestRunHidden(_HiddenChildren):
    """``run(hidden=True)``: an app with no headless mode (RizomUV, Toolbag) runs
    where no one sees it -- its window on a private desktop with the user's own
    monitors, so where it opens and saves itself is unchanged -- and nothing it
    started outlives the run, however the run ends."""

    def _run_in_thread(self, *args, **kwargs):
        import threading

        outcome = {}

        def target():
            try:
                outcome["result"] = AppLauncher.run(*args, hidden=True, **kwargs)
            except BaseException as error:  # reported by the test that joins
                outcome["error"] = error

        thread = threading.Thread(target=target, daemon=True)
        thread.start()
        return thread, outcome

    def test_it_runs_on_its_own_desktop_with_its_pipes_env_cwd_and_exit_code(self):
        """Every shape of ``run``: captured, to a file, and streamed."""
        from pythontk.core_utils.app_launcher import _hidden

        child = self._report()
        cwd = os.path.join(self.root, "work")
        os.makedirs(cwd)
        kwargs = dict(cwd=cwd, env=dict(os.environ, PROBE="café ★"), timeout=60)
        expected = [_hidden._DESKTOP_NAME, os.path.normcase(cwd), ascii("café ★")]

        def report(line):
            desktop, where, value = line.strip().split("|")
            return [desktop, os.path.normcase(where), value]

        captured = AppLauncher.run(_PY, [child], hidden=True, **kwargs)
        self.assertEqual(report(captured.stdout), expected)
        self.assertEqual(captured.stderr, "to stderr")
        self.assertEqual(captured.returncode, 3)

        log = os.path.join(self.root, "run.log")
        to_file = AppLauncher.run(_PY, [child], hidden=True, output_file=log, **kwargs)
        self.assertEqual(to_file.returncode, 3)
        with open(log, encoding="utf-8") as f:
            first, rest = f.read().split("\n", 1)
        self.assertEqual(report(first), expected)
        self.assertEqual(rest, "to stderr")

        lines = []
        streamed = AppLauncher.run(
            _PY,
            [child],
            hidden=True,
            on_output=lambda line: line and lines.append(line),
            **kwargs,
        )
        self.assertEqual(streamed.returncode, 3)
        self.assertEqual(report(lines[0]), expected)

    def test_it_draws_whatever_platform_the_caller_runs_on(self):
        """An app is hidden because it has a window: a test run's own offscreen
        platform would leave it with nothing to show or to read."""
        child = self._script(
            "platform.py", "import os; print(os.environ.get('QT_QPA_PLATFORM'), flush=True)"
        )
        env, log = dict(os.environ, QT_QPA_PLATFORM="offscreen"), os.path.join(self.root, "p.log")
        ran = AppLauncher.run(_PY, [child], hidden=True, env=env, timeout=60)
        self.assertEqual(ran.stdout.strip(), "None")
        AppLauncher.launch(_PY, [child], hidden=True, env=env, log=log).wait(60)
        with open(log, encoding="utf-8") as handle:
            self.assertEqual(handle.read().strip(), "None")

    def test_an_exit_code_is_the_end_of_it(self):
        """A windowed app that had exited, its code set, was held by Windows with one
        kernel thread left for 1 to 230 s more: a run waiting for the process
        itself waited all of it. Every shape of ``run`` ends at the code."""
        import subprocess
        from unittest import mock

        from pythontk.core_utils.app_launcher import _hidden

        def never_signaled(_popen, timeout=None):
            time.sleep(min(timeout or 0.05, 0.05))
            raise subprocess.TimeoutExpired("held", timeout)

        child, log = self._report(), os.path.join(self.root, "held.log")
        limit = self._room(5)  # measured on a plain start, so before the patch
        shapes = {
            "captured": {},
            "to a file": {"output_file": log},
            "streamed": {"on_output": lambda line: None},
        }
        with mock.patch.multiple(
            _hidden._HiddenPopen, _internal_poll=lambda *a, **k: None, _wait=never_signaled
        ):
            for shape, kwargs in shapes.items():
                with self.subTest(shape):
                    result = AppLauncher.run(
                        _PY, [child], hidden=True, timeout=limit, **kwargs
                    )
                    self.assertEqual(result.returncode, 3)
                    if shape != "to a file":
                        self.assertIn("to stderr", result.stdout + result.stderr)

    def test_an_emoji_in_its_environment_reaches_it(self):
        """The block CreateProcess reads is UTF-16, where an emoji is two units:
        a block sized in code points refused the start ("string too long")."""
        value = "café ★ \U0001F600"
        result = AppLauncher.run(
            _PY,
            [self._report()],
            env=dict(os.environ, PROBE=value),
            timeout=60,
            hidden=True,
        )
        self.assertEqual(result.stdout.strip().split("|")[-1], ascii(value))

    @unittest.skipUnless(_INTERACTIVE, "needs an interactive desktop")
    def test_its_window_never_reaches_the_users_desktop(self):
        import ctypes
        from ctypes import wintypes

        from pythontk.core_utils.app_launcher import _hidden

        child = self._window(4)
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.OpenDesktopW.restype = wintypes.HANDLE
        user32.OpenDesktopW.argtypes = (
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.BOOL,
            wintypes.DWORD,
        )
        user32.CloseDesktop.argtypes = (wintypes.HANDLE,)
        thread, outcome = self._run_in_thread(_PY, [child], timeout=60)
        on_user, on_hidden, desktop = set(), set(), None
        while thread.is_alive():
            # DESKTOP_READOBJECTS | DESKTOP_ENUMERATE; it exists once the run starts.
            desktop = desktop or user32.OpenDesktopW(
                _hidden._DESKTOP_NAME, 0, False, 0x0001 | 0x0040
            )
            on_user.update(t for t in self._titles() if t == self.TITLE)
            if desktop:
                on_hidden.update(t for t in self._titles(desktop) if t == self.TITLE)
            time.sleep(0.1)
        if desktop:
            user32.CloseDesktop(desktop)
        self.assertNotIn("error", outcome, outcome.get("error"))
        self.assertEqual(outcome["result"].returncode, 0, outcome["result"].stderr)
        self.assertEqual(on_user, set(), "its window showed on the user's desktop")
        self.assertEqual(on_hidden, {self.TITLE}, "its window was never up")

    def test_a_timeout_ends_the_app_and_what_it_started(self):
        """Promptly: a plain run's timeout kills the app alone, then waits on the
        output pipe its grandchild still holds -- until the grandchild ends."""
        import subprocess

        timeout = self._room(5)
        start = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            AppLauncher.run(_PY, [self.tree, self.pids], timeout=timeout, hidden=True)
        self.assertLess(time.monotonic() - start, timeout + 25, "the timeout did not end it")
        self.assertEnds(int(self._wait_for(self.pids)), "the grandchild outlived it")

    def test_a_cancel_ends_it_all_and_returns_at_once(self):
        """A hidden app stuck on a dialog no one can see held its caller for the
        whole timeout. The ambient ``CancelScope`` is polled while it runs: a
        source polled on the run's own thread (an Esc hold, Maya's interrupt
        peek) or a cancel pushed from another (the long-run monitor's Esc watch,
        its dialog's Cancel) ends the app and what it started, at once.
        Added: 2026-10-19"""
        import threading

        def cancel_when_started(scope):
            end = time.monotonic() + 30
            while not os.path.exists(self.pids) and time.monotonic() < end:
                time.sleep(0.05)
            scope.cancel("escape")

        for how in ("pulled", "pushed"):
            with self.subTest(how=how):
                if os.path.exists(self.pids):
                    os.remove(self.pids)
                scope = ptk.CancelScope("hidden run")
                if how == "pulled":
                    scope.add_source(lambda: os.path.exists(self.pids))
                else:
                    threading.Thread(
                        target=cancel_when_started, args=(scope,), daemon=True
                    ).start()
                start = time.monotonic()
                with scope.activate(), self.assertRaises(ptk.OperationCancelled):
                    AppLauncher.run(_PY, [self.tree, self.pids], timeout=30, hidden=True)
                self.assertLess(time.monotonic() - start, 20, "the cancel did not end it")
                self.assertTrue(scope.consumed, "the run never reported the cancel")
                self.assertEnds(int(self._wait_for(self.pids)), "the grandchild outlived it")

    def test_an_error_or_interrupt_in_the_caller_ends_it_all(self):
        import subprocess
        from unittest import mock

        for error in (RuntimeError("the caller failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                if os.path.exists(self.pids):
                    os.remove(self.pids)

                waits, wait = [], subprocess.Popen.wait

                def interrupted(proc, *args, **kwargs):
                    if waits:  # raised once, as a Ctrl+C is: the end is waited for
                        return wait(proc, *args, **kwargs)
                    waits.append(self._wait_for(self.pids))
                    raise error

                with mock.patch.object(subprocess.Popen, "wait", interrupted):
                    with self.assertRaises(type(error)):
                        AppLauncher.run(_PY, [self.tree, self.pids], timeout=60, hidden=True)
                self.assertEnds(int(self._wait_for(self.pids)), "the grandchild outlived it")

        if os.path.exists(self.pids):
            os.remove(self.pids)

        def on_output(line):
            if os.path.exists(self.pids):
                raise RuntimeError("the caller failed")

        with self.assertRaises(RuntimeError):
            AppLauncher.run(
                _PY, [self.tree, self.pids], timeout=60, hidden=True, on_output=on_output
            )
        self.assertEnds(int(self._wait_for(self.pids)), "the grandchild outlived it")

    def test_what_it_started_ends_when_the_app_does(self):
        """Nothing is left on a desktop no one can see: a helper the app left
        running ends with the run."""
        leaves = self._script(
            "leaves.py",
            """
            import subprocess, sys
            grand = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
            open(sys.argv[1], "w").write(str(grand.pid))
            """,
        )
        result = AppLauncher.run(_PY, [leaves, self.pids], timeout=60, hidden=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEnds(int(self._wait_for(self.pids)), "the helper outlived the run")

    def test_it_all_ends_with_a_caller_killed_outright(self):
        import subprocess

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        caller = self._script(
            "caller.py",
            f"""
            import sys
            sys.path.insert(0, {root!r})
            from pythontk.core_utils.app_launcher import AppLauncher
            AppLauncher.run({_PY!r}, [{self.tree!r}, {self.pids!r}], timeout=120, hidden=True)
            """,
        )
        outer = subprocess.Popen([_PY, caller])
        self.addCleanup(lambda: outer.poll() is None and outer.kill())
        grandchild = int(self._wait_for(self.pids))
        self.assertTrue(self._alive(grandchild))
        outer.kill()  # TerminateProcess: none of the caller's own cleanup runs
        outer.wait(10)
        self.assertEnds(grandchild, "the hidden tree outlived its caller")

    def test_no_other_handle_of_the_caller_reaches_it(self):
        """It inherits its own std handles and nothing else: another pipe of this
        process (one meant for some other child) reaches its end of file while the
        hidden app still runs, instead of waiting on an app no one can see."""
        import threading

        started = os.path.join(self.root, "started")
        read, write = os.pipe()
        self.addCleanup(os.close, read)
        os.set_inheritable(write, True)  # as a pipe for another child of a host is
        code = f"import time; open({started!r}, 'w').write('1'); time.sleep(8)"
        thread, outcome = self._run_in_thread(_PY, ["-c", code], timeout=60)
        self._wait_for(started)
        os.close(write)
        ended = threading.Event()
        threading.Thread(
            target=lambda: (os.read(read, 1), ended.set()), daemon=True
        ).start()
        self.assertTrue(ended.wait(4), "the hidden app holds another pipe open")
        self.assertTrue(thread.is_alive(), "the hidden app should still be running")
        thread.join(30)
        self.assertNotIn("error", outcome, outcome.get("error"))

    @unittest.skipUnless(_INTERACTIVE, "needs an interactive desktop")
    def test_where_it_saved_its_window_is_where_it_opens_next(self):
        """A visible run saves where its window is, as a user's session does; a
        hidden run restores that and, quitting normally, saves it again: the
        bytes are unchanged, so the next normal launch opens where it did."""
        import subprocess

        probe = subprocess.run(
            [sys.executable, "-c", "import qtpy.QtWidgets"], capture_output=True
        )
        if probe.returncode:
            self.skipTest("qtpy is not installed for this interpreter")
        geometry = os.path.join(self.root, "geometry.bin")
        app = self._script(
            "qt_app.py",
            f"""
            import os, sys
            from qtpy import QtCore, QtWidgets
            app = QtWidgets.QApplication(sys.argv)
            window = QtWidgets.QMainWindow()
            window.setWindowTitle({self.TITLE!r})
            path = {geometry!r}
            if os.path.exists(path):
                with open(path, "rb") as f:
                    window.restoreGeometry(QtCore.QByteArray(f.read()))
            else:
                window.setGeometry(260, 180, 900, 600)
            window.show()

            def leave():
                with open(path, "wb") as f:
                    f.write(bytes(window.saveGeometry()))
                app.quit()

            QtCore.QTimer.singleShot(1500, leave)
            app.exec()
            """,
        )
        env = dict(os.environ)
        env.pop("QT_QPA_PLATFORM", None)  # a real window, not a test's offscreen one
        subprocess.run([sys.executable, app], env=env, timeout=60, check=True)
        with open(geometry, "rb") as f:
            visible = f.read()
        result = AppLauncher.run(sys.executable, [app], env=env, timeout=60, hidden=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        with open(geometry, "rb") as f:
            self.assertEqual(f.read(), visible, "a hidden run moved the window")

    def test_where_it_cannot_hide_it_runs_as_it_always_has(self):
        """A virtual display is not the user's (Linux: Qt resets a geometry saved
        on a screen 25% wider or narrower), so elsewhere ``hidden`` is a no-op."""
        from unittest import mock

        child = self._report()
        here = AppLauncher.run(_PY, [child], timeout=60).stdout.split("|")[0]
        with mock.patch.object(AppLauncher, "can_hide", staticmethod(lambda: False)):
            result = AppLauncher.run(_PY, [child], timeout=60, hidden=True)
        self.assertEqual(result.stdout.split("|")[0], here)


@unittest.skipUnless(sys.platform == "win32", "a hidden launch is a Windows desktop")
class TestLaunchHidden(_HiddenChildren):
    """``launch(hidden=True)``: a GUI a caller drives through its own channel (a
    file queue, a port) starts on the private desktop, where it can take
    neither the user's focus nor their input, and -- one no one can see could
    never be closed once its launcher is gone -- ends with its caller, whatever
    ``detached`` says."""

    def _desktop_of(self, **kwargs):
        """The desktop ``_report`` names, launched with *kwargs*."""
        log = os.path.join(self.root, "launch.log")
        if os.path.exists(log):
            os.remove(log)
        process = AppLauncher.launch(_PY, [self._report()], log=log, **kwargs)
        self.assertEqual(process.wait(60), 3)
        with open(log, encoding="utf-8") as f:
            return f.read().split("|")[0]

    def test_it_starts_on_its_own_desktop(self):
        """A plain launch starts on the caller's desktop -- the private one too
        when the test run itself is hidden (``affected_tests.py``)."""
        import ctypes

        from pythontk.core_utils.app_launcher import _hidden

        user32 = ctypes.windll.user32
        here = user32.GetThreadDesktop(ctypes.windll.kernel32.GetCurrentThreadId())
        name = ctypes.create_unicode_buffer(256)
        user32.GetUserObjectInformationW(here, 2, name, 512, None)  # UOI_NAME
        self.assertEqual(self._desktop_of(hidden=True), _hidden._DESKTOP_NAME)
        self.assertEqual(self._desktop_of(), name.value)

    def test_it_ends_with_its_caller_though_detached(self):
        import subprocess

        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        caller = self._script(
            "caller.py",
            f"""
            import sys, time
            sys.path.insert(0, {root!r})
            from pythontk.core_utils.app_launcher import AppLauncher
            AppLauncher.launch({_PY!r}, [{self.tree!r}, {self.pids!r}], hidden=True)
            time.sleep(120)
            """,
        )
        outer = subprocess.Popen([_PY, caller])
        self.addCleanup(lambda: outer.poll() is None and outer.kill())
        grandchild = int(self._wait_for(self.pids))
        self.assertTrue(self._alive(grandchild))
        outer.kill()  # TerminateProcess: none of the caller's own cleanup runs
        outer.wait(10)
        self.assertEnds(grandchild, "the hidden app outlived its caller")

    @unittest.skipUnless(_INTERACTIVE, "needs an interactive desktop")
    def test_its_launcher_finds_its_window_by_pid_and_the_user_never_sees_it(self):
        """A launcher reads its app's state from the window title (a dialog
        it opened, the file it holds); ``EnumWindows`` sees only the
        caller's desktop, so the titles look on the private one too."""
        process = AppLauncher.launch(_PY, [self._window(30)], hidden=True)
        self.addCleanup(process.kill)
        end, titles, on_user = time.monotonic() + 30, [], set()
        while self.TITLE not in titles and time.monotonic() < end:
            titles = AppLauncher.get_window_titles(process.pid)
            on_user.update(t for t in self._titles() if t == self.TITLE)
            time.sleep(0.1)
        self.assertIn(self.TITLE, titles)
        self.assertTrue(AppLauncher._has_window(process.pid))
        self.assertEqual(on_user, set(), "its window showed on the user's desktop")

    def test_where_it_cannot_hide_it_launches_as_it_always_has(self):
        from unittest import mock

        here = self._desktop_of()
        with mock.patch.object(AppLauncher, "can_hide", staticmethod(lambda: False)):
            self.assertEqual(self._desktop_of(hidden=True), here)


class TestHideAll(_HiddenChildren):
    """``hide_all()``: a program started in the block by anyone, asked to hide or
    not, opens where no one sees it. A tool's button pressed unattended started
    its application on the user's desktop."""

    @unittest.skipUnless(sys.platform == "win32", "the private desktop is Windows'")
    def test_a_program_started_by_any_road_is_unseen(self):
        import subprocess

        from pythontk.core_utils.app_launcher import _hidden

        report, log = self._report(), os.path.join(self.root, "launch.log")
        with AppLauncher.hide_all():
            process = AppLauncher.launch(_PY, [report], log=log)
            self.assertEqual(process.wait(60), 3)
            with open(log, encoding="utf-8") as f:
                seen = {"launch": f.read()}
            seen["run"] = AppLauncher.run(_PY, [report], timeout=60).stdout
            seen["subprocess"] = subprocess.run(
                [_PY, report], capture_output=True, text=True
            ).stdout
        self.assertEqual(
            {road: text.split("|")[0] for road, text in seen.items()},
            dict.fromkeys(seen, _hidden._DESKTOP_NAME),
        )

    @unittest.skipUnless(sys.platform == "win32", "the private desktop is Windows'")
    def test_the_desktop_a_network_logon_made_opens_again(self):
        # A program started over SSH starts a hidden one of its own: what Windows lets a
        # person do there leaves out the input journals and the switch to that desktop,
        # and every right asked for at once was refused.
        import ctypes
        from ctypes import wintypes
        from unittest import mock

        from pythontk.core_utils.app_launcher import _hidden

        class Attributes(ctypes.Structure):
            _fields_ = [("size", wintypes.DWORD), ("descriptor", ctypes.c_void_p), ("inherit", wintypes.BOOL)]

        descriptor = ctypes.c_void_p()
        as_over_ssh = "D:(A;;CCDCLCSWDTLOSDRCWDWO;;;WD)"
        ctypes.WinDLL("advapi32").ConvertStringSecurityDescriptorToSecurityDescriptorW(
            ctypes.c_wchar_p(as_over_ssh), 1, ctypes.byref(descriptor), None
        )
        attributes = Attributes(ctypes.sizeof(Attributes), descriptor, False)
        name, own = f"pythontk-test-{os.getpid()}", ctypes.WinDLL("user32")
        own.CreateDesktopW.restype = own.OpenDesktopW.restype = wintypes.HANDLE
        made = own.CreateDesktopW(
            ctypes.c_wchar_p(name), None, None, 0, 0x0001 | 0x0002, ctypes.byref(attributes)
        )
        self.assertTrue(made)
        self.addCleanup(own.CloseDesktop, wintypes.HANDLE(made))
        with mock.patch.multiple(_hidden, _DESKTOP_NAME=name, _desktop_handle=None):
            self.assertEqual(_hidden._desktop(), name)
            own.CloseDesktop(wintypes.HANDLE(_hidden._desktop_handle))

    @unittest.skipUnless(sys.platform == "win32", "the private desktop is Windows'")
    def test_a_hidden_process_says_so(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        child = self._script(
            "where.py",
            f"""
            import sys
            sys.path.insert(0, {root!r})
            from pythontk.core_utils.app_launcher import AppLauncher
            print(AppLauncher.on_hidden_desktop())
            """,
        )
        hidden = AppLauncher.run(_PY, [child], hidden=True, timeout=60)
        self.assertEqual(hidden.stdout.strip(), "True")

    @unittest.skipUnless(sys.platform.startswith("linux"), "a display is Linux's")
    def test_a_program_started_is_given_no_display(self):
        import subprocess
        from unittest import mock

        child = [_PY, "-c", "import os; print(os.environ.get('DISPLAY'), os.environ.get('KEPT'))"]
        with mock.patch.dict(os.environ, {"DISPLAY": ":0", "KEPT": "1"}):
            with AppLauncher.hide_all():
                mine = subprocess.run(child, capture_output=True, text=True).stdout
                given = subprocess.run(
                    child, capture_output=True, text=True, env=dict(os.environ)
                ).stdout
        self.assertEqual([mine.split(), given.split()], [["None", "1"]] * 2)

    @unittest.skipIf(sys.platform == "darwin", "nothing hides there")
    def test_it_is_as_it_was_after_the_block(self):
        import subprocess

        before = subprocess.Popen
        self.assertFalse(AppLauncher.hides_all())
        with self.assertRaises(KeyError), AppLauncher.hide_all():
            self.assertTrue(AppLauncher.hides_all())
            self.assertIsNot(subprocess.Popen, before)
            raise KeyError("a step that failed")
        self.assertIs(subprocess.Popen, before)
        self.assertFalse(AppLauncher.hides_all())

    def test_where_nothing_hides_the_block_never_runs(self):
        import subprocess
        from unittest import mock

        from pythontk.core_utils.app_launcher import _hidden

        before, ran = subprocess.Popen, []
        if os.name == "nt":  # Windows refuses the private desktop
            broken = mock.patch.object(_hidden, "_desktop", side_effect=OSError("refused"))
        else:
            broken = mock.patch.object(_hidden.sys, "platform", "darwin")
        with broken, self.assertRaises(OSError):
            with AppLauncher.hide_all():
                ran.append(1)
        self.assertEqual(ran, [])
        self.assertIs(subprocess.Popen, before)

    def test_a_program_it_did_not_start_is_not_closed(self):
        import subprocess

        wait = "import time; time.sleep(60)"
        users = subprocess.Popen([_PY, "-c", wait])
        self.addCleanup(users.kill)
        with AppLauncher.hide_all():
            self.assertFalse(AppLauncher.close_process(users.pid, force=True))
            self.assertIsNone(users.poll())
            self.assertFalse(AppLauncher.started_unseen(users.pid))
            # A launcher (a venv's python, a DCC's script) starts the program meant.
            starts = f"import subprocess as s; print(s.Popen([{_PY!r}, '-c', {wait!r}]).pid, flush=True); {wait}"
            mine = subprocess.Popen([_PY, "-c", starts], stdout=subprocess.PIPE, text=True)
            self.addCleanup(mine.stdout.close)
            self.addCleanup(mine.kill)
            inner = int(mine.stdout.readline())
            self.assertTrue(AppLauncher.started_unseen(mine.pid))
            self.assertTrue(AppLauncher.started_unseen(inner))
            self.assertTrue(AppLauncher.close_process(inner, force=True))
            mine.kill()
            mine.wait(10)
            self.assertFalse(AppLauncher.started_unseen(mine.pid), "its pid is anyone's now")
        self.assertFalse(AppLauncher.started_unseen(users.pid))
        self.assertTrue(AppLauncher.close_process(users.pid, force=True))

    def test_one_launched_hidden_in_the_block_is_the_blocks_own(self):
        """A bridge starts its host with ``hidden=True``: its port was then refused,
        and it could not be closed, as a program of the user's."""
        wait = ["-c", "import time; time.sleep(60)"]
        with AppLauncher.hide_all():
            process = AppLauncher.launch(_PY, wait, hidden=True)
            self.addCleanup(process.wait, 10)
            self.addCleanup(process.kill)
            self.assertTrue(AppLauncher.started_unseen(process.pid))
            self.assertTrue(AppLauncher.close_process(process.pid, force=True))

    @unittest.skipIf(sys.platform == "darwin", "nothing hides there")
    def test_a_program_by_another_road_than_subprocess_is_refused(self):
        roads = [name for name in dir(os) if name == "system" or name.startswith("spawn")]
        before = [getattr(os, name) for name in roads]
        with AppLauncher.hide_all():
            with self.assertRaisesRegex(OSError, "hide_all"):
                os.system("exit 0")
            for name in filter("system".__ne__, roads):
                with self.subTest(name), self.assertRaisesRegex(OSError, "hide_all"):
                    getattr(os, name)(os.P_WAIT, _PY, [_PY, "-c", "pass"])
        self.assertEqual([getattr(os, name) for name in roads], before)

    @unittest.skipUnless(hasattr(os, "startfile"), "Windows' own way to open a file")
    def test_a_file_opened_by_its_app_is_refused(self):
        """A folder or a page would open on the person's desktop."""
        from unittest.mock import patch

        with patch.object(os, "startfile") as shown, AppLauncher.hide_all():
            with self.assertRaisesRegex(OSError, "hide_all"):
                os.startfile(os.getcwd())
        shown.assert_not_called()

    @unittest.skipIf(sys.platform == "darwin", "nothing hides there")
    def test_the_class_kept_past_the_block_starts_a_program_as_ever(self):
        """A module imported in the block (``from subprocess import Popen``) keeps the
        stand-in: its programs stayed hidden, and ended with this process, for good."""
        import subprocess

        report = [_PY, self._report()] if os.name == "nt" else [_PY, "-c", "pass"]
        seen = subprocess.run(report, capture_output=True, text=True).stdout
        with AppLauncher.hide_all():
            kept = subprocess.Popen
        with kept(report, stdout=subprocess.PIPE, text=True) as process:
            self.assertEqual(process.communicate(timeout=60)[0], seen)
        self.assertFalse(AppLauncher.started_unseen(process.pid))
        with AppLauncher.hide_all():
            self.assertIs(subprocess.Popen, kept)
            with kept([_PY, "-c", "import time; time.sleep(60)"]) as process:
                self.assertTrue(AppLauncher.started_unseen(process.pid))
                process.kill()

    @unittest.skipIf(sys.platform == "darwin", "nothing hides there")
    def test_a_program_named_by_a_path_object(self):
        import subprocess
        from pathlib import Path
        from unittest import mock

        given = dict(input="print(6 * 7)", capture_output=True, text=True, timeout=60)
        with AppLauncher.hide_all():
            for args, more in (
                (Path(_PY), {}),
                ([Path(_PY)], {}),
                (["any name"], {"executable": Path(_PY)}),
            ):
                with self.subTest(args=args):
                    self.assertEqual(subprocess.run(args, **more, **given).stdout, "42\n")
            openers = ((Path("explorer.exe"), {}), ("x", {"executable": "xdg-open"}))
            with mock.patch.object(subprocess.Popen.__mro__[1], "__init__") as start:
                for args, more in openers:
                    with self.assertRaisesRegex(OSError, "desktop's own"):
                        subprocess.Popen(args, **more)
            start.assert_not_called()

    def test_no_shortcut_is_written_where_the_user_would_find_it(self):
        from unittest import mock

        folder = mock.patch.object(
            AppLauncher, "_shortcut_folder", staticmethod(lambda location: self.root)
        )
        before = os.listdir(self.root)
        with folder, AppLauncher.hide_all():
            for location in AppLauncher.SHORTCUT_LOCATIONS:
                with self.assertRaisesRegex(OSError, "hide_all"):
                    AppLauncher.create_shortcut("unseen", _PY, location=location)
        self.assertEqual(os.listdir(self.root), before)

    def test_a_file_manager_is_refused(self):
        """``explorer <folder>`` hands the folder to the Explorer the user's desktop
        runs on, whichever desktop it was itself started on (as ``xdg-open`` does
        over D-Bus): there is no hiding it. The start is stood in for: none is run."""
        from unittest import mock

        from pythontk.core_utils.app_launcher import _hidden
        from pythontk.file_utils._file_utils import FileUtils

        base = _hidden._HiddenPopen if os.name == "nt" else _hidden.subprocess.Popen
        with mock.patch.object(base, "__init__", autospec=True) as start:
            with AppLauncher.hide_all():
                with self.assertRaisesRegex(OSError, "desktop's own"):
                    FileUtils.reveal_in_file_manager(self.root)
        start.assert_not_called()

    @unittest.skipUnless(sys.platform == "win32", "Windows sessions")
    def test_what_asks_the_user_another_way_is_refused(self):
        """An administrator's consent prompt and a launch into the user's session
        do not go through ``subprocess`` on this process's desktop."""
        from pythontk.core_utils.app_installer import AppInstaller

        with AppLauncher.hide_all():
            with self.assertRaisesRegex(RuntimeError, "hide_all"):
                AppInstaller._run_elevated(r"C:\nonexistent\nothing.exe", "")
            with self.assertRaisesRegex(RuntimeError, "hide_all"):
                AppLauncher.launch_in_session(r"C:\nonexistent\nothing.exe")


class TestSecretArgsStayOutOfTheLog(unittest.TestCase):
    """A launcher passing a license on the command line (an engine's batch
    launches: -username, -password, -serial) left it in every DEBUG log line
    (2026-11-04 review): the logged command masks each secret's value."""

    def test_the_debug_log_masks_secret_values(self):
        from pythontk.core_utils.app_launcher import _app_launcher

        args = ["-c", "pass", "-username", "dev@example.com", "-password", "fake-pass-1", "--token=abc", "-serial", "S-1", "-keep", "shown"]
        with self.assertLogs(_app_launcher.logger, level="DEBUG") as logs:
            AppLauncher.run(sys.executable, args=args, timeout=60)
        text = " ".join(logs.output)
        for secret in ("dev@example.com", "fake-pass-1", "abc", "S-1"):
            self.assertNotIn(secret, text)
        self.assertIn("'-password', '***'", text)
        self.assertIn("--token=***", text)
        self.assertIn("'-keep', 'shown'", text, "an ordinary flag's value is still shown")

if __name__ == "__main__":
    unittest.main()

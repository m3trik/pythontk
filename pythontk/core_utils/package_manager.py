# !/usr/bin/python
# coding=utf-8
import os
import sys
import re
import json
import shutil
import subprocess
import threading
from importlib.metadata import PathDistribution
from pathlib import Path
from typing import List, Optional, Union
from pythontk.core_utils import help_mixin


class _PackageManagerHelperMixin:
    """A mixin class to provide package management capabilities using pip.

    This mixin class offers methods to interact with the Python Package Index (PyPI)
    using pip. It allows for the installation, uninstallation, listing, and updating
    of Python packages, as well as retrieving package details and versions.

    Methods:
        install: Install a specified Python package.
        uninstall: Uninstall a specified Python package.
        list_packages: Installed packages as a ``{name: version}`` dict.
        package_details: Retrieve detailed information about a specified package.
        update: Update a specified Python package to the latest version.
        package_version: Get the installed version of a specified package.
        latest_version: Index version for one package.
        latest_versions: Index versions for several, concurrently (failures -> None).
        list_outdated_packages: List all outdated Python packages in the environment.
        is_outdated: Check if a specified package is outdated.

    The class is intended to be used as a mixin, providing package management functionalities
    to other classes that deal with Python environments and package management.
    """

    def install(self, package_name):
        """Install a package.

        Example:
            pkg_mgr.install("numpy")
        """
        self.pip(f"install {package_name}")

    def uninstall(self, package_name):
        """Uninstall a package.

        Example:
            pkg_mgr.uninstall("numpy")
        """
        self.pip(f"uninstall {package_name} -y")

    def list_packages(self):
        """List installed packages as a ``{name: version}`` dict.

        Example:
            installed_packages = pkg_mgr.list_packages()
        """
        raw = self.pip("list --format=json", output_as_string=True)
        # pip prints the JSON array as a single stdout line; a successful run can
        # still emit stderr noise (self-check notices, proxy chatter) that lands
        # around it. Parse per line so surrounding noise — even bracketed noise a
        # filter pattern didn't anticipate — is structurally ignored.
        for line in raw.splitlines():
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                try:
                    packages = json.loads(line)
                except json.JSONDecodeError:
                    continue
                return {pkg["name"]: pkg["version"] for pkg in packages}
        # An empty environment prints "[]", which the loop above parses to {}.
        # Reaching here means pip produced NO JSON array at all — a failure.
        # Returning {} would report "nothing is installed", which reads as a
        # valid answer and would have the ecosystem updater offer to reinstall
        # every package.
        raise RuntimeError(f"Could not parse 'pip list' output: {raw[:200]!r}")

    def package_details(self, package_name):
        """Show details of a specific package.

        Example:
            details = pkg_mgr.package_details("numpy")
        """
        return self.pip(f"show {package_name}")

    def update(self, package_name):
        """Update a package to the latest version.

        Example:
            pkg_mgr.update("numpy")
        """
        self.pip(f"install --upgrade {package_name}")

    def installed_version(self, package_name):
        """Get the installed version of a package."""
        package_info = self.package_details(package_name)
        return package_info.get("version", "Not installed")

    # Seconds to wait on the package index. Without it urlopen blocks on the OS
    # default (effectively forever): this is called from a DCC's UI thread, once
    # per ecosystem package, so an unreachable or throttled index would hang
    # Maya/Blender instead of reporting a failed check.
    INDEX_TIMEOUT = 10

    def latest_version(self, package_name, timeout=None):
        """Get the latest version of a package from PyPI using the standard library.

        Parameters:
            package_name (str): Distribution name to query.
            timeout (float, optional): Seconds to wait. Defaults to
                :attr:`INDEX_TIMEOUT`.
        """
        import json
        import urllib.request
        from urllib.request import Request
        from urllib.error import URLError, HTTPError

        url = f"https://pypi.org/pypi/{package_name}/json"
        request = Request(url)

        from pythontk.net_utils._net_utils import NetUtils

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.INDEX_TIMEOUT if timeout is None else timeout,
                # The trust a browser has: a stale OS store fails otherwise.
                context=NetUtils.tls_context(),
            ) as response:
                data = json.loads(response.read().decode())
                return data["info"]["version"]  # Return the latest version
        except HTTPError as e:
            raise RuntimeError(
                f"HTTP error occurred while fetching the latest version of {package_name}: {e.code} {e.reason}"
            )
        except URLError as e:
            raise RuntimeError(
                f"URL error occurred while fetching the latest version of {package_name}: {e.reason}"
            )
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"Failed to parse JSON response for {package_name}: {e.msg}"
            )

    def latest_versions(self, package_names, timeout=None):
        """Latest index version for several packages at once.

        Each lookup is an independent HTTPS round trip, so they are issued
        concurrently: run in sequence they multiply :attr:`INDEX_TIMEOUT` by the
        package count, and this is called from a DCC's UI thread.

        A lookup that fails maps to ``None`` rather than propagating — one
        unreachable package must not discard the answers that did arrive.
        Callers must treat ``None`` as *unknown*, never as "outdated" (a
        ``installed != latest`` comparison would otherwise read a failed lookup
        as an available update).

        Parameters:
            package_names (iterable): Distribution names to query.
            timeout (float, optional): Per-request seconds; see
                :meth:`latest_version`.

        Returns:
            dict: ``{name: version_or_None}``.

        Example:
            pkg_mgr.latest_versions(["pythontk", "uitk"])
        """
        from concurrent.futures import ThreadPoolExecutor

        names = list(package_names)
        if not names:
            return {}

        def _one(name):
            try:
                return self.latest_version(name, timeout=timeout)
            except Exception:
                return None

        with ThreadPoolExecutor(max_workers=min(8, len(names))) as pool:
            return dict(zip(names, pool.map(_one, names)))

    def list_outdated_packages(self):
        """List all outdated packages.

        Example:
            outdated_packages = pkg_mgr.list_outdated_packages()
        """
        outdated_packages = self.pip("list --outdated --format=json")
        if isinstance(outdated_packages, str):
            try:
                return json.loads(outdated_packages)
            except json.JSONDecodeError:
                raise ValueError("Failed to decode JSON from outdated packages list")
        elif isinstance(outdated_packages, dict):
            # If the output is already a dictionary, return it as is or extract the relevant data
            return outdated_packages
        else:
            raise TypeError("Unexpected data type for outdated packages list")

    def is_outdated(self, package_name: str) -> bool:
        """Efficiently check if a specific package is outdated."""
        return self.installed_version(package_name) != self.latest_version(package_name)


class _PkgVersionCheck:
    """A class to check package versions and detect available updates.

    This class provides functionality to check if a package is up-to-date by comparing
    the installed version against the latest version available on PyPI.

    Attributes:
        _package_name: The name of the package to check.
        _python_path: Path to the Python interpreter to use for checking.
        _installed_ver: Cached installed version of the package.
        _latest_ver: Cached latest version of the package from PyPI.
    """

    _package_name: str = None
    _python_path: str = None
    _installed_ver: str = ""
    _latest_ver: str = ""
    _version_check_thread: Optional[threading.Thread] = None

    def __init__(self, package_name=None, python_path=None):
        """Initialize the _PkgVersionCheck.

        Parameters:
            package_name (str, optional): The name of the package to check.
            python_path (str, optional): Path to the Python interpreter to use.
                Defaults to the current Python interpreter.
        """
        if package_name:
            self._package_name = package_name
        if python_path:
            self._python_path = python_path
        else:
            self._python_path = sys.executable

    def start_version_check(
        self, package_name=None, python_path=None
    ) -> threading.Thread:
        """Start a version check in a background thread.

        The thread is returned and kept on the instance, so a host can ask
        whether it is still running (:attr:`version_check_running`) and await it
        at shutdown (:meth:`wait_for_version_check`). A check already in flight
        is reused rather than duplicated.

        Parameters:
            package_name (str, optional): The name of the package to check.
                If not provided, uses the value set in __init__ or the class default.
            python_path (str, optional): Path to the Python interpreter to use.
                If not provided, uses the value set in __init__ or the class default.

        Returns:
            threading.Thread: The running check -- a new one, or the live one
            when a check was already in flight.
        """
        if package_name:
            self._package_name = package_name
        if python_path:
            self._python_path = python_path

        # Make sure we have a package name
        if not self._package_name:
            raise ValueError("Package name must be provided")

        # A check already in flight is not duplicated. check_version is a pip
        # subprocess against another interpreter plus a PyPI round trip, and
        # the live caller (tentacle's HudSlots) starts one from a Qt slot
        # CONSTRUCTOR -- so every construction of that panel used to launch
        # another, with no handle able to observe or await any of them.
        thread = self._version_check_thread
        if thread is not None and thread.is_alive():
            return thread

        thread = threading.Thread(
            target=self.check_version,
            name=f"ptk-version-check-{self._package_name}",
            daemon=True,
        )
        self._version_check_thread = thread
        thread.start()
        return thread

    @property
    def version_check_running(self) -> bool:
        """Whether a background version check is currently in flight."""
        thread = self._version_check_thread
        return bool(thread is not None and thread.is_alive())

    def wait_for_version_check(self, timeout: Optional[float] = None) -> bool:
        """Wait for the background version check to finish.

        Daemon threads are killed mid-flight at interpreter exit, which is fine
        for a poll but leaves a host with no way to shut down tidily.

        Parameters:
            timeout: Seconds to wait; ``None`` waits indefinitely.

        Returns:
            bool: True if no check is in flight -- including when none was ever
            started. False means the timeout lapsed first.
        """
        thread = self._version_check_thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    @property
    def new_version_available(self) -> bool:
        """Check if a new version of the package is available.

        Returns:
            bool: True if a newer version is available, False otherwise.
        """
        try:
            return (
                self.installed_ver != self.latest_ver
                and self.installed_ver
                and self.latest_ver
            )
        except AttributeError:
            return False

    @property
    def installed_ver(self) -> str:
        """Get the installed version of the package.

        Returns:
            str: The installed version, or an empty string if not cached.
        """
        return getattr(self, "_installed_ver", "")

    @property
    def latest_ver(self) -> str:
        """Get the latest version of the package from PyPI.

        Returns:
            str: The latest version, or an empty string if not cached.
        """
        return getattr(self, "_latest_ver", "")

    def check_version(self, package_name=None, python_path=None) -> None:
        """Check the installed and latest versions of the package.

        This method updates the _installed_ver and _latest_ver attributes.
        Network errors are handled silently to prevent blocking the application.

        Parameters:
            package_name (str, optional): The name of the package to check.
                If not provided, uses the value set in __init__ or the class default.
            python_path (str, optional): Path to the Python interpreter to use.
                If not provided, uses the value set in __init__ or the class default.
        """
        if package_name:
            self._package_name = package_name
        if python_path:
            self._python_path = python_path

        # Make sure we have a package name
        if not self._package_name:
            raise ValueError("Package name must be provided")

        # Create a package manager for the specified Python interpreter
        pkg_mgr = PackageManager(python_path=self._python_path)

        try:
            # Get the installed and latest versions
            self._installed_ver = pkg_mgr.installed_version(self._package_name)
            self._latest_ver = pkg_mgr.latest_version(self._package_name)
        except RuntimeError:
            # Silently handle network errors - version check will be skipped
            # The installed version is still retrieved, but latest version remains empty
            self._latest_ver = ""
            pass


class _PkgVersionUtils:
    """Utilities for managing package version information in files.

    This class provides static methods for updating version numbers in source files
    and managing package version specifications in requirements files.
    """

    @staticmethod
    def update_version(
        filepath: str,
        change: str = "increment",
        version_part: str = "patch",
        max_version_parts: tuple = (99, 99),
        version_regex: str = r"__version__\s*=\s*['\"](\d+)\.(\d+)\.(\d+)['\"]",
    ) -> str:
        """Update the version number in a text file.

        This function updates the version number in a text file depending on its state.
        The version number is represented as a string in the format 'x.y.z', where x, y,
        and z are integers and it matches the provided regex pattern.

        Args:
            filepath: The path to the text file containing the version number.
            change: The type of change, either 'increment' or 'decrement'. Defaults to 'increment'.
            version_part: The part of the version to update ('major', 'minor', or 'patch').
            max_version_parts: Maximum values for the minor and patch version parts.
            version_regex: Regex pattern for finding the version string.

        Returns:
            str: The new version number or empty string if not found.
        """
        import re
        from pythontk.file_utils._file_utils import FileUtils

        lines = FileUtils.get_file_contents(filepath, as_list=True)
        if lines is None:
            # get_file_contents returns None on a read failure (it swallows the
            # OSError and prints the traceback). Unreadable means there is no
            # version to report, which is the "" this function documents --
            # without the guard the None reached enumerate as a TypeError.
            return ""

        version_pattern = re.compile(version_regex)
        max_minor, max_patch = max_version_parts

        version = ""
        for i, line in enumerate(lines):
            match = version_pattern.search(line)
            if match:
                major, minor, patch = map(int, match.groups())

                if version_part == "patch":
                    if change == "increment":
                        patch = (patch + 1) % (max_patch + 1)
                        if patch == 0:
                            minor = (minor + 1) % (max_minor + 1)
                            major += minor == 0
                    elif change == "decrement":
                        if patch == 0:
                            patch = max_patch
                            minor = (
                                (minor - 1) % (max_minor + 1)
                                if minor > 0
                                else max_minor
                            )
                            major -= minor == max_minor
                        else:
                            patch -= 1
                    else:
                        raise ValueError(
                            "Invalid change parameter. Use either 'increment' or 'decrement'."
                        )
                elif version_part == "minor":
                    if change == "increment":
                        minor = (minor + 1) % (max_minor + 1)
                        major += minor == 0
                    elif change == "decrement":
                        minor = (minor - 1) % (max_minor + 1)
                    else:
                        raise ValueError(
                            "Invalid change parameter. Use either 'increment' or 'decrement'."
                        )
                elif version_part == "major":
                    if change == "increment":
                        major += 1
                    elif change == "decrement":
                        major = max(0, major - 1)
                    else:
                        raise ValueError(
                            "Invalid change parameter. Use either 'increment' or 'decrement'."
                        )
                else:
                    raise ValueError(
                        "Invalid version_part parameter. Use either 'major', 'minor', or 'patch'."
                    )

                version = f"{major}.{minor}.{patch}"

                # Preserve the original format of the line
                new_line = re.sub(
                    version_regex,
                    lambda m: m.group(0).replace(
                        m.group(1) + "." + m.group(2) + "." + m.group(3), version
                    ),
                    line,
                )
                lines[i] = new_line
                break

        FileUtils.write_to_file(filepath, lines)
        if not version:
            print(f"Error: No version found in {filepath}")
        return version

    @staticmethod
    def update_requirements(file_path=None, inc=None, exc=None) -> list:
        """Update the requirements.txt file with current versions of packages.

        Args:
            file_path: Path to the requirements.txt file. Defaults to the caller's directory.
                      If a relative path is given, it's relative to the caller's directory.
            inc: Patterns or objects to include in the update.
            exc: Patterns or objects to exclude from the update.

        Returns:
            list: Updated requirements with their versions.
                 Example: ['package1==1.0.0', 'package2==2.3.4']
        """
        import inspect
        from importlib import metadata
        from pythontk.iter_utils._iter_utils import IterUtils

        # Determine the caller's directory
        caller_frame = inspect.stack()[1]
        caller_path = caller_frame.filename
        caller_dir = os.path.dirname(caller_path)

        if file_path is None:
            file_path = os.path.join(caller_dir, "requirements.txt")
        else:
            file_path = os.path.abspath(os.path.join(caller_dir, file_path))

        try:
            with open(file_path, "r") as file:
                lines = file.readlines()

            updated_lines = []
            for line in lines:
                if line.strip() and not line.startswith("#"):
                    package_name = line.strip().split("==")[0]
                    if package_name in IterUtils.filter_list([package_name], inc, exc):
                        try:
                            version = metadata.version(package_name)
                            updated_lines.append(f"{package_name}=={version}\n")
                        except Exception as e:
                            # Keep the line. The file is written back from
                            # updated_lines, so skipping the append here
                            # DELETED the requirement -- one uninstalled
                            # package silently dropped a dependency.
                            print(f"Error updating version for {package_name}: {e}")
                            updated_lines.append(line)
                    else:
                        updated_lines.append(line)
                else:
                    updated_lines.append(line)

            with open(file_path, "w") as file:
                file.writelines(updated_lines)

        except FileNotFoundError:
            print(f"File not found: {file_path}")

        return [
            line.strip()
            for line in updated_lines
            if line.strip() and not line.startswith("#")
        ]


class PackageManager(
    _PkgVersionCheck, _PkgVersionUtils, _PackageManagerHelperMixin, help_mixin.HelpMixin
):
    """A class that encapsulates package management functionalities using pip.

    This class combines the capabilities of _PackageManagerHelperMixin and HelpMixin to
    offer an integrated environment for managing Python packages and accessing help
    documentation for different methods. It provides an interface to execute pip commands
    and parse their output, along with handling Python environment-specific information.

    Methods:
        pip: Execute a pip command and handle its output.
        _get_startupinfo: Prepare startup information for subprocesses on Windows.
        _parse_command: Convert a pip command string into a list format.
        _process_output: Process and format the output from pip commands.
        _is_informational_message: Check if a stderr message is informational.
        _convert_output: Convert command output into a structured format.
        _is_list_format: Determine if the output is in a list format.
        _parse_list_format: Parse list format output into a dictionary.
        _is_key_value_format: Determine if the output is in key-value pair format.
        _parse_key_value_format: Parse key-value pair output into a dictionary.

    The PackageManager class serves as a comprehensive tool for package management in Python,
    supporting a range of pip functionalities and enhancing user experience with formatted
    help messages and command outputs.
    """

    def __init__(self, python_path=sys.executable):
        self.python_path = python_path

    @staticmethod
    def editable_packages() -> List[str]:
        """The top-level packages of each distribution installed editable for
        the running interpreter: the code being worked on here, read from the
        install metadata (PEP 610's ``direct_url.json``); nothing is imported.

        Returns:
            Each public top-level package once (from ``top_level.txt``, else
            the distribution's name as an import spells it), in install order;
            a name that is no package here (a single module, a distribution
            that imports by another name) is left out.
        """
        import importlib.util
        from importlib.metadata import distributions

        def is_package(name: str) -> bool:
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError):
                return False
            return bool(spec is not None and spec.submodule_search_locations)

        found: List[str] = []
        for dist in distributions():
            try:
                url = json.loads(dist.read_text("direct_url.json") or "{}")
            except ValueError:
                continue
            info = url.get("dir_info") if isinstance(url, dict) else None
            if not isinstance(info, dict) or not info.get("editable"):
                continue
            names = (dist.read_text("top_level.txt") or "").split()
            if not names:
                try:
                    name = dist.metadata["Name"]
                except (KeyError, TypeError, AttributeError):
                    name = None
                names = [re.sub(r"[-.]+", "_", name).lower()] if name else []
            found += [
                n
                for n in names
                if not n.startswith("_") and n not in found and is_package(n)
            ]
        return found

    @staticmethod
    def entry_points(group: str) -> list:
        """The entry points installed distributions declare in *group*, for the
        running interpreter, read from their metadata: nothing is imported.

        One reader across importlib versions -- 3.10+'s ``entry_points(group=)``
        selector and 3.8/3.9's ``entry_points()`` mapping -- so a plugin group
        needs no shim of its own.

        Parameters:
            group: The entry-point group (``"m3trik.scene_records"``).

        Returns:
            ``importlib.metadata.EntryPoint`` objects; ``[]`` when none declare it.
        """
        try:
            from importlib.metadata import entry_points
        except ImportError:  # pragma: no cover - present on every 3.8+ runtime
            return []
        try:
            return list(entry_points(group=group))
        except TypeError:  # pragma: no cover - 3.8/3.9 selector signature
            return list(entry_points().get(group, []))

    @staticmethod
    def metadata_version(name: str) -> Optional[str]:
        """The version of distribution *name* installed for the RUNNING
        interpreter, read from its metadata.

        The cheap reader a version range is checked against: no subprocess,
        where :meth:`installed_version` runs ``pip show`` against
        :attr:`python_path`. For another interpreter, ask it directly.

        Parameters:
            name: The distribution name (``"extapps"``); PEP 503 spellings match.

        Returns:
            The version string, or None when *name* is not installed -- a source
            checkout on the path has no metadata.
        """
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version(name)
        except PackageNotFoundError:
            return None
        except Exception:  # noqa: BLE001 -- unreadable metadata names no version
            return None

    def _get_startupinfo(self):
        """Prepare startup information for subprocess on Windows."""
        from pythontk.core_utils.execution_monitor._execution_monitor import (
            ExecutionMonitor,
        )

        return ExecutionMonitor._hidden_startupinfo()

    def pip(self, command, output_as_string=False):
        """Execute a pip command and return the output."""
        result = self._run_pip(self._parse_command(command))
        return self._process_output(result.stdout, result.stderr, output_as_string)

    def install_targeted(self, specs, target_dir, upgrade=False) -> List[str]:
        """Resolver-aware install into a directory an embedded host imports from.

        For interpreters embedded in a host app (Blender's bundled python, mayapy)
        whose preferred landing zone is a plain directory on the host's ``sys.path``
        rather than site-packages. A naive ``pip install --target`` is the trap this
        exists to avoid: ``--target`` plans a COMPLETE standalone closure, ignoring
        what the interpreter already ships, so it happily installs e.g. a newer
        numpy over the host's bundled one. Instead, pip's own resolver produces the
        plan (``--dry-run --report`` — interpreter-aware, sees the bundled
        site-packages) and only the reported set is applied with ``--no-deps``.

        The plan step runs with ``-s`` (no user site): a user-site dist the HOST
        never reads must not count as satisfied. *target_dir* rides PYTHONPATH
        during planning so prior targeted installs count as installed and re-runs
        are no-ops.

        Parameters:
            specs (str/list): pip requirement(s), e.g. ``"tentacletk[blender]"``.
            target_dir (str): Directory to install into (created by pip if absent).
            upgrade (bool): Also plan upgrades for satisfied-but-older dists.

        Returns:
            list[str]: ``"name==version"`` for each dist actually installed
            (empty when everything was already satisfied).

        Raises:
            RuntimeError: A pip invocation failed, or pip produced no report.
        """
        if isinstance(specs, str):
            specs = [specs]
        env = {**os.environ, "PYTHONPATH": target_dir}
        pins = self._plan(specs, env, ["--upgrade"] if upgrade else [])
        if not pins:
            return []

        # --no-deps: the plan IS the resolution; --upgrade overwrites an older
        # copy already sitting in the target dir -- all but its dist-info, which
        # _prune_superseded drops.
        self._run_pip(
            ["install", "--no-deps", "--upgrade", "--target", target_dir] + pins,
            python_flags=["-s"],
            env=env,
        )
        self._prune_superseded(target_dir, pins)
        return pins

    def _plan(self, specs, env, options=()) -> List[str]:
        """``"name==version"`` for each dist pip's resolver would install for
        *specs*, with what *env* offers counted as installed. Installs nothing."""
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        with TempArtifacts("pip_plan", policy="scoped") as tmp:
            report = tmp.path(".json")
            self._run_pip(
                ["install", "--dry-run", "--report", report, *options, *specs],
                python_flags=["-s"],
                env=env,
            )
            if not os.path.isfile(report):
                # Zero exit but no report: pip is too old for --dry-run --report
                # (needs 22.2+). Reading that as "nothing to install" would claim
                # an install that never happened, so fail loudly instead.
                raise RuntimeError(
                    f"pip produced no install report for {specs!r} - "
                    "--dry-run --report needs pip 22.2 or newer."
                )
            with open(report, "r", encoding="utf-8") as fh:
                plan = json.load(fh)

        # Skip malformed rows rather than KeyError on them: the report's shape is
        # pip's to change, and a row carrying no name is nothing we could install.
        return [
            f"{m['name']}=={m['version']}"
            for m in (
                (i or {}).get("metadata") or {} for i in plan.get("install") or []
            )
            if m.get("name") and m.get("version")
        ]

    def install_apart(self, specs, target_dir, beside=None) -> List[str]:
        """Install the named packages alone into a folder of their own, at
        releases that work together.

        For packages another interpreter imports, which has dependencies of its
        own: pip resolves *specs* as a whole, so each is the newest release that
        takes the others, and only they are written. What *beside* holds counts
        as installed while it resolves, so nothing the session already has is
        downloaded to be thrown away.

        Parameters:
            specs (list): pip requirements, e.g. ``["toolkit", "base==1.4.0"]``;
                one *beside* satisfies is installed as written here.
            target_dir (str): The folder to write (created when absent).
            beside (list): Folders whose packages count as installed (default:
                this session's ``sys.path``).

        Returns:
            list[str]: The requirement installed for each of *specs*, in order.

        Raises:
            RuntimeError: A pip invocation failed (no connection, no release
                that fits), or pip produced no report.
        """
        from pythontk.core_utils.package_requirement import PackageRequirement

        specs = [specs] if isinstance(specs, str) else list(specs)
        paths = sys.path if beside is None else beside
        held = os.pathsep.join(str(p) for p in paths if p and os.path.isdir(p))
        env = {**os.environ, "PYTHONPATH": held}

        def key(spec):
            return re.sub(r"[-_.]+", "-", PackageRequirement(spec).name).lower()

        planned = {key(pin): pin for pin in self._plan(specs, env)}
        wanted = [planned.get(key(spec), spec) for spec in specs]
        self._run_pip(
            ["install", "--no-deps", "--no-compile", "--target", target_dir, *wanted],
            python_flags=["-s"],
            env={**os.environ, "PYTHONPATH": ""},
        )
        return wanted

    @staticmethod
    def _prune_superseded(target_dir, pins):
        """Delete the dist-info an upgrade into *target_dir* left beside each dist in *pins*.

        ``pip install --target --upgrade`` replaces what it moves in by top-level NAME,
        and a dist-info's name carries its version: upgrading QtPy 2.4.2 -> 2.4.3 left
        both ``QtPy-2.4.2.dist-info`` and ``QtPy-2.4.3.dist-info`` (measured, pip 23.2
        under mayapy). pip then read the STALE copy as installed -- so the next plan
        re-applied the same release -- and ``pip uninstall`` removed that copy by its
        RECORD and left the current dist-info behind. Only the dists in *pins* are
        touched: the directory may be shared (Blender's ``addons/modules``).
        """

        def key(name):
            return re.sub(r"[-_.]+", "-", name or "").lower()

        wanted = {key(pin.partition("==")[0]): pin.partition("==")[2] for pin in pins}
        try:
            entries = os.listdir(target_dir)
        except OSError:  # nothing there to tidy -- never a reason to fail the install
            return
        for entry in entries:
            if not entry.endswith(".dist-info"):
                continue
            path = os.path.join(target_dir, entry)
            try:
                meta = PathDistribution(Path(path)).metadata
                name, version = meta["Name"], meta["Version"]
            except Exception:  # unreadable metadata names nothing we installed
                continue
            if key(name) in wanted and version != wanted[key(name)]:
                # Housekeeping after an install that succeeded: a copy that will not
                # go (a file held open) leaves the directory as pip left it.
                shutil.rmtree(path, ignore_errors=True)

    def _run_pip(self, args, python_flags=None, env=None):
        """Run pip, returning the :class:`subprocess.CompletedProcess`.

        The single subprocess seam for this class: :meth:`pip` keeps its public
        string-command signature on top of it, and :meth:`install_targeted` uses
        the *python_flags* / *env* it adds (interpreter flags land before ``-c``,
        which is the only place ``-s`` is honored).

        pip's arguments travel in the environment
        (:meth:`pythontk.AppLauncher.python_args_via_env`), never on the command
        line. mayapy.exe decodes its ANSI command line as UTF-8: measured on Maya
        2025, an accented letter arrived as a lone surrogate ("é" as "\\udce9")
        and each letter outside the code page as "?", while the environment and
        the working directory arrived intact. So a ``--target`` or
        ``--report`` path through a user folder with a non-ASCII letter sent pip to
        a different directory, and an install then imported nothing. A plain
        python.exe reads either route.
        """
        from pythontk.core_utils.app_launcher import AppLauncher

        args = [str(arg) for arg in args]
        prefix = [self.python_path] + list(python_flags or [])
        shim_args, run_env = AppLauncher.python_args_via_env(["-m", "pip"] + args, env)
        try:
            return subprocess.run(
                prefix + shim_args,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=run_env,
                startupinfo=self._get_startupinfo(),
            )
        except subprocess.CalledProcessError as e:
            shown = " ".join(prefix + ["-m", "pip"] + args)
            raise RuntimeError(f"Command '{shown}' failed: {e.stderr}")

    def _parse_command(self, command):
        """Parse the pip command from string to list format.

        Split on whitespace only: a comma joins the specifiers of one
        requirement (``extapps>=0.8.0,<0.9``), never two arguments.
        """
        if isinstance(command, str):
            return re.findall(r'(?:[^\s"]|"(?:\\.|[^"])*")+', command)
        return command

    def _process_output(self, stdout, stderr, output_as_string):
        """Process the output from the pip command."""
        if self._is_informational_message(stderr):
            stderr = ""

        output = stdout if not stderr else stdout + "\nError:\n" + stderr
        return output.strip() if output_as_string else self._convert_output(output)

    def _is_informational_message(self, stderr):
        """Check if the stderr message is informational.

        pip's wording has shifted across versions ("A new release of pip
        available" vs ">= 22's "... pip is available", the "[notice]" prefix,
        and the self-check's WARNING when offline) — all are noise from
        successful runs, not errors.
        """
        informational_patterns = [
            "A new release of pip",
            "To update, run",
            "error checking the latest version of pip",
            "[notice]",
        ]
        return any(pattern in stderr for pattern in informational_patterns)

    def _convert_output(self, output):
        """Convert the output into a dictionary, list, or return as string."""
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            lines = output.split("\n")
            if self._is_list_format(lines):
                return self._parse_list_format(lines)
            elif self._is_key_value_format(lines):
                return self._parse_key_value_format(lines)
            return output

    def _is_list_format(self, lines):
        """Determine if the output is in 'pip list' table format."""
        return all(len(line.split()) >= 2 for line in lines if line)

    def _parse_list_format(self, lines):
        """Parse 'pip list' table format into a dictionary."""
        output_dict = {}
        data_start = False  # Flag to indicate the start of data lines
        for line in lines:
            if "---" in line:  # Detect the line of dashes
                data_start = True
                continue
            if data_start and line.strip():
                package, version = line.split(maxsplit=1)
                output_dict[package] = version
        return output_dict

    def _is_key_value_format(self, lines):
        """Determine if the output is in key-value pair format."""
        return any(":" in line for line in lines if line)

    def _parse_key_value_format(self, lines):
        """Parse key-value pair format into a dictionary."""
        output_dict = {}
        for line in lines:
            if ":" in line:
                key, value = line.split(":", 1)
                output_dict[key.strip().lower()] = value.strip()
        return output_dict

    @staticmethod
    def get_local_dependency_order(paths: List[Union[str, Path]]) -> List[Path]:
        """
        Sort a list of local repository paths based on their pyproject.toml dependencies.

        Args:
            paths: List of directory paths containing pyproject.toml files.

        Returns:
            List of Path objects sorted topologically (dependents last).
        """
        try:
            import tomllib  # Python 3.11+
        except ModuleNotFoundError:  # Python < 3.11
            import tomli as tomllib

        paths = [Path(p).resolve() for p in paths]

        # Map package name to path
        pkg_map = {}
        for p in paths:
            pyproject = p / "pyproject.toml"
            if pyproject.exists():
                try:
                    with open(pyproject, "rb") as f:
                        data = tomllib.load(f)
                    name = data.get("project", {}).get("name")
                    if name:
                        pkg_map[name] = p
                except Exception as e:
                    print(f"Warning: Failed to parse {pyproject}: {e}")

        # Build graph
        graph = {name: set() for name in pkg_map}
        for name, path in pkg_map.items():
            pyproject = path / "pyproject.toml"
            with open(pyproject, "rb") as f:
                data = tomllib.load(f)

            deps = data.get("project", {}).get("dependencies", [])
            for dep in deps:
                # Handle version specifiers (e.g., "pythontk>=0.7.60")
                dep_name = re.split(r"[<>=!~;]", dep)[0].strip()
                if dep_name in pkg_map:
                    graph[name].add(dep_name)

        # Topological Sort
        result = []
        visited = set()
        temp_visited = set()

        def visit(node):
            if node in temp_visited:
                raise ValueError(f"Circular dependency detected: {node}")
            if node in visited:
                return

            temp_visited.add(node)
            for neighbor in graph.get(node, []):
                visit(neighbor)

            # Topological sort: add current node after visiting children
            # But wait, dependants should be updated AFTER dependencies.
            # If A depends on B (A->B), we need to update B before A.
            # So B should appear before A in the list.
            # My logic is: visit(node) visits dependencies.
            # If I append node to result AFTER visiting dependencies,
            # then dependencies (B) are in result before dependent (A).
            # [B, A].
            # This is correct for build order: Build B, then A.

            temp_visited.remove(node)
            visited.add(node)
            result.append(node)

        for node in graph:
            visit(node)

        return [pkg_map[name] for name in result]


# --------------------------------------------------------------------------------------------

if __name__ == "__main__":
    pkg_mgr = PackageManager(sys.executable)
    # output = pkg_mgr.get_installed_packages("")

    # Test various pip commands
    output = pkg_mgr.pip("list", output_as_string=1)
    # print(output)

    output = pkg_mgr.pip("show pythontk")
    print(output["version"])

    # output = pkg_mgr.pip("freeze")
    # print(output)

    # output = pkg_mgr.pip("check")
    # print(output)

    print("Installed Packages:")
    print(pkg_mgr.list_packages())

    # Show details of a specific package (e.g., 'numpy')
    print("\nPackage Details (numpy):")
    print(pkg_mgr.package_details("numpy"))

    # List outdated packages
    print("\nOutdated Packages:")
    print(pkg_mgr.list_outdated_packages())

    # Check if a specific package (e.g., 'numpy') is outdated
    print("\nIs 'numpy' outdated?")
    print(pkg_mgr.is_outdated("numpy"))

    pkg_mgr.help()

# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------

# !/usr/bin/python
# coding=utf-8
"""RemoteApp -- an application on another machine, passed wherever a blocking run takes an executable.

:class:`~pythontk.ScriptRunner` runs a script in an application, waits, and judges the run by the file it wrote. Given
one of these in place of the executable's path, it does the same with the application on a machine this user named
(:meth:`pythontk.RemoteWorkspace.hosts`), and its caller changes nothing else: the script and the files it reads are
sent, each path in them told as it is there, the application runs, and what it made comes home to the folders it would
have written to here, its texts naming the files here. A file that is no text names them as its script wrote them, which
asks :meth:`pythontk.RemotePaths.of_run` for the names here.

What a script reads and where it writes are the caller's to say (:meth:`RemoteApp.reading`,
:meth:`RemoteApp.writing`, :meth:`RemoteApp.importing`): nothing else of this machine is there. A text among them, a
scene's or a JSON document, brings the files it names (:meth:`pythontk.RemotePaths.named`), every tile of a set, and so
does a ``.blend`` (:meth:`pythontk.BlendFile.files`), whose own words stay as they are: the script that opens it tells it
where they lie. Of any other file that stands in a folder the run works in, the name alone is there, on an empty file: a
script that looks for a free name finds the one it would here, and one a script reads or adds to is named as read.
"""

from __future__ import annotations

import glob
import hashlib
import itertools
import logging
import os
import shutil
import subprocess
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.cancel_scope import CancelScope, OperationCancelled
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.file_utils.blend_file import BlendFile
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.file_dependencies import FileDependencies
from pythontk.file_utils.remote_paths import RemotePaths
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.file_utils.tiled_path import TiledPath
from pythontk.file_utils.workspace import Workspace

logger = logging.getLogger(__name__)


@dataclass
class _Twin:
    """A folder here, and the files of it that travel."""

    here: str
    #: The run writes to it: this run's own there. Any other is found again by the next run (what a scene names).
    made: bool = False
    files: Dict[str, str] = field(default_factory=dict)  #: ``{its name in the folder: the file here}``
    #: ``{the time of an empty file there: the file here that it only names}``, of one the run writes to.
    named: Dict[int, str] = field(default_factory=dict)
    there: str = ""
    sent: Any = None  #: The :class:`pythontk.RemoteCopy` it stands in there.


class _RemoteAppInternal:
    """Internal helpers for :class:`RemoteApp`: what travels, and to where."""

    #: The folders of the remote workspace: the runs' own, and the files their scenes name, sent for any of them.
    RUNS, MEDIA = "runs", "media"
    #: What :meth:`pythontk.RemotePaths.of_run` reads, in a run's folder.
    PATHS = "told/paths.json"
    #: The files below a folder it writes to that are named there; with more, only those in the folder itself are.
    MOST_NAMED = 10_000
    #: Days the folder of a run that failed is kept there, to be read.
    KEPT_DAYS = 3

    @staticmethod
    def _added(env: Optional[Mapping[str, str]]) -> Dict[str, str]:
        """What *env* holds that this process's own environment does not: the rest is this machine's. The live one: an
        application's own code sets variables ``os.environ`` never sees."""
        name = str.upper if os.name == "nt" else str  # Windows reads a variable's name in any case
        own = {name(key): value for key, value in AppLauncher.process_environ().items()}
        return {key: value for key, value in (env or {}).items() if own.get(name(key)) != value}

    @staticmethod
    def _whole(path: Union[str, os.PathLike]) -> str:
        """*path* from its root, by its whole name: a script may be handed a folder by its short one."""
        return AppLauncher.long_path(os.path.abspath(os.fspath(path)))

    @staticmethod
    def _spelled(pairs: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
        """*pairs*, each path here under each name a script may be handed it by, its whole one first: a scratch file's is
        spelled as the temp folder is, which may be by its short name."""
        root = TempArtifacts.root()
        whole = AppLauncher.long_path(root)
        told = []
        for here, there in pairs:
            named = [here, str(AppLauncher.ansi_safe_path(here))]
            if root != whole and FileUtils.is_under(here, whole):
                named.append(os.path.normpath(os.path.join(root, os.path.relpath(here, whole))))
            told += [(spelled, there) for spelled in named]
        return list(dict.fromkeys(told))

    @staticmethod
    def _source(path: str) -> str:
        """The scene the transfer at *path* was taken from, as it says; empty for any other file."""
        said = HandoffManifest.read(path)
        return ((not said.refused and said.get(HandoffManifest.SOURCE)) or {}).get("path") or ""

    @staticmethod
    def _held(folder: str, most: Optional[int] = None) -> Dict[str, str]:
        """Every file under *folder*, by its place in it: the first *most*."""
        files = (os.path.join(at, name) for at, _folders, names in os.walk(folder) for name in names)
        return {os.path.relpath(path, folder).replace(os.sep, "/"): path for path in itertools.islice(files, most)}

    @staticmethod
    def _names(folder: str) -> List[str]:
        """The names of the files in *folder* itself; none where it is not there to be read."""
        try:
            with os.scandir(folder) as entries:
                return [entry.name for entry in entries if entry.is_file()]
        except OSError:
            return []


@dataclass(frozen=True)
class RemoteApp(_RemoteAppInternal):
    """An application on another machine (see the module docstring).

    Parameters:
        machine: The machine's name in :meth:`pythontk.RemoteWorkspace.hosts`.
        name: The application's, as that machine's ``programs`` have it.
        reads: The files and whole folders the script reads (:meth:`reading`).
        writes: The folders it writes to, beside its artifact's (:meth:`writing`).
        packages: ``{package: the folder that holds it}`` it imports (:meth:`importing`).

    Example:
        app = ptk.RemoteApp("desktop", "python").reading(payload)
        ptk.ScriptRunner.run_script_to_artifact(app, script, artifact="C:/out/report.json", launch_args=args)
    """

    machine: str
    name: str
    reads: Tuple[str, ...] = ()
    writes: Tuple[str, ...] = ()
    packages: Mapping[str, str] = field(default_factory=dict)

    def __str__(self) -> str:
        return f"{self.name} on {self.machine}"

    # ------------------------------------------------------------ what a run takes
    @classmethod
    def machines(cls, name: str) -> List[str]:
        """The machines this user named that have the application *name*, in the order they are named."""
        from pythontk.net_utils.remote_workspace import RemoteWorkspace

        return [machine for machine, own in RemoteWorkspace.hosts().items() if name in (own.get("programs") or {})]

    @property
    def refusal(self) -> str:
        """Why no run can start there, as far as this machine knows; empty where nothing speaks against one."""
        from pythontk.net_utils.remote_workspace import RemoteWorkspace
        from pythontk.net_utils.ssh_client import SSHClient

        if not SSHClient.available():
            return f"No other machine is reached from here without the Python package {SSHClient.PACKAGE!r}: install it in this application's Python."
        if self.machine not in self.machines(self.name):
            return f"{self.machine} has no {self.name!r} among its programs in {RemoteWorkspace.settings_path()}."
        return ""

    def reading(self, *paths: Union[str, os.PathLike]) -> "RemoteApp":
        """This application, for a script that reads *paths* too: files, and folders with all they hold. What a text
        among the files names from a root goes along; its relative names are followed in a transfer alone, whose project
        is known, and what a text in one of the folders names is not looked for: say it here."""
        return replace(self, reads=tuple(dict.fromkeys((*self.reads, *map(self._whole, paths)))))

    def writing(self, *folders: Union[str, os.PathLike]) -> "RemoteApp":
        """This application, for a script that writes to *folders* too: what it makes there comes home. Of what they
        hold here the names alone are sent: a file the script reads or adds to is said with :meth:`reading`, and so is
        the folder where it reads all of it. A folder is found there by its own path, not from that of one around it
        that the script only writes to."""
        return replace(self, writes=tuple(dict.fromkeys((*self.writes, *map(self._whole, folders)))))

    def importing(self, packages: Mapping[str, str]) -> "RemoteApp":
        """This application, for a script that imports *packages* too: ``{package: the folder that holds it}``."""
        return replace(self, packages={**self.packages, **{name: root for name, root in packages.items() if root}})

    # ------------------------------------------------------------ the run
    def run_script(
        self,
        script_path: str,
        args: Sequence[str],
        *,
        artifact: str,
        timeout: Optional[float] = None,
        env: Optional[Mapping[str, str]] = None,
        on_output: Optional[Callable[[Optional[str]], Optional[bool]]] = None,
    ) -> "subprocess.CompletedProcess[str]":
        """Run the script there and bring home what it made, as :meth:`pythontk.AppLauncher.run` runs one here.

        Parameters:
            script_path: The script, sent with the files the application is said to read.
            args: The application's arguments, told as they are there.
            artifact: The file the script writes. Only once it stands there does anything come home; a run that wrote
                none leaves its folder there for some days, and the log says where.
            timeout: Seconds the application may take, the sending left out.
            env: The child's environment; what this process has too stays here.
            on_output: As :meth:`pythontk.AppLauncher.run`'s.

        Raises:
            KeyError: No machine is named so.
            FileNotFoundError: The machine names no such application.
            subprocess.TimeoutExpired: It took longer than *timeout*, and was ended there.
            pythontk.OperationCancelled: *on_output* returned ``False``, or the ambient scope was canceled.
            OSError: The machine could not be reached, the line dropped, or a file here would not be written over: what
                the run made is kept there some days, and the log says where.
        """
        from pythontk.net_utils.remote_workspace import RemoteWorkspace

        # Asked for as long as anything of it lasts, its files' travel too.
        asked = CancelScope(str(self), [lambda: on_output(None) is False] if on_output is not None else ())
        with RemoteWorkspace.named(self.machine) as remote, TempArtifacts.scoped("remote_app") as tmp, asked:
            if self.name not in remote.programs:
                raise FileNotFoundError(f"{self.machine} names no {self.name!r} program in its settings (programs)")
            remote.remove_old(self.RUNS, self.KEPT_DAYS)
            job = f"{self.RUNS}/{uuid.uuid4().hex[:12]}"
            artifact = self._whole(artifact)
            try:
                twins, paths, uses = self._send(remote, job, script_path, artifact, tmp)
                command = [remote.programs[self.name], *paths.there([str(arg) for arg in args])]
                told = dict(paths.there(self._added(env)), **{RemotePaths.ENV: remote.path(job, self.PATHS)})
                asked.checkpoint()
                code, output = self._attend(remote, command, job, told, timeout, on_output, uses, paths, asked)
                if remote.exists(paths.there(artifact)):
                    self._bring_home(remote, twins, paths, artifact)
                    self._forget(remote, job)
                else:
                    logger.warning("%s wrote no %s; its run is kept there: %s", self, os.path.basename(artifact), remote.path(job))
            except (OperationCancelled, subprocess.TimeoutExpired):
                self._forget(remote, job)
                raise
        return subprocess.CompletedProcess(command, code, stdout=output, stderr="")

    def _send(self, remote: Any, job: str, script_path: str, artifact: str, tmp: Any) -> Tuple[List[_Twin], RemotePaths, List[str]]:
        """Bring there what the run reads; the folders whose new files come home, the paths, and the folders in use."""
        twins: Dict[str, _Twin] = {}
        key, script_path = os.path.normcase, self._whole(script_path)

        def twin(folder: str, made: bool = False) -> _Twin:
            return twins.setdefault(key(folder), _Twin(folder, made))

        twin(os.path.dirname(artifact), made=True)
        own = {key(os.path.join(os.path.dirname(artifact), name)) for name in self._own(artifact)}
        reads = [path for path in self.reads if key(path) not in own]  # one an earlier run left is not this one's
        for path in [path for path in reads if not os.path.exists(path)]:
            logger.warning("%s is not here, so it is not sent to %s.", path, self.machine)
            reads.remove(path)
        written = [os.path.dirname(artifact), *self.writes]
        # One it reads that holds one it writes to is written to as well: a script may go by either's path.
        around = [path for path in reads if os.path.isdir(path) and any(FileUtils.is_under(each, path) for each in written)]
        for folder in (*self.writes, *around):
            twin(folder, made=True)
        held = own.union(map(key, reads))
        names = self._named([path for path in reads if os.path.isfile(path)])
        meant = dict.fromkeys(path for said in names.values() for path in said.values())
        for path in dict.fromkeys(self._whole(tile) for path in meant for tile in TiledPath.set_of(path)):
            if key(path) not in held:
                twin(os.path.dirname(path)).files[os.path.basename(path)] = path
        # A folder it reads is whole wherever its files are looked for: in a twin of it, of a folder in it, or of one
        # around it that the run is said to write to.
        meant_to = set(map(key, (*self.writes, *around)))
        for folder in [path for path in reads if os.path.isdir(path)]:
            for each in twins.values():
                if FileUtils.is_under(each.here, folder):
                    shared, within = each.here, ""
                elif key(each.here) in meant_to and FileUtils.is_under(folder, each.here):
                    shared, within = folder, os.path.relpath(folder, each.here).replace(os.sep, "/") + "/"
                else:
                    continue
                each.files.update((within + name, path) for name, path in self._held(shared).items() if key(path) not in own)
            if key(folder) in twins:
                reads.remove(folder)
        self._name_the_rest(twins.values(), held, tmp)

        pairs: List[Tuple[str, str]] = []
        uses: List[str] = []
        places: Dict[str, str] = {}  # what the run's own folder holds
        folders: Dict[str, str] = {}  # the place in it of each folder here
        for number, each in enumerate(twins.values()):
            if each.made:
                folders[key(each.here)] = f"out{number}"
                each.there = remote.make_folder(f"{job}/out{number}")
                places.update((f"out{number}/{name}", path) for name, path in each.files.items())
            else:
                # A version is known by its files' names, sizes and times: two folders' may agree in all three.
                mark = hashlib.sha1(key(each.here).encode("utf-8")).hexdigest()[:8]
                each.sent = remote.send_version({f"{mark}/{name}": path for name, path in each.files.items()}, self.MEDIA)
                each.there = f"{each.sent.path}/{mark}"
                uses.append(each.sent.path)
            if os.path.dirname(each.here) == each.here:  # a drive's own folder names everything on it
                files = (*each.files, *(self._own(artifact) if each.made else ()))
                pairs += [(os.path.join(each.here, name), f"{each.there}/{name}") for name in files]
            else:
                pairs.append((each.here, each.there))
        if self.packages:
            code = remote.send_packages(self.packages)
            uses.append(code)
            roots = {package: os.path.abspath(root) for package, root in self.packages.items()}
            pairs += [(os.path.join(root, package), f"{code}/{package}") for package, root in roots.items()]
            pairs += [(root, code) for root in roots.values()]

        # What is read lies in one folder there for each here, so files that name each other by their place still do.
        inputs: Dict[str, str] = {}
        for path in (*reads, script_path):
            place = folders.setdefault(key(os.path.dirname(path)), f"in{len(folders)}")
            inputs[path] = f"{place}/{os.path.basename(path)}"
        pairs += [(path, remote.path(job, place)) for path, place in inputs.items()]
        homes = self._projects([*map(os.path.dirname, reads), *(each.here for each in twins.values())])
        root = TempArtifacts.root()
        scratch = list(dict.fromkeys((AppLauncher.long_path(root), os.path.realpath(root))))
        paths = RemotePaths(self._spelled(pairs), homes, scratch)
        places.update((place, self._told(path, paths, tmp, names.get(path))) for path, place in inputs.items())
        places[self.PATHS] = paths.write(os.path.join(tmp.dir_path(), os.path.basename(self.PATHS)))
        copy = remote.send(places, job)
        for each in twins.values():
            each.sent = each.sent or copy
        return list(twins.values()), paths, uses

    @staticmethod
    def _projects(folders: Sequence[str]) -> Dict[str, str]:
        """``{folder: the root of the project that holds it}`` for each of *folders* in one that can be read."""
        homes = {}
        for folder in dict.fromkeys(folders):
            try:
                project = Workspace.find_containing(folder)
            except OSError:
                continue
            if project is not None:
                homes[folder] = project.root
        return homes

    @staticmethod
    def _own(artifact: str) -> Tuple[str, str]:
        """The names of the artifact and of what a script writes before it renames it there."""
        from pythontk.core_utils.handoff.script_run import ScriptRunner

        return os.path.basename(artifact), os.path.basename(ScriptRunner.part_path(artifact))

    def _named(self, reads: Sequence[str]) -> Dict[str, Dict[str, str]]:
        """What the texts among the files *reads* say and mean (:meth:`pythontk.RemotePaths.named`), by file. A transfer's
        relative names start in the project of the scene it was taken from, and that scene is no file it reads."""
        sources = {path: self._source(path) for path in reads}
        names: Dict[str, Dict[str, str]] = {}
        for path, source in sources.items():
            project = Workspace.for_scene(source) if source else None
            said = RemotePaths.named(path, (project.root, project.source_images_dir) if project is not None else ())
            names[path] = {text: meant for text, meant in said.items() if text not in sources.values()}
            self._linked(path, names)
        return names

    def _linked(self, path: str, names: Dict[str, Dict[str, str]]) -> None:
        """Into *names*, what a ``.blend`` at *path* names, and each one it links: a binary that says so
        (:meth:`pythontk.BlendFile.files`)."""
        if not path.lower().endswith(BlendFile.EXTENSION):
            return
        files = BlendFile.files(path)
        if files is None:
            raise OSError(
                f"Which files {os.path.basename(path)} needs on {self.machine} cannot be read here: a compressed one takes "
                f"the Python package {FileDependencies.ZSTD_PACKAGE!r}, or save it without compression."
            )
        caches = BlendFile.cache_folders(path)
        if caches:
            raise OSError(
                f"{os.path.basename(path)} plays a simulation from files on disk, which are not sent to {self.machine} "
                f"({', '.join(caches)}): run it on this computer."
            )
        names[path] = {said: self._whole(meant) for said, meant in files.items() if TiledPath.tiles(meant)}
        for meant in names[path].values():
            if meant not in names:
                self._linked(meant, names)

    def _name_the_rest(self, twins: Collection[_Twin], held: Collection[str], tmp: Any) -> None:
        """Have every other file that stands in the folders of *twins* there as an empty one, but those *held*; in a
        folder it is said to write to, those of the folders in it too."""
        written, times = set(map(os.path.normcase, self.writes)), itertools.count(10**9 + 1)
        for each in twins:
            there, empties = set(map(os.path.normcase, each.files)), tmp.dir_path()
            below = self._held(each.here, self.MOST_NAMED + 1) if os.path.normcase(each.here) in written else ()
            names = below if 0 < len(below) <= self.MOST_NAMED else self._names(each.here)
            for name in names:
                path = os.path.join(each.here, *name.split("/"))
                if os.path.normcase(name) not in there and os.path.normcase(path) not in held:
                    each.files[name] = empty = os.path.join(empties, *name.split("/"))
                    os.makedirs(os.path.dirname(empty), exist_ok=True)
                    with open(empty, "wb"):
                        pass
                    # Each its own in a folder that comes home; else always one, so the same folder is the same version.
                    time = next(times) if each.made else 10**9
                    os.utime(empty, (time, time))
                    if each.made:
                        each.named[time] = path

    @staticmethod
    def _told(path: str, paths: RemotePaths, tmp: Any, names: Optional[Mapping[str, str]]) -> str:
        """The file to send for *path*: a copy whose text names each file as it is there (*names*: only those), or the
        folder it is."""
        if os.path.isdir(path):
            return path
        copy, stood = os.path.join(tmp.dir_path(), os.path.basename(path)), os.stat(path)
        shutil.copyfile(path, copy)  # not its being read-only, for it is written over
        os.utime(copy, ns=(stood.st_atime_ns, stood.st_mtime_ns))
        paths.file_there(copy, names)
        return copy

    def _attend(self, remote, command, job, env, timeout, on_output, uses, paths, asked) -> Tuple[int, str]:
        """Run *command* there to its end, or till *asked* to stop: its exit code, and what it said, told as here."""
        said: List[str] = []
        state = {"rest": ""}

        def heard(text: str) -> None:
            *lines, state["rest"] = (state["rest"] + text).replace("\r\n", "\n").split("\n")
            for line in lines:
                said.append(paths.here(line))
                if on_output is not None and on_output(said[-1]) is False:
                    asked.cancel("source")

        try:
            code = remote.run(command, cwd=job, env=env, timeout=timeout, on_output=heard, should_stop=asked.poll, uses=uses)
        except TimeoutError as error:
            raise subprocess.TimeoutExpired([str(self)], timeout, output="\n".join(said)) from error
        except InterruptedError as error:
            raise OperationCancelled(f"'{self}' canceled by the caller", scope=asked, reason=asked.reason) from error
        if state["rest"]:
            heard("\n")
        return code, "\n".join(said)

    def _bring_home(self, remote: Any, twins: Sequence[_Twin], paths: RemotePaths, artifact: str) -> None:
        """What the run made in each folder, into the one here it stands for, written over as a run here would; the
        artifact's own last, which says that all of it is here."""
        part = "/" + glob.escape(self._own(artifact)[1])
        named = {time: path for each in twins for time, path in each.named.items()}

        def prepare(brought: str) -> None:
            """A file only named there that the run gave another name holds what it does here; any other is told."""
            stood = os.stat(brought)
            path = named.get(int(stood.st_mtime)) if not stood.st_size else None
            if path is not None and os.path.isfile(path):
                shutil.copy2(path, brought)
            else:
                paths.file_here(brought)

        for each in (*twins[1:], twins[0]):
            try:
                remote.fetch(each.there, each.here, since=each.sent, exclude=[part], prepare=prepare, once=True)
            except OSError:
                logger.warning("What %s made for %s did not come back, and is kept there: %s", self, each.here, each.there)
                raise

    @staticmethod
    def _forget(remote: Any, job: str) -> None:
        try:
            remote.remove(job)
        except OSError:  # an instance on its way out holds its log a moment longer: a later clean-up's
            pass


__all__ = ["RemoteApp"]

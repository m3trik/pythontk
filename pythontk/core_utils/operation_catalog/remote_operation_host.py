# !/usr/bin/python
# coding=utf-8
"""RemoteOperationHost -- an application's runner whose instance runs on another machine.

Wraps a host's :class:`~pythontk.BatchOperationHost`, as :class:`~pythontk.SessionOperationHost` does to keep an
instance: the same application, scene files, packages and run folder, the instance started on a machine this user named
(:meth:`pythontk.RemoteWorkspace.hosts`), so heavy work (a bake, an export, a check of many scenes) leaves this one free.

Per call: each scene's project (its :class:`~pythontk.Workspace`, else the scene file alone) is brought in line there,
then the run folder and the packages the instance imports. Those stand in a folder of their own that no later call
changes (:meth:`~pythontk.RemoteWorkspace.send_version`): our packages load a module at its first use, which may be an
hour into the run, and that module has to be the one it was started with. The instance runs as it would here. The
outcome comes back, and so does every file it made or changed in a project, unless that file changed here meanwhile:
then the run is ``partial`` and nothing is written over. A file it deleted or renamed stays here, and the run is
``partial`` too, naming it. Calls that name one project take turns, so each brings back its own work alone. A path in the request that lies in a project is told as it is
there, and as it is here in the outcome and in each text file that came back (a ``.ma``, a log). A scene that names its
files by their folder here finds them through its host's ``SceneFiles.moved``.

An application that answers its run folder itself (``command``: an engine's editor) names the project a call opens
(``project``, a :class:`~pythontk.RemoteProject`): its folder travels, with what it reads from beside it (gone there once
the project reads it no more), never its caches, and the arguments are the ones the host would launch it with here, told as they are there.

The machine needs the application, and the third-party packages ours use, on the path its settings give (``env``).
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.cancel_scope import CancelScope
from pythontk.core_utils.operation_catalog.batch_operation_host import (
    BatchOperationHost,
    RemoteProject,
    _RunFolderInternal,
)
from pythontk.core_utils.operation_catalog.outcome import Change, OpRequest, Outcome
from pythontk.core_utils.user_config import UserConfig
from pythontk.file_utils.file_lock import FileLock
from pythontk.file_utils.remote_paths import RemotePaths


class _RemoteOperationHostInternal(_RunFolderInternal):
    """Internal helpers for :class:`RemoteOperationHost`: what travels, and how a path is told on each side."""

    #: The folders of the remote workspace: the projects, the run folders.
    PROJECTS, RUNS = "projects", "runs"

    #: Days the folder of a run that failed is kept there, to be read.
    KEPT_DAYS = 3

    #: Seconds between two looks at whether another run is done with a project.
    TURN_POLL = 0.25

    #: What an instance never reads, so it never travels.
    SKIP_PROJECT = ("__pycache__", ".git", ".*Swatches", "incrementalSave", "autosave", "*.part")

    @classmethod
    def _projects(cls, scenes: Sequence[str]) -> Dict[str, Tuple[str, Sequence[str]]]:
        """``{folder here: (its folder there, the files to send, () for all)}`` for *scenes*."""
        from pythontk.file_utils.workspace import Workspace

        found: Dict[str, Tuple[str, Sequence[str]]] = {}
        for scene in scenes:
            space = Workspace.find_containing(scene)
            root = os.path.abspath(space.root if space else os.path.dirname(scene))
            alone = found.get(root, ("", ()))[1]
            # At the folder's top alone, its name no pattern whatever it holds (``room[1]``).
            found[root] = (cls._place(root), () if space else (*alone, "/" + glob.escape(os.path.basename(scene))))
        return found

    @classmethod
    def _place(cls, root: str) -> str:
        """The folder there of the project *root*: its own name, and one of its own whatever else bears it."""
        name = re.sub(r"[^\w.-]+", "_", os.path.basename(root)) or "project"
        return "%s/%s-%s" % (cls.PROJECTS, name, hashlib.sha1(os.path.normcase(root).encode("utf-8")).hexdigest()[:8])


class RemoteOperationHost(_RemoteOperationHostInternal):
    """Runs every call in a fresh instance of an application on another machine (see the module docstring).

    Parameters:
        host: The application's runner (its Python strategy): its scene files, packages, arguments and timeout are this
            runner's too.
        remote: The machine's folder (:class:`~pythontk.RemoteWorkspace`, or its like); its ``programs`` name the
            application's executable there by *name*.
        name: The host's name, as the catalog has it.
        packages: Packages the instance also imports, beyond the runner's own (code handed to a ``python.exec``).
        on_output: Called with the instance's output as it comes, progress marks left out.

    Raises:
        ValueError: *host* serves its run folders itself (``command``) and names no project to send (``project``), or
            the machine names no such application.

    Example:
        with ptk.RemoteWorkspace.named("render-box") as remote:
            runner = ptk.RemoteOperationHost(catalog.host("app"), remote, "app")
            outcome = runner.run(entry, ptk.OpRequest(op="app.python.exec", args={"code": "..."}, scenes=[scene]))
    """

    def __init__(
        self,
        host: BatchOperationHost,
        remote: Any,
        name: str = "host",
        packages: Sequence[str] = (),
        on_output: Optional[Callable[[str], None]] = None,
    ):
        if host.command is not None and host.project is None:
            raise ValueError(
                f"the {name} runner serves its run folders itself (command) and names no project to send (project), so "
                "it runs on this machine only"
            )
        if name not in remote.programs:
            raise ValueError(f"{remote.client.host} names no {name!r} program in its settings (programs)")
        self.host, self.remote, self.name = host, remote, name
        self.packages, self.on_output = tuple(packages), on_output

    def _send_code(self, entry: Mapping[str, Any]) -> str:
        """Bring the packages there as they are now; returns the folder that holds them, this run's to its end."""
        from pythontk.core_utils.handoff.app_handoff import HandoffBridge

        wanted = ("pythontk", *self.host.packages, *self.packages, BatchOperationHost._provider(entry))
        return self.remote.send_packages(HandoffBridge.package_roots(*dict.fromkeys(p for p in wanted if p)))

    def _watch(
        self, run: str, scope: Optional[CancelScope], on_progress: Optional[Callable[[float, str], None]]
    ) -> Tuple[Callable[[str], None], Callable[[], bool], List[str]]:
        """The run's ``on_output`` and ``should_stop``, and the output's last lines."""
        from pythontk.core_utils.handoff.script_run import ProgressRelay

        said: List[str] = []
        state = {"rest": "", "asked": None}

        def on_output(text: str) -> None:
            *lines, state["rest"] = (state["rest"] + text).replace("\r\n", "\n").split("\n")
            for line in lines:
                marker = ProgressRelay.parse(line)
                if marker is not None:
                    if on_progress is not None:
                        step, steps, message = marker
                        on_progress(step / steps if steps else 0.0, message)
                    continue
                said.append(line)
                del said[:-400]
                if self.on_output is not None:
                    self.on_output(line + "\n")

        def should_stop() -> bool:
            if scope is None:
                return False
            if state["asked"] is None:
                if scope.poll():
                    self.remote.write(f"{run}/{self.CANCEL_FILE}", scope.reason or "cancelled")
                    state["asked"] = time.monotonic()
                return False
            late = self.host.grace is not None and time.monotonic() - state["asked"] > self.host.grace
            return late and not self.remote.exists(f"{run}/{self.SAVING_FILE}")

        return on_output, should_stop, said

    def run(
        self,
        entry: Mapping[str, Any],
        request: OpRequest,
        scope: Optional[CancelScope] = None,
        on_progress: Optional[Callable[[float, str], None]] = None,
    ) -> Outcome:
        """Run *request* on the machine and hand back the outcome it wrote, its files brought back."""
        scope = scope if scope is not None else CancelScope.current()
        turns: List[FileLock] = []
        try:
            return self._run(entry, request, scope, on_progress, turns)
        finally:
            for turn in turns:
                turn.release()

    def _take_turn(
        self,
        folders: Sequence[str],
        scope: Optional[CancelScope],
        on_progress: Optional[Callable[[float, str], None]],
        turns: List[FileLock],
    ) -> bool:
        """Hold the projects' *folders* there for this run, in one order (so two runs never wait on each other), against
        every other of this user's here; what is held goes into *turns*. A run changes its project's folder there from
        the send to the last file brought back. ``False``: *scope* was canceled while another held one."""
        store = UserConfig.cache_dir("remote_runs", create=True)
        for folder in sorted(folders):
            there = f"{self.remote.client.host}|{self.remote.path(folder)}"
            turn = FileLock(store / (hashlib.sha1(there.encode("utf-8")).hexdigest()[:16] + ".lock"))
            told = False
            while not turn.acquire(timeout=self.TURN_POLL):
                if scope is not None and scope.poll():
                    return False
                if on_progress is not None and not told:
                    on_progress(0.0, f"waiting for another run to finish with {folder} on {self.remote.client.host}")
                    told = True
            turns.append(turn)
        return True

    def _run(
        self,
        entry: Mapping[str, Any],
        request: OpRequest,
        scope: Optional[CancelScope],
        on_progress: Optional[Callable[[float, str], None]],
        turns: List[FileLock],
    ) -> Outcome:
        remote, where = self.remote, f"{self.name} on {self.remote.client.host}"
        skip, whole = self.SKIP_PROJECT, None
        try:
            if self.host.command is not None:
                whole = self.host.project(request.scenes)
                skip = (*skip, *whole.skip)
                root = os.path.abspath(whole.root)
                projects: Dict[str, Tuple[str, Sequence[str]]] = {root: (self._place(root), ())}
            else:
                projects = self._projects(request.scenes)
            program = self._program(whole)
        except Exception as exc:
            return Outcome.refused(request.op, f"cannot launch {where}: {exc}", request.dry_run)
        paths = RemotePaths([(here, remote.path(folder)) for here, (folder, _only) in projects.items()])
        run = f"{self.RUNS}/{uuid.uuid4().hex[:12]}"
        # What stays there: with it, what a project reads from beside itself, which is no part of it here.
        stays = skip if whole is None else (*skip, *whole.stays, *whole.beside.values())
        if not self._take_turn([folder for folder, _only in projects.values()], scope, on_progress, turns):
            return Outcome(
                op=request.op, status="cancelled", dry_run=request.dry_run, error="cancelled while another run held its project"
            )
        try:
            # An application's own arguments are asked for first: what its host refuses here never travels.
            args = None if whole is None else self._own_args(request, run, paths)
            # The turn is held, so a job of ours still at work in the project lost its line, and nobody waits on it.
            for folder, _only in projects.values():
                if remote.end_lost(folder) and on_progress is not None:
                    on_progress(0.0, f"ended an earlier run on {folder} there, which had lost its line")
            remote.remove_old(self.RUNS, self.KEPT_DAYS)
            beside = {} if whole is None else {place: folder for folder, place in whole.beside.items()}
            own = () if whole is None else whole.stays
            copies = {
                here: remote.send({"": here, **beside}, folder, include=only, exclude=skip, stays=own)
                for here, (folder, only) in projects.items()
            }
            asked = dict(request.to_dict(), args=paths.there(request.args))
            asked["scenes"] = paths.there([os.path.abspath(p) for p in request.scenes])
            remote.write(f"{run}/{OpRequest.REQUEST_FILE}", json.dumps(asked, indent=2))
            remote.write(f"{run}/{self.ENTRY_FILE}", json.dumps(dict(entry), indent=2))
            moved = sorted(paths.pairs, key=lambda pair: -len(pair[0]))  # one inside another's folder before it
            remote.write(f"{run}/{self.MOVED_FILE}", json.dumps([[h.replace(os.sep, "/"), far] for h, far in moved]))
            uses = [folder for folder, _only in projects.values()]
            if whole is None:
                code_there = self._send_code(entry)
                uses.append(code_there)
                args = self._script_args(run, code_there)
        except Exception as exc:
            return Outcome.refused(request.op, f"cannot launch {where}: {type(exc).__name__}: {exc}", request.dry_run)
        on_output, should_stop, said = self._watch(run, scope, on_progress)
        code, stopped = None, None
        try:
            code = remote.run(
                [program, *args],
                cwd=run,
                env=self.host.env,
                timeout=self.host.timeout,
                on_output=on_output,
                should_stop=should_stop,
                uses=uses,
            )
        except InterruptedError:
            stopped = f"it did not stop within {self.host.grace:g} s of the cancel, so it was killed"
        except TimeoutError:
            stopped = f"it timed out after {self.host.timeout:g} s"
        except OSError as exc:  # the connection dropped: the instance was ended there, or may run on
            stopped = str(exc)
        try:
            outcome = Outcome.from_dict(paths.here(json.loads(remote.read(f"{run}/{OpRequest.OUTCOME_FILE}"))))
        except Exception as exc:
            return self._unanswered(entry, request, scope, where, run, code, stopped, "\n".join(said), exc)
        held = None
        if whole is not None and not request.dry_run:
            try:  # a person may have opened the project since: what its host refuses now is not written under them
                self._own_args(request, run, paths)
            except Exception as exc:
                held = f"its files stay on {self.remote.client.host}, in {remote.path(self._place(root))}: {exc}"
        if held is None:
            self._bring_back(request, projects, copies, outcome, stays)
        else:
            self._partial(outcome, held)
        if stopped:
            outcome.error = f"{outcome.error or ''} (the instance did not exit: {stopped})".strip()
        try:
            remote.remove(run)
        except OSError:  # an instance on its way out holds its log a moment longer: a later clean-up's
            pass
        return outcome

    def _unanswered(self, entry, request, scope, where, run, code, stopped, output, exc) -> Outcome:
        from pythontk.core_utils.handoff.script_run import ScriptRunner

        kept = f"run folder kept there: {self.remote.path(run)}"
        cancelled = scope is not None and scope.cancelled
        if stopped:
            return self._lost(entry, request, f"{where}: {stopped} ({kept})", cancelled)
        said = self.host.diagnose(code, output[-BatchOperationHost.TAIL_CHARS :]) if self.host.diagnose else None
        said = said or ScriptRunner.failure_summary(output) or f"{type(exc).__name__}: {exc}"
        return self._lost(entry, request, f"{where} exited without an outcome (exit code {code}): {said} ({kept})")

    def _program(self, project: Optional[RemoteProject]) -> str:
        """The application there, in the release *project* names.

        Raises:
            FileNotFoundError: The machine has no such release.
            RuntimeError: Its settings name one release's program, and the project is another's (it would be
                upgraded there, and come back so).
        """
        program = self.remote.programs[self.name]
        release = project.release if project is not None else ""
        if "{release}" not in program:
            if release and release not in program:
                raise RuntimeError(
                    f"the project is {self.name} {release}'s, and {self.remote.client.host}'s settings name {program} alone: "
                    "write {release} in its path there"
                )
            return program
        program = program.replace("{release}", release)
        if not self.remote.exists(program):
            raise FileNotFoundError(f"{self.remote.client.host} has no {self.name} {release} ({program}): install it there")
        return program

    def _own_args(self, request: OpRequest, run: str, paths: RemotePaths) -> List[str]:
        """The arguments the host launches its application with for *request*, asked on a run folder here, told as they
        are there."""
        with tempfile.TemporaryDirectory(prefix="ops_remote_") as folder:
            self._write(Path(folder) / OpRequest.REQUEST_FILE, json.dumps(request.to_dict(), indent=2))
            args = [str(arg) for arg in self.host.command(Path(folder))]
            return RemotePaths([*paths.pairs, (folder, self.remote.path(run))]).there(args)

    def _script_args(self, run: str, code: str) -> List[str]:
        """The Python strategy's: the script that serves *run* on the packages in *code*, written there, as the host
        launches one."""
        script = f"{run}/{BatchOperationHost.SCRIPT_FILE}"
        path = self.remote.write(
            script,
            f"import sys\nsys.path.insert(0, {code!r})\nfrom pythontk import BatchOperationHost\n"
            f"sys.exit(BatchOperationHost.serve({self.remote.path(run)!r}, {self.host.scene_files!r}))\n",
        )
        return list(self.host.launch_args(path)) if self.host.launch_args is not None else [path]

    @staticmethod
    def _partial(outcome: Outcome, note: str) -> None:
        """*outcome* partial, *note* said after what it already says."""
        outcome.status = "partial"
        outcome.error = f"{outcome.error}; {note}" if outcome.error else note

    def _fetched(self, folder: str, here: str, since: Any, stays: Sequence[str]) -> List[str]:
        """What the instance made or changed in the project's *folder* there, each text told as it is here. A line that
        drops is taken up again once: nothing takes its place here before all of it came."""
        prepare = RemotePaths([(here, self.remote.path(folder))]).file_here

        for last in (False, True):
            try:
                return self.remote.fetch(folder, here, since=since, exclude=stays, prepare=prepare)
            except OSError as exc:
                if last or isinstance(exc, (FileExistsError, PermissionError)):
                    raise

    def _bring_back(self, request, projects, copies, outcome: Outcome, stays: Sequence[str]) -> None:
        """The files the instance made or changed in each project, into it here, but what *stays* there; each one new
        to the outcome is added to its changes."""
        if request.dry_run:
            return
        told = {self._key(c.target) for c in outcome.changes if c.kind == "write"}
        for here, (folder, _only) in projects.items():
            try:
                landed = self._fetched(folder, here, copies[here], stays)
            except Exception as exc:
                self._partial(
                    outcome,
                    f"its files did not come back: {exc}. They stand on {self.remote.client.host} in "
                    f"{self.remote.path(folder)} until the next run sends this project there",
                )
                continue
            if landed.removed:
                self._partial(outcome, "it deleted or renamed there what stays here: " + ", ".join(sorted(landed.removed)))
            outcome.changes += [
                Change(kind="write", target=path.replace(os.sep, "/"), action="bring back")
                for path in landed
                if self._key(path) not in told
            ]

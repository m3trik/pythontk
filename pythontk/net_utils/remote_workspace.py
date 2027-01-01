# !/usr/bin/python
# coding=utf-8
"""A folder on another machine that jobs run in: what changed is sent, a command runs there, what it made comes back.

For work this machine should not carry itself (a bake, a render, a test suite), on any machine that
answers SSH. Nothing is installed there: the host's own ``tar`` unpacks what is sent (Windows ships one too).

What the host holds is asked of the host, whole and in one command, at each send and each fetch: a job that failed, a
folder someone removed and another checkout sent into the same one all change it with no word here.

A folder is every sender's, so what a job reads as long as it runs (code, whose modules load at their first use) goes by
:meth:`RemoteWorkspace.send_version`: into one no later send changes.
"""

from __future__ import annotations

import base64
import contextlib
import errno
import fnmatch
import getpass
import gzip
import hashlib
import io
import json
import logging
import os
import platform
import posixpath
import re
import secrets
import shlex
import socket
import stat
import subprocess
import sys
import tarfile
import time
import uuid
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from pythontk.core_utils.cancel_scope import CancelScope
from pythontk.core_utils.user_config import UserConfig
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.net_utils.credentials import Credentials
from pythontk.net_utils.ssh_client import SSHClient

_log = logging.getLogger(__name__)


class RemoteCopy(NamedTuple):
    """What one :meth:`RemoteWorkspace.send` did, and how it left both sides (:meth:`RemoteWorkspace.fetch`'s *since*)."""

    path: str  #: The folder it stands in, on the host.
    sent: List[str]  #: The files sent, relative to it.
    removed: List[str]  #: Brought there before, gone from the source since, so removed there.
    kept: int  #: Files the host already had.
    size: int  #: Bytes sent.
    files: Dict[str, List[int]]  #: Every file it holds of the source: ``{relative path: [size, modified]}``.
    held: Dict[str, List[int]]  #: Every file the folder held there after it, a job's own too (by ``_key``).
    here: Dict[str, List[int]]  #: Every file the source held then, one *include* left out too (by ``_key``).


class RemoteFiles(list):
    """What one :meth:`RemoteWorkspace.fetch` holds: a list of the local paths."""

    #: With *since*: the files sent that stand there no more (a job deleted or renamed them), relative to the folder.
    #: They stay here, and the next send brings them there again.
    removed: List[str]

    def __init__(self, paths: Iterable[str] = (), removed: Iterable[str] = ()):
        super().__init__(paths)
        self.removed = list(removed)


class _Patterns:
    """Patterns a path fits by its whole or by any one name along it (``__pycache__``, ``*.pyc``, ``docs/images/*``); one
    that starts with a slash fits at the top alone (``/Library``), as in a ``.gitignore``."""

    def __init__(self, patterns: Iterable[str]):
        given = [p.replace("\\", "/") if os.name == "nt" else p for p in patterns]
        names = [p for p in given if not p.startswith("/")]
        self._name = self._compiled(names)
        self._whole = self._compiled([*names, *(p[1:] for p in given if p.startswith("/"))])
        self._folders: Dict[str, bool] = {"": False}

    @staticmethod
    def _compiled(patterns: Sequence[str]) -> Callable[[str], Any]:
        if not patterns:
            return lambda _text: None
        joined = "|".join("(?:%s)" % fnmatch.translate(p) for p in patterns)
        return re.compile(joined, re.IGNORECASE if os.name == "nt" else 0).match

    def fits(self, rel: str) -> bool:
        """Whether *rel*, or a folder it stands in, fits one."""
        folder, _slash, name = rel.rpartition("/")
        if folder not in self._folders:
            self._folders[folder] = self.fits(folder)
        return self._folders[folder] or bool(self._name(name) or self._whole(rel))


class _RemoteWorkspaceInternal:
    """The host's shell and files, as :class:`RemoteWorkspace` needs them."""

    _JOBS, _SENT, _TEMP = ".jobs", ".sent", ".tmp"
    #: What one job may leave beside its script.
    _BESIDE = (".pid", ".ps1", ".out", ".code")
    #: Seconds a job's task may take to start in the signed-in session before the job is given up.
    _START_WAIT = 30
    #: Runs a job's script again in the session of whoever is signed in: Windows starts a program there only through a
    #: scheduled task, made for the job, started once and taken away with it. Its output is relayed as it comes.
    _ON_SCREEN = r"""param($Script, $Wait)
$ErrorActionPreference = 'Stop'
$name = Split-Path $Script -Leaf
$shell = Get-CimInstance Win32_Process -Filter "Name='explorer.exe'" | Select-Object -First 1
if (-not $shell) { [Console]::Out.WriteLine('No one is signed in on this machine, so it has no screen to run this on.'); exit 1 }
$owner = Invoke-CimMethod -InputObject $shell -MethodName GetOwner
$action = New-ScheduledTaskAction -Execute 'conhost.exe' -Argument ('--headless cmd /d /s /c ""{0}" screen > "{0}.out" 2>&1"' -f $Script)
$who = New-ScheduledTaskPrincipal -UserId "$($owner.Domain)\$($owner.User)" -LogonType Interactive
$how = New-ScheduledTaskSettingsSet -Priority 4 -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
Register-ScheduledTask -TaskName $name -Action $action -Principal $who -Settings $how | Out-Null
$out = [Console]::OpenStandardOutput()
$buffer = New-Object byte[] 65536
$still = [Diagnostics.Stopwatch]::StartNew()
try {
    Start-ScheduledTask -TaskName $name
    $file = $null
    do {
        Start-Sleep -Milliseconds 200
        $ended = Test-Path "$Script.code"
        if ((Get-ScheduledTask -TaskName $name).State -eq 'Running') { $still.Restart() }
        # Not running for a while: over with no word of its exit code, or never begun.
        if (-not $ended) { $ended = $still.Elapsed.TotalSeconds -gt $(if ($file) { 1 } else { $Wait }) }
        if (-not $file -and (Test-Path "$Script.out")) { $file = [IO.File]::Open("$Script.out", 'Open', 'Read', 'ReadWrite,Delete') }
        while ($file -and ($read = $file.Read($buffer, 0, $buffer.Length))) { $out.Write($buffer, 0, $read); $out.Flush() }
    } until ($ended)
    if (-not $file) { [Console]::Out.WriteLine('It never started in the session of whoever is signed in on this machine.') }
}
finally {
    if ($file) { $file.Close() }
    Unregister-ScheduledTask -TaskName $name -Confirm:$false
}
if (Test-Path "$Script.code") { exit [int](Get-Content "$Script.code") }
exit 1
"""
    #: Write ``size/modified/path`` of every file under a folder, a zero byte after each; links are not followed. Over
    #: a connection, a folder asked at a time costs a round trip each.
    _LIST_WINDOWS = r"""$ErrorActionPreference = 'Stop'
$out = New-Object IO.StreamWriter([Console]::OpenStandardOutput())
$todo = New-Object Collections.Stack
$todo.Push('')
while ($todo.Count) {
    $at = $todo.Pop()
    try { $in = (New-Object IO.DirectoryInfo (<folder> + '/' + $at)).GetFileSystemInfos() }
    catch [IO.DirectoryNotFoundException] { continue }  # gone since it was named
    foreach ($e in $in) {
        if ($e.Attributes -band 16) { if (-not ($e.Attributes -band 1024)) { $todo.Push($at + $e.Name + '/') } }
        else {
            $ticks = $e.LastWriteTimeUtc.Ticks - 621355968000000000
            $out.Write([string]$e.Length + '/' + (($ticks - $ticks % 10000000) / 10000000) + '/' + $at + $e.Name + "`0")
        }
    }
}
$out.Flush()
exit 0"""
    _LIST = r"cd <folder> && find . -ignore_readdir_race -type f -printf '%s/%T@/%P\0'"
    #: Copy files of the versions in a folder, a line each (``version/path``), into another version. One that cannot be
    #: is sent.
    _COPY_WINDOWS = r"""foreach ($line in [IO.File]::ReadLines(<files>)) {
    $new = <to> + '/' + $line.Substring($line.IndexOf('/') + 1)
    $in = [IO.Path]::GetDirectoryName($new)
    if ($in -ne $made) { [void][IO.Directory]::CreateDirectory($in); $made = $in }
    try { [IO.File]::Copy(<folder> + '/' + $line, $new) } catch { }
}
exit 0"""
    _COPY = "tar -cf - -C <folder> -T <files> 2>/dev/null | tar -xf - -C <to> --strip-components=1"
    #: Delete the versions set aside in a folder. Another sender may be at the same ones: what it removed first is no error.
    _CLEAR_WINDOWS = r"""Get-ChildItem -LiteralPath <folder> -Directory | Where-Object { $_.Name -match '^[0-9a-f]{12}(-\d+)?\.gone$' } |
    ForEach-Object { cmd /d /c rd /s /q $_.FullName '2>nul' }
exit 0"""
    _CLEAR = "rm -rf -- <folder>/*.gone"
    #: The name of a version: what it holds, told in twelve digits, and which of those a job wrote into it is.
    _VERSION = re.compile(r"[0-9a-f]{12}(-\d+)?")
    #: Hours a version is kept that no job reads and no send asked for: between two of its caller's jobs none runs.
    _KEPT_HOURS = 1.0
    #: Name the jobs that run, one a line (`ps -ww`: a line cut at the terminal's width names none).
    _LIVE_WINDOWS = r"""$ErrorActionPreference = 'Stop'
Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | ForEach-Object { if ($_.CommandLine -match '[0-9a-f]{32}\.cmd') { $Matches[0] } }
exit 0"""
    _LIVE = r"""for f in <folder>/*.pid; do n=$(cat "$f" 2>/dev/null) || continue; f=${f%.pid}
case "$(ps -ww -o args= -p "$n" 2>/dev/null)" in *"$f"*) basename "$f";; esac; done"""
    #: End a job with all it started, its task too; they exit 1 while any of it runs. The number a job wrote is its own
    #: only while that process runs the job's script; what ends then is its whole group (a connection's command has one).
    _END_WINDOWS = r"""$name = Split-Path <script> -Leaf
function Left { Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" | Where-Object { $_.CommandLine -like "*$name*" } }
foreach ($try in 1..20) {
    $left = @(Left)
    if (-not $left) { break }
    $left | ForEach-Object { taskkill /T /F /PID $_.ProcessId 2>&1 | Out-Null }
    Start-Sleep -Milliseconds 250
}
Unregister-ScheduledTask -TaskName $name -Confirm:$false -ErrorAction SilentlyContinue
if (Left) { [Console]::Error.WriteLine('it still runs'); exit 1 }
exit 0"""
    _END = r"""f=<script>; n=$(cat "$f.pid" 2>/dev/null) || exit 0
case "$(ps -ww -o args= -p "$n" 2>/dev/null)" in *"$f"*) ;; *) exit 0;; esac
g=$(ps -o pgid= -p "$n" | tr -d ' '); i=0
left() { ps -A -o pgid= -o stat= | awk -v g="$g" '$1 == g && $2 !~ /^Z/ { n = 1 } END { exit !n }'; }
[ -n "$g" ] || exit 0
kill -TERM "-$g"
while left; do
    i=$((i + 1))
    if [ $i -eq 25 ]; then kill -KILL "-$g"; fi
    if [ $i -gt 50 ]; then echo 'it still runs' >&2; exit 1; fi
    sleep 0.2
done
exit 0"""

    client: SSHClient
    root: str
    _windows: Optional[bool]
    #: What ends a line that runs a job where the host's SSH server hands lines to PowerShell: with no such word, it
    #: answers 1 for every exit code but 0.
    _ending: str

    # ------------------------------------------------------------------ files
    def _key(self, rel: str) -> str:
        """*rel* as both sides name one file: a Windows on either side tells no two names apart by their case."""
        return rel.lower() if os.name == "nt" or self.windows else rel

    @staticmethod
    def _places(source: Union[str, os.PathLike, Mapping[str, Union[str, os.PathLike]]]) -> Dict[str, str]:
        """``{place in the folder: its folder or file here}``, the innermost place first."""
        given = source if isinstance(source, Mapping) else {"": source}
        named = {place.replace("\\", "/").strip("/"): os.path.abspath(os.fspath(path)) for place, path in given.items()}
        return dict(sorted(named.items(), key=lambda each: -len(each[0])))

    @staticmethod
    def _from(places: Mapping[str, str], rel: str) -> Optional[str]:
        """The path here of what stands at *rel* in the folder, there or not; ``None`` where no source answers for it
        (outside every place, or beside a source that is one file)."""
        for place, source in places.items():
            if not place or rel == place or rel.startswith(place + "/"):
                rest = rel[len(place) :].strip("/")
                return None if os.path.isfile(source) else os.path.join(source, *rest.split("/"))
        return None

    @staticmethod
    def _scan(places: Mapping[str, str], exclude: Sequence[str]) -> Tuple[Dict[str, List[int]], Dict[str, str]]:
        """``{path in the folder: [size, modified]}`` of every file *places* hold, and ``{that: its path here}``."""
        left, found, paths = _Patterns(exclude), {}, {}

        def add(rel: str, info: os.stat_result, path: str) -> None:
            found[rel], paths[rel] = [info.st_size, int(info.st_mtime)], path

        todo = []
        for place, source in places.items():
            lead = place + "/" if place else ""
            if os.path.isfile(source):
                name = os.path.basename(source)
                whole = place if place.rsplit("/", 1)[-1] == name else lead + name  # a place may name the file itself
                add(whole, os.stat(source), source)
            elif os.path.isdir(source):
                todo.append((source, lead))
            else:
                raise FileNotFoundError(source)
        while todo:
            folder, base = todo.pop()
            try:
                entries = list(os.scandir(folder))
            except OSError:  # gone since it was listed, or not this user's to read
                continue
            for entry in entries:
                rel = base + entry.name
                if left.fits(rel):
                    continue
                if entry.is_file():
                    with contextlib.suppress(FileNotFoundError):  # another program's part-written file, gone again
                        add(rel, entry.stat(), entry.path)  # as the folder lists it: five times a stat's speed
                elif entry.is_dir() and rel not in places and not entry.is_symlink():  # another source's place is that source's
                    todo.append((entry.path, rel + "/"))
        return found, paths

    @staticmethod
    def _make_folder(sftp, folder: str) -> None:
        missing = []
        while folder and folder != posixpath.dirname(folder):
            try:
                sftp.stat(folder)
                break
            except OSError:
                missing.append(folder)
                folder = posixpath.dirname(folder)
        for one in reversed(missing):
            sftp.mkdir(one)

    @staticmethod
    def _read_json(sftp, path: str) -> Dict[str, Any]:
        try:
            with sftp.open(path, "rb") as f:
                return json.loads(f.read().decode("utf-8"))
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _write(sftp, path: str, data: bytes) -> None:
        with sftp.open(path, "wb") as f:
            f.set_pipelined(True)
            f.write(data)

    def _listing(self, sftp, folder: str) -> Dict[str, List[int]]:
        """``{path in folder: [size, modified]}`` of every file the host holds in *folder*."""
        out, _err, code = self._ask(self._LIST_WINDOWS, self._LIST, folder=folder)
        if code:  # a ``find`` that prints no such line, a PowerShell kept from .NET: asked folder by folder
            return dict(self._walk(sftp, folder))
        rows = (row.split("/", 2) for row in out.split("\0") if row)
        return {rel: [int(size), int(modified.split(".")[0])] for size, modified, rel in rows}

    @classmethod
    def _walk(cls, sftp, folder: str, base: str = "") -> Iterator[Tuple[str, List[int]]]:
        for entry in sftp.listdir_attr(folder):
            if stat.S_ISDIR(entry.st_mode):
                yield from cls._walk(sftp, folder + "/" + entry.filename, base + entry.filename + "/")
            elif stat.S_ISREG(entry.st_mode):
                yield base + entry.filename, [entry.st_size, int(entry.st_mtime)]

    # ------------------------------------------------------------------ versions
    @staticmethod
    def _asked_for(sftp, versions: Iterable[str]) -> None:
        """Note that these folders were wanted now, by this machine's clock."""
        for folder in versions:
            with contextlib.suppress(OSError):
                sftp.utime(folder, (time.time(), time.time()))

    def _own_version(
        self, sftp, folder: str, name: str, files: Mapping[str, List[int]], left: _Patterns
    ) -> Tuple[str, Dict[str, Any], bool]:
        """The version of *folder* that holds *files* (by ``_key``) as they are, and nothing more but what is *left* out
        of a send: its name, ``{version: {path: [size, modified]}}`` of all there, and whether it was there; else its
        folder is made, empty."""
        # Before they are looked at, so none of them goes meanwhile.
        named = [e.filename for e in sftp.listdir_attr(folder) if e.filename.split("-")[0] == name]
        self._asked_for(sftp, (folder + "/" + each for each in named))
        held: Dict[str, Dict[str, List[int]]] = {}
        for rel, version in self._listing(sftp, folder).items():
            at, _slash, rest = rel.partition("/")
            if self._VERSION.fullmatch(at):
                held.setdefault(at, {})[self._key(rest)] = version
        own, n = name, 1
        while True:
            there = held.get(own)
            if there is not None and {rel: v for rel, v in there.items() if rel in files or not left.fits(rel)} == files:
                return own, held, True
            if there is None and own not in named:
                try:
                    sftp.mkdir(folder + "/" + own)
                    return own, held, False
                except OSError:  # another send's, begun this moment
                    sftp.stat(folder + "/" + own)
            n += 1  # a job wrote into it, or its send broke off or is under way: left as it is
            own = "%s-%d" % (name, n)

    def _copy(self, sftp, folder: str, own: str, held: Mapping[str, Any], files: Mapping[str, List[int]]) -> None:
        """Copy there each of *files* another version holds into the version *own*."""
        rows = []
        for rel, v in files.items():
            version = next((name for name, there in held.items() if name != own and there.get(self._key(rel)) == v), None)
            if version is not None and "\n" not in rel:
                rows.append("%s/%s" % (version, rel))
        if not rows:
            return
        listed = self.path(self._TEMP, uuid.uuid4().hex + ".txt")
        try:
            self._write(sftp, listed, ("\n".join(rows) + "\n").encode("utf-8"))
            self._ask(self._COPY_WINDOWS, self._COPY, folder=folder, files=listed, to=folder + "/" + own)
        finally:
            with contextlib.suppress(OSError):
                sftp.remove(listed)

    def _drop_versions(self, sftp, folder: str) -> None:
        """Remove each version of *folder* nothing has asked for in :attr:`_KEPT_HOURS` and no live job names."""

        def idle() -> List[str]:
            old = time.time() - self._KEPT_HOURS * 3600
            found = (e for e in sftp.listdir_attr(folder) if self._VERSION.fullmatch(e.filename))
            return [e.filename for e in found if (e.st_mtime or 0) < old]

        if not idle():
            return
        read = "\n".join(self._scripts(sftp, self.jobs()).values())
        for name in idle():
            if not re.search(re.escape(name) + r"(?![\w-])", read):
                with contextlib.suppress(OSError):  # a program there holds a file of it open
                    sftp.rename(folder + "/" + name, folder + "/" + name + ".gone")
        self._ask(self._CLEAR_WINDOWS, self._CLEAR, folder=folder)

    # ------------------------------------------------------------------ shell
    @staticmethod
    def _quoted(text: str) -> str:
        """*text* as PowerShell reads it word for word; it takes a curled quote for a straight one."""
        return "'%s'" % re.sub("['\u2018\u2019\u201a\u201b]", r"\g<0>\g<0>", text)

    @staticmethod
    def _powershell(script: str) -> str:
        """The line that runs *script* on a Windows host, whichever shell its SSH server hands a line to: encoded, it
        holds nothing cmd or PowerShell reads as its own."""
        script = "$ProgressPreference = 'SilentlyContinue'\n" + script
        return (
            "powershell -NoProfile -NonInteractive -ExecutionPolicy Bypass -OutputFormat Text -EncodedCommand "
            + base64.b64encode(script.encode("utf-16-le")).decode("ascii")
        )

    def _ask(self, windows: str, other: str, **said: str) -> Tuple[str, str, int]:
        """Run the one of two scripts the host reads, each ``<name>`` in it the text *said* gives; its output, its
        errors and its exit code."""
        script, quoted = (windows, self._quoted) if self.windows else (other, shlex.quote)
        for name, text in said.items():
            script = script.replace("<%s>" % name, quoted(text))
        return self.client.execute(self._powershell(script) if self.windows else script)

    @staticmethod
    def _cmd_text(text: str) -> str:
        """*text* for a line of a Windows command script: every character cmd reads is escaped, its quotes too, so it
        arrives as written."""
        if re.search(r"[\r\n\0]", text):
            raise ValueError("Windows' command scripts take no argument or value with a line break: send it as a file")
        return re.sub(r'([()!^"<>&|])', r"^\1", text).replace("%", "%%")

    def _script(
        self,
        command: Union[str, Sequence[str]],
        cwd: str,
        env: Mapping[str, Any],
        screen: bool = False,
        uses: Sequence[str] = (),
    ) -> bytes:
        """The command as the host's own script, so no value passes through a second shell's quoting. With *screen* it
        hands itself to :attr:`_ON_SCREEN`, which runs it again where there is one. Who started it and the folders it
        *uses* are noted in it, where :meth:`_drop_versions` and :meth:`RemoteWorkspace.end_lost` read them."""
        notes = [self._note("from", self._caller()), *(self._note("uses", folder) for folder in uses)]
        if self.windows:
            line = command
            if not isinstance(command, str):  # the program itself is quoted, as cmd looks one up
                program = str(command[0]).replace("/", "\\").replace("%", "%%")
                line = '"%s" %s' % (program, self._cmd_text(subprocess.list2cmdline(command[1:])))
            lines = ["@echo off", "chcp 65001 >nul", *notes]
            if screen:
                lines += [
                    'if "%~1"=="screen" goto there',
                    'powershell -NoProfile -ExecutionPolicy Bypass -File "%%~f0.ps1" "%%~f0" %s' % self._START_WAIT,
                    "exit /b %errorlevel%",
                    ":there",
                    "call :job",
                    '>"%~f0.code.part" echo %errorlevel%',
                    'ren "%~f0.code.part" "%~nx0.code"',
                    "exit /b",
                    ":job",
                ]
            lines += ["set %s=%s" % (k, self._cmd_text(str(v))) for k, v in env.items()]
            lines += ['cd /d "%s" || exit /b 1' % cwd.replace("/", "\\").replace("%", "%%"), line, "exit /b %errorlevel%"]
            return ("\r\n".join(lines) + "\r\n").encode("utf-8")
        line = command if isinstance(command, str) else shlex.join(command)
        # The number says which process is this job, and goes with it: it is another program's one day.
        lines = [*notes, 'echo $$ > "$0.pid"', """trap 'rm -f "$0.pid"' EXIT"""]
        lines += ["export %s=%s" % (k, shlex.quote(str(v))) for k, v in env.items()]
        lines += ["cd %s || exit 1" % shlex.quote(cwd), line]
        return ("\n".join(lines) + "\n").encode("utf-8")

    @staticmethod
    def _caller() -> str:
        """Who starts a job from here: this user, on this machine."""
        try:
            return "%s@%s" % (getpass.getuser(), platform.node())
        except (OSError, KeyError, ImportError):  # a user with no name
            return "@" + platform.node()

    def _note(self, word: str, value: str) -> str:
        """A line of a job's script that says something of it and does nothing."""
        return "rem %s %s" % (word, self._cmd_text(value)) if self.windows else "# %s %s" % (word, value)

    def _scripts(self, sftp, jobs: Iterable[str]) -> Dict[str, str]:
        """``{job: its script}`` of each of *jobs* that is there still."""
        found = {}
        for job in jobs:
            with contextlib.suppress(FileNotFoundError), sftp.open(self.path(self._JOBS, job), "rb") as f:
                found[job] = f.read().decode("utf-8", "replace")
        return found

    def _noted_jobs(self, sftp) -> List[str]:
        """The jobs with a script there, whether they run or were left behind."""
        try:
            return [e.filename for e in sftp.listdir_attr(self.path(self._JOBS)) if e.filename.endswith((".cmd", ".sh"))]
        except FileNotFoundError:
            return []

    def _shell(self, script: str) -> str:
        """The line that runs a job's *script* and answers its exit code."""
        if not self.windows:
            return "sh %s" % shlex.quote(script)
        script = script.replace("/", "\\")
        if re.fullmatch(r"[A-Za-z0-9_:.\\-]+", script):
            return script + self._ending
        # It writes to this very output: what passes through PowerShell's own pipeline is read as text and told anew.
        line = self._powershell(
            "$how = New-Object Diagnostics.ProcessStartInfo 'cmd.exe', %s\n"
            "$how.UseShellExecute = $false\n"
            "$job = [Diagnostics.Process]::Start($how); $job.WaitForExit(); exit $job.ExitCode"
            % self._quoted('/d /s /c ""%s""' % script)
        )
        return line + self._ending

    def _kill(self, script: str) -> None:
        """End a command that is still running, with everything it started: closing the connection does not.

        Raises:
            RuntimeError: Some of it still runs.
        """
        _out, err, code = self._ask(self._END_WINDOWS, self._END, script=script)
        if code:
            raise RuntimeError("the job was not ended on %s: %s" % (self.client.host, err or "exit code %s" % code))


class RemoteWorkspace(_RemoteWorkspaceInternal):
    """A folder on another machine: files sent there, commands run in it, results fetched.

    Parameters:
        client: The connection (:class:`SSHClient`); connected on first use.
        root: The folder, absolute on the host, made on first use. Everything a job is sent, its temp
            files included, stays inside.
        env: Environment every command gets. ``{root}`` in a value is the folder.
        programs: ``{name: path on the host}``; ``{name}`` in a command is that program, ``{root}`` the folder.

    Example:
        >>> with RemoteWorkspace.named("render-box") as remote:
        ...     remote.send("O:/project", "project", exclude=["*.pyc", ".git"])
        ...     remote.run(["{python}", "bake.py"], cwd="project")
        ...     remote.fetch("project/maps", "O:/project/maps", include=["*.exr"])
    """

    #: The settings file (:class:`UserConfig`, package ``pythontk``) naming the machines :meth:`named` opens.
    HOSTS = "remote_hosts"
    #: The folder :meth:`send_packages` keeps its versions in, and what of a package no job reads.
    PACKAGES = "packages"
    SKIP_CODE = ("__pycache__", "*.pyc", ".git", "temp_tests")

    def __init__(
        self,
        client: SSHClient,
        root: str,
        env: Optional[Mapping[str, Any]] = None,
        programs: Optional[Mapping[str, str]] = None,
    ):
        self.client = client
        self.root = root.replace("\\", "/").rstrip("/")
        self.env = dict(env or {})
        self.programs = dict(programs or {})
        self._windows = None
        self._ending = ""

    @classmethod
    def hosts(cls) -> Dict[str, Dict[str, Any]]:
        """The machines this user has named: ``{name: settings}``.

        A machine's settings: ``host`` and ``root``, and where they apply ``user``, ``port``, ``env``, ``programs``
        and ``password_file`` (:meth:`Credentials.read_secure_string`; without one, the user's SSH keys, then the
        credential store's entry named as the host is).
        """
        return UserConfig.load_file(UserConfig.path_for(cls.HOSTS, "pythontk"))

    @classmethod
    def settings_path(cls) -> str:
        """The file :meth:`hosts` reads, where a person names a machine."""
        return str(UserConfig.path_for(cls.HOSTS, "pythontk"))

    @classmethod
    def named(cls, name: str) -> "RemoteWorkspace":
        """The machine *name* of :meth:`hosts`.

        Raises:
            KeyError: No such machine; the message says where to name one.
        """
        hosts = cls.hosts()
        if name not in hosts:
            raise KeyError(
                "No machine is named %r in %s (named there: %s)"
                % (name, UserConfig.path_for(cls.HOSTS, "pythontk"), ", ".join(sorted(hosts)) or "none")
            )
        own = hosts[name]
        secret = own.get("password_file")
        client = SSHClient(
            own["host"],
            user=own.get("user"),
            password=Credentials.read_secure_string(secret) if secret else None,
            use_secure_store=not secret,
            port=int(own.get("port", 22)),
        )
        return cls(client, own["root"], env=own.get("env"), programs=own.get("programs"))

    def __enter__(self) -> "RemoteWorkspace":
        self.client.connect()
        return self

    def __exit__(self, *_exc) -> None:
        self.client.disconnect()

    @property
    def windows(self) -> bool:
        """Whether the host runs Windows (asked once)."""
        if self._windows is None:
            # Read by cmd, PowerShell and sh alike, whichever the host's SSH server runs commands in.
            said = self.client.execute("echo %OS% $env:OS")[0]
            self._windows = "Windows_NT" in said
            if self._windows and "$env:OS" not in said:
                self._ending = "; exit $LASTEXITCODE"
        return self._windows

    def path(self, *parts: str) -> str:
        """The host's path of *parts* in the workspace; an absolute one stays as it is."""
        whole = self.root
        for part in (p.replace("\\", "/") for p in parts if p):
            whole = part if re.match(r"[A-Za-z]:/", part) else posixpath.join(whole, part)
        return posixpath.normpath(whole)

    def _expand(self, text: str) -> str:
        for name, value in dict(self.programs, root=self.root).items():
            text = text.replace("{%s}" % name, value)
        return text

    # ------------------------------------------------------------------ one file
    def read(self, path: str) -> str:
        """The text of one file on the host. Raises FileNotFoundError when there is none."""
        with self.client.sftp() as sftp, sftp.open(self.path(path), "rb") as f:
            return f.read().decode("utf-8")

    def write(self, path: str, text: str) -> str:
        """Write one text file on the host, whole or not at all, its folder made; returns its path there."""
        target = self.path(path)
        with self.client.sftp() as sftp:
            self._make_folder(sftp, posixpath.dirname(target))
            part = f"{target}.{secrets.token_hex(4)}.part"  # no other writer's, and no file a person named
            try:
                self._write(sftp, part, text.encode("utf-8"))
                sftp.posix_rename(part, target)
            except BaseException:
                with contextlib.suppress(Exception):
                    sftp.remove(part)
                raise
        return target

    def exists(self, path: str) -> bool:
        """Whether the host has this file or folder."""
        with self.client.sftp() as sftp:
            try:
                sftp.stat(self.path(path))
                return True
            except OSError:
                return False

    # ------------------------------------------------------------------ send
    def send(
        self,
        source: Union[str, os.PathLike, Mapping[str, Union[str, os.PathLike]]],
        to: str = "",
        include: Sequence[str] = (),
        exclude: Sequence[str] = ("__pycache__", "*.pyc", ".git"),
        stays: Sequence[str] = (),
    ) -> RemoteCopy:
        """Bring *to* on the host in line with *source*: every file the host holds otherwise travels, whatever changed it
        there (a job that failed, another source sent into the same folder, a person), and no other does.

        A file brought there before, by a send or by coming back (:meth:`fetch`'s *since*), and in the source no more is
        removed there; any other file a job made there stays.

        Parameters:
            source: A folder, whose contents go into *to*, or one file; or several, sent as one, by their place in *to*
                (``{"": "O:/project", "lib/kit": "O:/kit"}``; a file's place may end with its own name).
            to: The folder in the workspace.
            include: Patterns a file has to fit one of, by its path in *to* or any name along it (none: every file).
            exclude: Patterns that leave a file or a whole folder out.
            stays: Patterns of files a job changes for its own machine alone: the host's is sent over only once the
                source's changes.
        """
        places, key, folder = self._places(source), self._key, self.path(to)
        found, paths = self._scan(places, exclude)
        wanted, own, record = _Patterns(include), _Patterns(stays), self._record(folder)
        files = {rel: v for rel, v in found.items() if not include or wanted.fits(rel)}
        here = {key(rel): v for rel, v in found.items()}
        with self.client.sftp() as sftp:
            for needed in (folder, self.path(self._SENT), self.path(self._TEMP)):
                self._make_folder(sftp, needed)
            before = self._read_json(sftp, record)
            held = {key(rel): v for rel, v in self._listing(sftp, folder).items()}
            changed = {
                rel: paths[rel]
                for rel, v in files.items()
                if held.get(key(rel)) != v and not (key(rel) in held and before.get(rel) == v and own.fits(rel))
            }
            gone = [r for r in before if key(r) in held and key(r) not in here and self._is_gone(self._from(places, r))]
            if changed:  # no version yet, so a send that breaks off leaves none told wrong and none unknown
                self._write(sftp, record, json.dumps({**before, **dict.fromkeys(changed)}).encode("utf-8"))
            self._clear(sftp, folder, places, gone)
            self._as_brought(self._bring(sftp, folder, changed), changed, files, here)
            after = {**{rel: v for rel, v in before.items() if key(rel) in held and rel not in gone}, **files}
            if changed or after != before:
                self._write(sftp, record, json.dumps(after).encode("utf-8"))
        for rel in gone:
            held.pop(key(rel), None)
        held.update({key(rel): files[rel] for rel in changed})
        size = sum(files[rel][0] for rel in changed)
        return RemoteCopy(folder, list(changed), sorted(gone), len(files) - len(changed), size, files, held, here)

    def send_version(
        self,
        source: Union[str, os.PathLike, Mapping[str, Union[str, os.PathLike]]],
        to: str,
        exclude: Sequence[str] = ("__pycache__", "*.pyc", ".git"),
    ) -> RemoteCopy:
        """Bring *source* into a folder of its own in *to*, one no later send changes: for the code a job reads as long
        as it runs, while others send theirs. :meth:`send`'s one folder is every sender's.

        The folder is named by what it holds (``to/5f0c...``, the answer's ``path``), so the same files are sent once.
        What another version there holds is copied from it, there; only the rest travels. One a job changed or added a
        file in is that job's (*exclude*'s left out, what Python keeps of its code): the next send makes another. A version goes once no live job names it (:meth:`run`'s *uses*, or its path
        anywhere in the job) and nothing asked for it in an hour.

        Parameters:
            source: A folder, whose contents the version holds, or several by their place in it, as :meth:`send`'s.
            to: The folder in the workspace the versions stand in, theirs alone.
            exclude: Patterns that leave a file or a whole folder out.
        """
        folder = self.path(to)
        found, paths = self._scan(self._places(source), exclude)
        name = hashlib.sha1(json.dumps(sorted(found.items())).encode("utf-8")).hexdigest()[:12]
        here = {self._key(rel): v for rel, v in found.items()}
        with self.client.sftp() as sftp:
            for needed in (folder, self.path(self._TEMP)):
                self._make_folder(sftp, needed)
            own, held, whole = self._own_version(sftp, folder, name, here, _Patterns(exclude))
            target, there = folder + "/" + own, held.get(own, {})
            if not whole:
                self._copy(sftp, folder, own, held, found)
                there = {self._key(rel): v for rel, v in self._listing(sftp, target).items()}
            changed = {rel: paths[rel] for rel, v in found.items() if there.get(self._key(rel)) != v}
            if changed:
                self._as_brought(self._bring(sftp, target, changed), changed, found, here)
            self._asked_for(sftp, [target])
            if not whole:
                with contextlib.suppress(OSError):  # clutter, the next one's to clear
                    self._drop_versions(sftp, folder)
        there.update({self._key(rel): found[rel] for rel in changed})
        size = sum(found[rel][0] for rel in changed)
        return RemoteCopy(target, list(changed), [], len(found) - len(changed), size, found, there, here)

    def send_packages(self, roots: Mapping[str, Union[str, os.PathLike]]) -> str:
        """Bring Python packages there as they are now, for one job to import; returns the folder that holds them, that
        job's to its end (:meth:`send_version`).

        Parameters:
            roots: ``{package: the folder here that holds it}`` (:meth:`pythontk.HandoffBridge.package_roots`).
        """
        packages = {package: os.path.join(os.fspath(root), package) for package, root in roots.items()}
        return self.send_version(packages, self.PACKAGES, exclude=self.SKIP_CODE).path

    def _record(self, folder: str) -> str:
        """Where the host keeps ``{relative path: [size, modified]}`` of what was brought into *folder*, whatever the
        source: which of its files are no job's own."""
        return self.path(self._SENT, hashlib.sha1(folder.encode("utf-8")).hexdigest()[:16] + ".json")

    @staticmethod
    def _is_gone(path: Optional[str]) -> bool:
        """Whether a source has *path* no more; it still has what a pattern leaves out."""
        return path is not None and not os.path.lexists(path)

    @classmethod
    def _clear(cls, sftp, folder: str, places: Mapping[str, str], gone: Sequence[str]) -> None:
        """Remove the files *gone*, and each folder that empties there and is here no more."""
        emptied = set()
        for rel in gone:
            with contextlib.suppress(OSError):  # a job, or a person, removed it there
                sftp.remove(folder + "/" + rel)
            while "/" in rel:
                rel = rel.rpartition("/")[0]
                emptied.add(rel)
        for rel in sorted(emptied, key=len, reverse=True):
            if cls._is_gone(cls._from(places, rel)):
                with contextlib.suppress(OSError):  # it holds what a job made
                    sftp.rmdir(folder + "/" + rel)

    def _as_brought(self, brought: Mapping[str, List[int]], changed: Dict[str, str], files: Dict, here: Dict) -> None:
        """Correct what a send listed by what :meth:`_bring` *brought*: a file may be gone since, or written further."""
        for rel in [rel for rel in changed if rel not in brought]:
            del changed[rel], files[rel]
        files.update(brought)
        here.update({self._key(rel): v for rel, v in brought.items()})

    def _bring(self, sftp, folder: str, paths: Mapping[str, str]) -> Dict[str, List[int]]:
        """Bring files there (``{path in folder: its path here}``); returns ``{path: [size, modified]}`` of each as it
        was brought. One gone from here since it was listed is not among them."""
        # Windows' tar reads names by the machine's own code page, and fails on one that page cannot spell.
        alone = [rel for rel in paths if self.windows and not rel.isascii()]
        packed = [rel for rel in paths if rel not in set(alone)] if alone else list(paths)
        brought = self._unpack(sftp, folder, {rel: paths[rel] for rel in packed}) if packed else {}
        for rel in alone:
            target = folder + "/" + rel
            self._make_folder(sftp, posixpath.dirname(target))
            CancelScope.check()
            try:
                modified = int(os.stat(paths[rel]).st_mtime)
                sftp.put(paths[rel], target)
            except FileNotFoundError:
                continue
            sftp.utime(target, (modified, modified))
            brought[rel] = [sftp.stat(target).st_size, modified]
        return brought

    def _unpack(self, sftp, folder: str, paths: Mapping[str, str]) -> Dict[str, List[int]]:
        """:meth:`_bring`, as one archive."""
        packed, brought = self.path(self._TEMP, uuid.uuid4().hex + ".tar"), {}
        try:
            with sftp.open(packed, "wb") as f:
                f.set_pipelined(True)
                # Written in large blocks (each write is a round trip's worth of packets), lightly packed: a scene or
                # code is mostly text, and the link is the slow part.
                with io.BufferedWriter(_Raw(f), 1 << 20) as out:
                    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=1) as pack:
                        with tarfile.open(fileobj=pack, mode="w|", dereference=True) as tar:
                            for rel, path in paths.items():
                                with contextlib.suppress(FileNotFoundError), open(path, "rb") as file:
                                    info = tar.gettarinfo(arcname=rel, fileobj=file)
                                    info.mode |= stat.S_IWUSR  # a job there may write over its own copy
                                    tar.addfile(info, _Checked(file))
                                    brought[rel] = [info.size, int(info.mtime)]
            # Windows' own tar, never one a shell found first (Git's reads "C:" as a machine's name).
            _out, err, code = self._ask(
                r'& "$env:SystemRoot\System32\tar.exe" -xf <packed> -C <folder>; exit $LASTEXITCODE',
                "tar -xf <packed> -C <folder>",
                packed=packed.replace("/", "\\") if self.windows else packed,
                folder=folder.replace("/", "\\") if self.windows else folder,
            )
            if code:
                raise RuntimeError("Unpacking on %s failed: %s" % (self.client.host, err or "exit code %s" % code))
        finally:
            with contextlib.suppress(OSError):
                sftp.remove(packed)
        return brought

    # ------------------------------------------------------------------ run
    def run(
        self,
        command: Union[str, Sequence[str]],
        cwd: str = "",
        env: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
        on_output: Optional[Callable[[str], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
        screen: bool = False,
        uses: Sequence[str] = (),
    ) -> int:
        """Run *command* on the host and return its exit code.

        Stopped here (Ctrl+C, *timeout*, *should_stop*, an error in *on_output*), it is ended there too, with all it
        started.

        Parameters:
            command: A list of arguments (quoted for the host; on Windows none may hold a line break), or a line of the
                host's own shell.
            cwd: The folder in the workspace it runs in.
            env: Environment beside the workspace's own; its temp folder is the workspace's unless named here.
            timeout: Seconds it may take.
            on_output: Called with each piece of output (default: written to this console).
            should_stop: Asked a few times a second while it runs; once true, it is ended.
            screen: Windows: run it in the session of whoever is signed in there, for a program that opens a window. A
                connection has no screen, and Direct3D shows nothing without one (an engine's editor ends at its first
                window). The command itself shows no console; what it opens is on that person's screen unless it hides
                it (``AppLauncher.run(hidden=True)``). No one signed in: it says so and returns 1.
            uses: The folders in the workspace it works with. One of :meth:`send_version` is kept while it runs, and an
                hour after; :meth:`end_lost` finds the job by any of them.

        Raises:
            ValueError: *screen* on a host that is no Windows.
            TimeoutError: It took longer than *timeout*.
            InterruptedError: *should_stop* ended it.
            ConnectionError: The connection dropped. The job is ended over a new one; where there is none to be had it
                may run on, and :meth:`jobs` lists it.
        """
        temp = self.path(self._TEMP)
        native = temp.replace("/", "\\") if self.windows else temp
        values = {"TMPDIR": native, "TEMP": native, "TMP": native}
        # What is big goes here too, not where that machine keeps its own.
        values[TempArtifacts.LARGE_ROOT_ENV_VAR] = native + ("\\" if self.windows else "/") + "ptk"
        values.update(self.env)
        values.update(env or {})
        values = {k: self._expand(str(v)) for k, v in values.items()}
        command = self._expand(command) if isinstance(command, str) else [self._expand(str(a)) for a in command]
        if screen and not self.windows:
            raise ValueError("a job is given the signed-in person's screen on Windows alone")
        script = self.path(self._JOBS, uuid.uuid4().hex + (".cmd" if self.windows else ".sh"))
        uses = [self.path(folder) for folder in uses]
        text = self._script(command, self.path(cwd), values, screen, uses)
        with self.client.sftp() as sftp:
            for needed in (self.path(cwd), self.path(self._JOBS), temp):
                self._make_folder(sftp, needed)
            self._write(sftp, script, text)
            if screen:
                self._write(sftp, script + ".ps1", self._ON_SCREEN.encode("ascii"))
        try:
            code = self.client.execute(
                self._shell(script),
                stream=True,
                timeout=timeout,
                on_output=on_output or self._print,
                should_stop=should_stop,
            )
        except BaseException as e:
            try:
                self._kill(script)
                self._forget(script, uses)
            except Exception as why:  # the caller hears what stopped it; the job stays listed while it runs
                _log.warning("%s may still run on %s: %s", posixpath.basename(script), self.client.host, why)
            if timeout is not None and isinstance(e, (socket.timeout, TimeoutError)):
                raise TimeoutError("%s ran longer than %ss on %s" % (command, timeout, self.client.host)) from e
            raise
        self._forget(script, uses)
        return code

    def jobs(self) -> List[str]:
        """The jobs :meth:`run` started here that still run, by id: one listed while no caller of yours waits on it lost
        its caller (a closed terminal, a dropped connection)."""
        with self.client.sftp() as sftp:
            names = set(self._noted_jobs(sftp))
        out, _err, code = self._ask(self._LIVE_WINDOWS, self._LIVE, folder=self.path(self._JOBS)) if names else ("", "", 0)
        return sorted(names if code else names & set(out.split()))  # a host that will not say: every one it may run

    def stop(self, job: str) -> None:
        """End one of :meth:`jobs`, with all it started, and forget it. Only what that job started is touched.

        Raises:
            ValueError: No such job runs.
            RuntimeError: Some of it still runs; it stays listed.
        """
        if job not in self.jobs():
            raise ValueError("%s has no job %r" % (self.client.host, job))
        script = self.path(self._JOBS, job)
        self._kill(script)
        self._forget(script)

    def end_lost(self, folder: str) -> List[str]:
        """End each job this user started from this machine that works in *folder* (:meth:`run`'s *uses*), and forget it:
        for a caller that knows no other of its own is at work there (it holds the folder's turn), so such a job lost
        its caller and would go on writing into what is sent next. Returns their ids.

        Raises:
            RuntimeError: One will not end, or someone else's runs there (it is named, and left alone).
        """
        note, mine, ended = self._note("uses", self.path(folder)), self._note("from", self._caller()), []
        with self.client.sftp() as sftp:
            scripts = {job: text.splitlines() for job, text in self._scripts(sftp, self._noted_jobs(sftp)).items()}
        there = {job: lines for job, lines in scripts.items() if note in lines}
        running = set(self.jobs()) if there else set()
        for job, lines in there.items():
            if mine not in lines and job in running:
                by = next((line for line in lines if line.startswith(self._note("from", ""))), "").split(" ", 2)[-1]
                raise RuntimeError("a job of %s works in %s on %s (%s)" % (by, folder, self.client.host, job))
        for job in [job for job, lines in there.items() if mine in lines]:
            script = self.path(self._JOBS, job)
            if job in running:
                self._kill(script)
                ended.append(job)
            self._forget(script)
        return ended

    def _forget(self, script: str, uses: Sequence[str] = ()) -> None:
        """Remove what an ended job left. What will not go is clutter, and never costs the job's own result. The
        versions it *uses* are its caller's a while longer: what it wrote there, its next job."""
        with contextlib.suppress(OSError), self.client.sftp() as sftp:
            self._asked_for(sftp, uses)  # while the job is listed still
            for path in (script, *(script + ending for ending in self._BESIDE)):
                with contextlib.suppress(OSError):
                    sftp.remove(path)

    @staticmethod
    def _print(text: str) -> None:
        sys.stdout.write(text)
        sys.stdout.flush()

    # ------------------------------------------------------------------ fetch
    def fetch(
        self,
        source: str,
        to: Union[str, os.PathLike],
        include: Sequence[str] = (),
        since: Optional[RemoteCopy] = None,
        exclude: Sequence[str] = (),
        prepare: Optional[Callable[[str], None]] = None,
        once: bool = False,
    ) -> RemoteFiles:
        """Bring what *source* holds on the host into the local folder *to*; a file already the same stays. All of it
        comes before any of it takes its place, so a fetch that fails leaves this side as it was.

        Parameters:
            source: A folder in the workspace, or one file.
            include: Patterns, as :meth:`send`'s.
            since: What a :meth:`send` of *to* brought there (or of a folder *to* stands in): only what the host made or
                changed after it comes back, and the next send knows it as shared: not sent again, and removed there once
                it is gone here.
            exclude: Patterns that leave a file or a whole folder there, as :meth:`send`'s.
            prepare: Called with each file brought, under a name of its own beside its place, before it takes it: what
                it changes in the file is what arrives.
            once: With *since*: *source* was one job's own, never sent to again. What the job made or changed is written
                over whatever stands here, as a run here writes it, and nothing is noted for a next send.

        Returns:
            The local paths of every file it holds (with *since*: that came back), those already here included. With
            *since*, its ``removed`` names what was sent and stands there no more.

        Raises:
            FileExistsError: With *since* and not *once*, a file changed on both machines after the send, as this fetch
                ran included.
            PermissionError: A file here is read-only, or a program holds it open.
            ValueError: The host names a file that would land outside *to*; nothing is brought.
        """
        path, to, key, at = self.path(source), os.path.abspath(os.fspath(to)), self._key, ""
        left, wanted, removed = _Patterns(exclude), _Patterns(include), []

        def asked(rel: str) -> bool:
            return not left.fits(rel) and (not include or wanted.fits(rel))

        def local(rel: str) -> str:
            parts = rel.split("/")
            if {"", ".", ".."} & set(parts) or (os.name == "nt" and re.search(r"[\\:]", rel)):
                raise ValueError(f"{self.client.host} names a file that would land outside {to}: {rel!r}")
            return os.path.join(to, *parts)

        def refuse_both() -> None:
            both = [] if once else [r for r, v in entries.items() if self._stands(local(r)) not in (None, v, since.here.get(key(at + r)))]
            if both:
                raise FileExistsError(
                    "changed here while the job ran, so its own were left on %s (%s): %s"
                    % (self.client.host, path, ", ".join(sorted(both)))
                )

        with self.client.sftp() as sftp:
            info = sftp.stat(path)
            whole = stat.S_ISDIR(info.st_mode)
            if whole:
                there = self._listing(sftp, path)
            else:
                path, name = posixpath.split(path)
                there = {name: [info.st_size, int(info.st_mtime)]}
            entries = {rel: v for rel, v in there.items() if asked(rel)}
            if since is not None:
                at = "" if path == since.path else posixpath.relpath(path, since.path) + "/"  # its place in what was sent
                entries = {rel: v for rel, v in entries.items() if since.held.get(key(at + rel)) != v}
                refuse_both()
                if whole:
                    names = {key(rel) for rel in there}
                    sent = (rel[len(at) :] for rel in since.files if rel.startswith(at))
                    removed = [r for r in sent if key(r) not in names and asked(r) and self._stands(local(r))]
            # One job's own always comes: a file here of its size and second is the one it is written over.
            coming = {rel: local(rel) for rel, v in entries.items() if once or self._stands(local(rel)) != v}
            parts: Dict[str, str] = {}
            try:
                for rel, target in coming.items():
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    CancelScope.check()

                    def bring(part: str, rel: str = rel) -> None:
                        modified = entries[rel][1]
                        sftp.get(path + "/" + rel, part)
                        os.utime(part, (modified, modified))
                        if prepare is not None:
                            prepare(part)

                    parts[target] = FileUtils.atomic_write(target, bring, promote=False)
                if since is not None:
                    refuse_both()  # again: a map takes minutes to come, and a person works on here
                self._put_in_place(parts)
            finally:
                for part in parts.values():
                    with contextlib.suppress(OSError):
                        os.remove(part)
            if since is not None and entries and not once:
                record = self._record(since.path)
                try:
                    shared = {**self._read_json(sftp, record), **{at + rel: v for rel, v in entries.items()}}
                    self._write(sftp, record, json.dumps(shared).encode("utf-8"))
                except OSError as why:  # they are here all the same; one deleted here later only stays there
                    _log.warning("what came back from %s was not noted there: %s", self.client.host, why)
        return RemoteFiles(map(local, entries), removed)

    @staticmethod
    def _put_in_place(parts: Mapping[str, str]) -> None:
        """Replace each file by its part (``{file: part}``): all of them, or none where one will not be replaced."""
        for target in parts:
            if os.path.exists(target) and not os.access(target, os.W_OK):
                raise PermissionError(errno.EACCES, "read-only, so not written over", target)
        aside, placed = {}, []
        try:
            for target, part in parts.items():
                if os.path.lexists(target):
                    was = f"{target}.{secrets.token_hex(4)}.was.part"
                    FileUtils.replace_file(target, was)
                    aside[target] = was
                FileUtils.replace_file(part, target)
                placed.append(target)
        except BaseException:
            for target in placed:
                if target not in aside:
                    with contextlib.suppress(OSError):
                        os.remove(target)
            for target, was in aside.items():
                with contextlib.suppress(OSError):
                    FileUtils.replace_file(was, target)
            raise
        for was in aside.values():
            with contextlib.suppress(OSError):
                os.remove(was)

    @staticmethod
    def _stands(path: str) -> Optional[List[int]]:
        """``[size, modified]`` of a file here, ``None`` for none."""
        try:
            info = os.stat(path)
        except OSError:
            return None
        return [info.st_size, int(info.st_mtime)]

    # ------------------------------------------------------------------ remove
    def remove(self, path: str) -> None:
        """Delete a file or a folder of the workspace on the host, with all in it (nothing when there is none), and the
        note of what was sent to it.

        Raises:
            ValueError: *path* is the workspace itself, or outside it.
        """
        folder = self.path(path)
        if not folder.startswith(self.root + "/"):
            raise ValueError("%s is not inside the workspace %s" % (folder, self.root))
        with self.client.sftp() as sftp:
            try:
                sftp.remove(folder)  # a file, or a link itself, never what it leads to
            except OSError:
                self._remove_tree(sftp, folder)
            with contextlib.suppress(OSError):
                sftp.remove(self._record(folder))

    def make_folder(self, path: str) -> str:
        """Make the folder *path* of the workspace on the host, one it has stays; returns its path there."""
        folder = self.path(path)
        with self.client.sftp() as sftp:
            self._make_folder(sftp, folder)
        return folder

    def remove_old(self, path: str, days: float) -> List[str]:
        """Delete what stands in the folder *path* and was last written more than *days* ago. Returns the names of what
        went: what a program there holds open, or another caller is removing, is a later call's."""
        with self.client.sftp() as sftp:
            try:
                entries = sftp.listdir_attr(self.path(path))
            except OSError:
                return []
        old, gone = [e.filename for e in entries if time.time() - (e.st_mtime or 0) > days * 86400], []
        for name in old:
            with contextlib.suppress(OSError):
                self.remove(path.rstrip("/") + "/" + name)
                gone.append(name)
        return gone

    @classmethod
    def _remove_tree(cls, sftp, folder: str) -> None:
        try:
            entries = sftp.listdir_attr(folder)
        except OSError:
            return
        for entry in entries:
            path = folder + "/" + entry.filename
            # A link is removed itself, never what it leads to.
            if stat.S_ISDIR(entry.st_mode) and not stat.S_ISLNK(sftp.lstat(path).st_mode):
                cls._remove_tree(sftp, path)
            else:
                sftp.remove(path)
        sftp.rmdir(folder)


class _Checked:
    """A file read to be sent, by a caller who may cancel meanwhile (:meth:`pythontk.CancelScope.check`)."""

    def __init__(self, file):
        self._file = file

    def read(self, size: int = -1) -> bytes:
        CancelScope.check()
        return self._file.read(size)


class _Raw(io.RawIOBase):
    """An SFTP file as a raw stream, so writes to it can be gathered into large ones."""

    def __init__(self, file):
        self._file = file

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        self._file.write(bytes(data))
        return len(data)

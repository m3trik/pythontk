# !/usr/bin/python
# coding=utf-8
"""RemotePaths -- one file's path as each of two machines has it.

Work sent to another machine (:class:`~pythontk.RemoteWorkspace`) reads the files at their places there, and names those
places in what it writes. This tells each path as the side that reads it has it, in a value or in a text file.
"""

from __future__ import annotations

import functools
import json
import locale
import os
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.tiled_path import TiledPath


class RemotePaths:
    """Folders (or single files) here, and where each stands on another machine.

    Parameters:
        pairs: ``(path here, path there)`` each. One inside another's folder is told as its own. Two spellings of one
            path here are a pair each, and the first is the one told.
        projects: ``{a folder here: the root here of the project that holds it}``, for :meth:`project_of`; a folder in
            none is left out.
        scratch: The folders here whose files are swept (:meth:`pythontk.TempArtifacts.root`), for :meth:`is_scratch`.

    Example:
        paths = RemotePaths([("C:/work/room", "M:/jobs/room-1")])
        paths.there("C:\\\\work\\\\room\\\\a.ma")   # 'M:/jobs/room-1/a.ma'
        paths.here("M:/jobs/room-1/a.ma")       # 'C:/work/room/a.ma'
    """

    #: The environment variable that names, to a script run on another machine, the file :meth:`write` made there.
    ENV = "PTK_REMOTE_PATHS"

    #: A quoted text, and the colon after one that is a document's key. One within another quoted text is that text's.
    _QUOTED = re.compile(r'(?<!\\)"((?:[^"\\\r\n]|\\.)*)"(\s*:)?')
    #: How a path from a root starts.
    _ROOTED = re.compile(r"(?:[A-Za-z]:)?[\\/]")
    #: Where a text states its own encoding, in its first lines.
    _STATED = re.compile(rb"(?:codeset|charset|coding)[\"']?\s*[:=]\s*[\"']?([\w-]+)", re.IGNORECASE)

    def __init__(self, pairs: Sequence[Tuple[str, str]], projects: Optional[Mapping[str, str]] = None, scratch: Sequence[str] = ()):
        self.pairs: List[Tuple[str, str]] = [(str(here), str(there)) for here, there in pairs]
        self.projects: Dict[str, str] = {self._folder(folder): root for folder, root in (projects or {}).items()}
        self.scratch: List[str] = list(scratch)

    @classmethod
    def of_run(cls) -> "RemotePaths":
        """In a script: the paths of the run it is in. On the machine that asked for the run, nothing to tell.

        For a file that names others and is no text (a binary scene): its script names each as :meth:`here` does before
        it saves. A text file is told on its way home (:meth:`file_here`).
        """
        told = os.environ.get(cls.ENV)
        if not told:
            return cls([])
        with open(told, encoding="utf-8") as f:
            return cls(**json.load(f))

    def write(self, path: str) -> str:
        """Write these paths to the file *path*, for :meth:`of_run` to read; returns *path*."""
        FileUtils.write_json(path, {"pairs": self.pairs, "projects": self.projects, "scratch": self.scratch})
        return path

    @staticmethod
    def _folder(path: str) -> str:
        return os.path.normcase(os.path.normpath(path))

    def project_of(self, path: str) -> Optional[str]:
        """The root here of the project that holds the file which is *path* there: no project stands on the other machine,
        and what a scene says of its files is spelled from its own. None for a file in no project."""
        return self.projects.get(self._folder(os.path.dirname(self.here(path))))

    def is_scratch(self, path: str) -> Optional[bool]:
        """Whether the file which is *path* there is scratch here, so that nothing may name it once the run is over;
        None for one that is no file from here."""
        here = self.here(path)
        return None if here == path else any(FileUtils.is_under(here, root) for root in self.scratch)

    @property
    def back(self) -> List[Tuple[str, str]]:
        """``(path there, path here)`` each, the longest first, the one here with forward slashes."""
        return [(there, spelled[0]) for there, spelled in self._spelled()]

    def _spelled(self) -> List[Tuple[str, List[str]]]:
        """:attr:`back`, with every spelling of the path here, the first one told first."""
        held: Dict[str, List[str]] = {}
        for here, there in self.pairs:
            held.setdefault(there, []).append(here.replace(os.sep, "/"))
        return sorted(held.items(), key=lambda pair: -len(pair[0]))

    def there(self, value: Any) -> Any:
        """*value* (a text, or a mapping or list of them) with each path here told as it is there."""
        return self.retold(value, sorted(self.pairs, key=lambda pair: -len(pair[0])))

    def here(self, value: Any) -> Any:
        """*value* with each path there told as it is here."""
        return self.retold(value, self.back)

    def file_here(self, path: str) -> None:
        """The text file at *path* with each path there told as it is here, as it spells its slashes and in its own
        encoding; a file with a zero byte near its start is no text and stays."""
        with open(path, "rb") as f:
            if b"\0" in f.read(8192):
                return
            f.seek(0)
            data = f.read()
        codec = self._codec(data) or "utf-8"
        words: Dict[bytes, bytes] = {}
        for there, spelled in self._spelled():
            here = next((h for h in spelled if self._fits(h, codec)), "")
            encoding = codec if here else "utf-8"
            for slash in ("/", "\\", "\\\\"):  # as is, Windows', and Windows' in a quoted string
                new = (here or spelled[0]).replace("/", slash).encode(encoding)
                for read in dict.fromkeys(e for e in (codec, "utf-8") if self._fits(there, e)):  # as this text spells it, and as UTF-8
                    words.setdefault(there.replace("/", slash).encode(read), new)
        # In one pass: what is told here is no place there, whatever it looks like.
        told = re.sub(b"|".join(map(re.escape, words)), lambda m: words[m.group()], data) if words else data
        if told != data:
            part = path + ".part"
            with open(part, "wb") as f:
                f.write(told)
            FileUtils.replace_file(part, path)

    def file_there(self, path: str, names: Optional[Mapping[str, str]] = None) -> None:
        """The text file at *path* with each path here told as it is there; any other file stays.

        Parameters:
            path: The file, written over.
            names: Tell only these quoted texts of it (:meth:`named`), and leave any other mention: what a record in the
                file says of where a thing came from.
        """
        text, encoding = self._text(path)
        told = self.there(text) if names is None else self._QUOTED.sub(lambda m: self._requoted(m, names), text)
        if told != text:
            with open(path, "wb") as f:
                f.write(told.encode(encoding))

    @classmethod
    def named(cls, path: str, folders: Sequence[str] = ()) -> Dict[str, str]:
        """``{what the text file at *path* says: the file or folder here it means}``: every quoted text of it that is a
        path from a root, as a scene's text or a JSON document spells one. A binary file names none, and a document's key
        that is no path from a root is a word of the document's own.

        Parameters:
            path: The file.
            folders: Where its relative names start, the first that has such a file; none are read without one. A path
                from a root that is gone is looked for there by what follows its ``//``, which is how one application
                parts a project's folder from the file's place in it.
        """
        starts = {folder: set(map(os.path.normcase, os.listdir(folder))) for folder in folders if os.path.isdir(folder)}
        names: Dict[str, str] = {}
        for said in dict.fromkeys(cls._said(m) for m in cls._QUOTED.finditer(cls._text(path)[0])):
            whole = os.path.expandvars(said) if "$" in said or "%" in said else said
            rooted = cls._ROOTED.match(whole)
            inside = whole.partition("//")[2] if rooted else whole
            found = None
            if starts and inside and not (rooted and TiledPath.tiles(whole)):
                found = next(filter(None, (cls._from(folder, held, inside) for folder, held in starts.items())), None)
            if found or rooted:
                names[said] = found or whole
        return names

    @staticmethod
    def _from(folder: str, held: Set[str], inside: str) -> Optional[str]:
        """The file *inside* names from *folder*, which has the names *held*; None where it has no such file."""
        parts = re.split(r"[\\/]+", inside)
        if len(parts) == 1 and os.path.normcase(inside) not in held and not TiledPath.has_token(inside):
            return None  # most of a scene's quoted texts: no file is asked for
        path = os.path.join(folder, *parts)
        return path if TiledPath.tiles(path) else None

    @classmethod
    def _text(cls, path: str) -> Tuple[str, str]:
        """The text of the file at *path* and its encoding; empty for a binary one."""
        with open(path, "rb") as f:
            data = f.read()
        encoding = "" if b"\0" in data[:8192] else cls._codec(data)
        return (data.decode(encoding), encoding) if encoding else ("", "utf-8")

    @classmethod
    def _codec(cls, data: bytes) -> str:
        """The encoding of a text's *data*: the one it states, else UTF-8, else this system's own; empty for none."""
        stated = cls._STATED.search(data[:1024])
        name = stated.group(1).decode("ascii") if stated else ""
        for encoding in ("cp" + name if name.isdigit() else name, "utf-8", locale.getpreferredencoding(False)):
            try:
                data.decode(encoding or "utf-8")
                return encoding or "utf-8"
            except (LookupError, UnicodeDecodeError):
                continue
        return ""

    @staticmethod
    def _fits(text: str, encoding: str) -> bool:
        try:
            text.encode(encoding)
        except UnicodeEncodeError:
            return False
        return True

    @classmethod
    def _said(cls, match: "re.Match[str]") -> str:
        """What the quoted text of *match* says; empty for a key that is no path from a root."""
        said = cls._unquoted(match.group(1))
        return "" if match.group(2) and not cls._ROOTED.match(said) else said

    @staticmethod
    def _unquoted(text: str) -> str:
        """What the quoted *text* says: its escapes read."""
        if "\\" not in text:
            return text
        try:
            return json.loads(f'"{text}"')
        except ValueError:  # an escape JSON has not
            return re.sub(r"\\(.)", r"\1", text)

    def _requoted(self, match: "re.Match[str]", names: Mapping[str, str]) -> str:
        """The quoted text of *match* naming its file's place there; as it was where it names none, or none there."""
        said = self._said(match)
        path = names.get(said)
        whole = os.path.normpath(path) if path else ""
        told = self.there(whole)
        if told == whole:
            return match.group(0)
        if said.endswith(("/", "\\")):  # a folder whose reader adds a name to it as it is
            told += "/"
        return '"' + told.replace("\\", "\\\\").replace('"', '\\"') + '"' + (match.group(2) or "")

    @staticmethod
    @functools.lru_cache(maxsize=32)
    def _any_of(folders: Tuple[str, ...]) -> "re.Pattern[str]":
        """A path under one of *folders*, whichever slashes spell it: a group for each of them, the one that holds it
        filled, and one for the rest of the path."""
        spelled = []
        for folder in folders:
            parts = [re.escape(part) for part in re.split(r"[\\/]+", folder) if part]
            lead = r"[\\/]{2,}" if re.match(r"[\\/]{2}", folder) else r"[\\/]" if folder.startswith("/") else ""
            spelled.append("(" + lead + r"[\\/]+".join(parts) + ")")
        name = r"(?:(?![A-Za-z]:[\\/])[^\\/:*?\"<>|\r\n'])+"  # up to the next path, in a list of them
        rest = rf"(?![\w.-])((?:[\\/]+{name})*)"
        return re.compile(f"(?:{'|'.join(spelled)}){rest}", re.IGNORECASE if os.name == "nt" else 0)

    @classmethod
    def retold(cls, value: Any, pairs: Sequence[Tuple[str, str]]) -> Any:
        """*value* with each path under a pair's first folder told under its second, wherever a text names one: under
        the first of *pairs* that holds it, once."""
        if isinstance(value, str):
            if not pairs:
                return value

            def told(match: "re.Match[str]") -> str:
                *held, rest = match.groups()
                new = next(new for (_old, new), found in zip(pairs, held) if found is not None)
                return new + re.sub(r"[\\/]+", "/", rest)

            return cls._any_of(tuple(old for old, _new in pairs)).sub(told, value)
        if isinstance(value, Mapping):
            return {k: cls.retold(v, pairs) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [cls.retold(v, pairs) for v in value]
        return value


__all__ = ["RemotePaths"]

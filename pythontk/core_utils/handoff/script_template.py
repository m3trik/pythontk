# !/usr/bin/python
# coding=utf-8
"""Generic on-disk script-template discovery + ``__KEY__`` rendering.

A small, reusable kit for "a folder of ``*.ext`` templates, each declaring which
*modes* it supports via a top-level tuple, with ``__KEY__`` placeholders substituted
at render time". It backs the app hand-off bridges (Maya / Blender / RizomUV render a
launch script per template) but knows nothing about FBX, DCCs, or Qt -- it is usable
for any "pick a template, fill in placeholders, hand the text to something" flow.

The mode-declaration field name is a parameter (default ``"BRIDGE_MODES"``) so the
on-disk template contract is the caller's to choose.

Qt-free and DCC-free.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.handoff.script_declaration import ScriptDeclaration
from pythontk.str_utils._str_utils import StrUtils


# The hand-off shapes, distinguished by *where the result lands*. THE mode
# vocabulary for the whole ecosystem -- every bridge (Blender / Maya / RizomUV /
# Marmoset / Substance) imports these rather than spelling the strings itself. They
# are an ON-DISK contract as much as a Python one: a template's ``BRIDGE_MODES`` tuple
# names them, so a second definition anywhere is a second dialect of a file format.
#
# Canonical one-way "send to the target app" mode: the payload goes out, the target
# opens it interactively, and nothing comes back.
SEND_TO = "send_to"

# "Run the target app headlessly and keep what it wrote" mode -- the blocking
# counterpart of :data:`SEND_TO`. A ``save_as`` template ends by writing ONE artifact
# (a native scene file) and the caller waits for it, so the deliverer judges the run by
# that file rather than by having launched something.
SAVE_AS = "save_as"

# "Run the target app headlessly and bring the result back into the HOST" mode. Like
# :data:`SAVE_AS` it blocks, but the artifact is not the deliverable -- it is an
# intermediate the bridge re-ingests (transfer the result onto the original scene
# objects, discard the scaffolding). What the artist gets is CHANGED HOST STATE, which
# is why this is a mode of its own rather than a ``save_as`` whose file happens to be
# read afterwards: naming the mechanism (``save_as``) in a panel tells the artist to go
# looking for a deliverable that does not exist.
#
# The target writes a new artifact the bridge reads back (mayatk's Blender lightmap
# bake returns a manifest of maps + UV layouts) -- mechanically a ``save_as`` run,
# judged by the file it creates; see
# :class:`~pythontk.core_utils.handoff.script_launch.ScriptRunDeliverer`.
ROUND_TRIP = "round_trip"

# Legacy on-disk spellings, folded to the canon when a template is PARSED. The mode
# tuple lives in template files -- including ones a user wrote against an older
# contract -- and an unrecognized mode does not raise: :meth:`template_modes` filters
# it out and silently falls back to the primary mode, so a stale spelling would turn a
# headless round trip into an interactive send with nothing pointing at the cause.
# Normalizing here keeps ONE value in code while still reading the old files.
_MODE_ALIASES: Dict[str, str] = {"roundtrip": ROUND_TRIP}

# Cache of compiled ``<FIELD> = (...)`` matchers, keyed by the declaration field name.
_MODE_FIELD_RE: Dict[str, "re.Pattern[str]"] = {}


class _ScriptTemplateInternal(object):
    """Internal helpers for ScriptTemplate."""

    @staticmethod
    def _mode_field_re(field: str) -> "re.Pattern[str]":
        """Return (memoized) the regex that matches ``<field> = ( ... )``.

        Parsed WITHOUT importing the template -- the file still carries raw ``__KEY__``
        placeholders that aren't valid Python pre-substitution.
        """
        rx = _MODE_FIELD_RE.get(field)
        if rx is None:
            rx = re.compile(rf"^\s*{re.escape(field)}\s*=\s*\(([^)]*)\)", re.MULTILINE)
            _MODE_FIELD_RE[field] = rx
        return rx

    #: A comment line, and what it says.
    _COMMENT = re.compile(r"^[ \t]*(?:#|//|--|;)[ \t]*(.*)$")
    _ROWS_LINE = re.compile(r"^[ \t]*(?:#|//|--|;)[ \t]*Rows:[ \t]*(.*)$", re.MULTILINE)
    #: A slot as a script spells one: ``__PACK_SPACING__``.
    _SLOT = re.compile(r"__([A-Z][A-Z0-9_]*)__")

    @staticmethod
    def _text(template_path) -> Optional[str]:
        """The script as it is written, or ``None`` where it cannot be read. A file saved
        in another encoding still reads: a declaration is ASCII, so a character that
        does not decode as UTF-8 (in a comment) is replaced. The mark some editors
        save before a UTF-8 file's first character is no part of its first line."""
        try:
            return Path(template_path).read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            return None

    @staticmethod
    def _values(text: str, field: str) -> Optional[Tuple[str, ...]]:
        """The strings *text* declares as ``<field> = (...)``, verbatim, or ``None``."""
        m = _ScriptTemplateInternal._mode_field_re(field).search(text)
        if not m:
            return None
        return tuple(item.strip().strip("'\"") for item in m.group(1).split(",") if item.strip())

    @staticmethod
    def _rows(text: str) -> List[Dict[str, Any]]:
        """Each ``Row:`` line of *text* that reads, a key's first."""
        rows: List[Dict[str, Any]] = []
        for line in ScriptTemplate._ROW_LINE.findall(text):
            row = ScriptTemplate._parse_row(line)
            if row is not None and all(r["key"] != row["key"] for r in rows):
                rows.append(row)
        return rows

    @staticmethod
    def _stated(word: str, values: List[str], tuple_of: bool = False) -> Any:
        """What *values* state for a header's *word*; a tuple may state no mode.

        Raises:
            ValueError: They state none, more than the word's one, or not one it takes.
        """
        if word == "Mode":
            modes = [mode for value in values for mode in value.replace(",", " ").split()]
            if not modes and not tuple_of:
                raise ValueError("Mode names no mode.")
            return list(ScriptTemplate.normalize_modes(modes))
        if len(values) > 1:
            raise ValueError(f"{word} takes one value, not {' '.join(values)!r}.")
        value = values[0] if values else ""
        if word == "Output":
            if value not in ScriptDeclaration.OUTPUTS:
                choices = " or ".join(f'"{choice}"' for choice in ScriptDeclaration.OUTPUTS)
                raise ValueError(f"Output is {choices}, not {value!r}.")
            return value
        if word == "Extension":
            if not value.startswith(".") or len(value) < 2:
                raise ValueError(f"Extension is a file's ending with its period (.json), not {value!r}.")
            return value
        if word == "Timeout":
            try:
                seconds = float(value)
            except ValueError:
                seconds = 0.0
            if not seconds > 0.0:
                raise ValueError(f"Timeout is a number of seconds, not {value!r}.")
            return seconds
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", value):
            raise ValueError(f"{word} is one name, not {' '.join(values)!r}.")
        return value


class ScriptTemplate(_ScriptTemplateInternal):
    """Discover on-disk script templates and render their ``__KEY__`` slots.

    A folder of ``*.ext`` templates, each declaring the modes it supports
    via a top-level tuple, with ``__KEY__`` placeholders substituted at
    render time. Reusable across every app the toolkit scripts.
    """

    #: The folder under the per-user config root that holds every app's own
    #: scripts, one sub-folder per app (:meth:`user_dir`).
    USER_SCRIPTS = "scripts"

    @staticmethod
    def user_dir(app: str) -> Path:
        """Where a person's own scripts for *app* live: one folder per app,
        unnamespaced, so a script written once shows in every host and in the
        standalone app (``<user config root>/scripts/<app>``, created on demand
        by whoever writes to it).

        Parameters:
            app: The target app's script collection, e.g. ``"marmoset"``.
        """
        from pythontk.core_utils.user_config import UserConfig

        return UserConfig.user_config_root() / ScriptTemplate.USER_SCRIPTS / app

    @staticmethod
    def search_dirs(builtin_dir, app: Optional[str] = None) -> Tuple[Path, ...]:
        """The folders a script is looked up in, first match winning: the
        person's own (:meth:`user_dir`, when *app* is given), then the shipped
        *builtin_dir*. So a user script shadows the built-in one of its name."""
        builtin = (Path(builtin_dir),) if builtin_dir else ()
        return ((ScriptTemplate.user_dir(app),) if app else ()) + builtin

    @staticmethod
    def _dirs(template_dirs) -> List[Path]:
        if isinstance(template_dirs, (str, Path)):
            return [Path(template_dirs)]
        return [Path(d) for d in template_dirs or ()]

    @staticmethod
    def list_templates(template_dirs, extension: str = ".py") -> List[Path]:
        """Return user-visible templates (skips ``_``-prefixed stems), by stem.

        *template_dirs* is one folder or an ordered sequence of them
        (:meth:`search_dirs`): a stem found in an earlier folder shadows the same
        stem in a later one, and a missing folder holds nothing.
        """
        found: Dict[str, Path] = {}
        for folder in ScriptTemplate._dirs(template_dirs):
            if not folder.is_dir():
                continue
            for p in folder.glob(f"*{extension}"):
                if not p.stem.startswith("_"):
                    found.setdefault(p.stem, p)
        return [found[stem] for stem in sorted(found)]

    @staticmethod
    def find(template_dirs, name: str, extension: str = ".py") -> Optional[Path]:
        """The template *name* resolves to in *template_dirs* (first folder that
        holds it), or ``None``."""
        for folder in ScriptTemplate._dirs(template_dirs):
            path = folder / f"{name}{extension}"
            if path.is_file():
                return path
        return None

    @staticmethod
    def source(
        template_dirs, name: Optional[str] = None, script=None, extension: str = ".py"
    ) -> Optional[str]:
        """The script a caller names: the template *name*, or *script*, a file or its text.

        Parameters:
            template_dirs: Where *name* is looked up (:meth:`find`).
            name: A template's name.
            script: A script's own text, or the path of a file that holds it.
            extension: The templates' file extension.

        Returns:
            The script's text, or ``None`` when neither is given.

        Raises:
            ValueError: Both are given.
            FileNotFoundError: No template is called *name*; the ones there are, are named.
        """
        if name and script:
            raise ValueError(f"Name a template ('{name}') or give a script, not both.")
        if name:
            path = ScriptTemplate.find(template_dirs, name, extension)
            if path is None:
                folders = ", ".join(map(str, ScriptTemplate._dirs(template_dirs)))
                stems = [p.stem for p in ScriptTemplate.list_templates(template_dirs, extension)]
                raise FileNotFoundError(f"'{name}{extension}' not found in {folders}. Available: {stems}")
        elif script is not None and os.path.isfile(script):
            path = Path(script)
        else:
            return script
        return path.read_text(encoding="utf-8")

    @staticmethod
    def tier(template_path, template_dirs) -> Optional[str]:
        """``"user"`` when *template_path* sits in the first of *template_dirs*
        and more than one is given (the person's own folder, by
        :meth:`search_dirs`' order), ``"builtin"`` for any other of them, else
        ``None``."""
        dirs = ScriptTemplate._dirs(template_dirs)
        parent = Path(template_path).parent.resolve()
        for i, folder in enumerate(dirs):
            if parent == folder.resolve():
                return "user" if i == 0 and len(dirs) > 1 else "builtin"
        return None

    @staticmethod
    def normalize_modes(modes: Optional[Sequence[str]]) -> Tuple[str, ...]:
        """Fold legacy on-disk spellings in *modes* to the canonical values.

        The one place :data:`_MODE_ALIASES` is applied, so a bridge that parses
        ``BRIDGE_MODES`` its own way (the Substance engine reads the file with
        :mod:`ast` rather than through :meth:`declared_modes`) folds the same
        spellings as everyone else instead of silently dropping a stale one to its
        primary mode. Non-strings are discarded; unknown strings pass through, since
        judging them belongs to the caller's ``allowed`` tuple.
        """
        return tuple(
            _MODE_ALIASES.get(mode, mode)
            for mode in (modes or ())
            if isinstance(mode, str)
        )

    @staticmethod
    def declared_values(template_path, field: str) -> Optional[Tuple[str, ...]]:
        """Return the strings a template declares via ``<field> = (...)``, VERBATIM.

        The reader of the spelling scripts had before their header lines
        (:meth:`declared`, which reads both): ``BRIDGE_MODES`` and, on a script that
        writes a file, ``BRIDGE_OUTPUT_EXT`` / ``BRIDGE_OUTPUT`` / ``BRIDGE_TIMEOUT``,
        so a template stays the one place its own contract is written down. Nothing is interpreted
        here -- in particular NOT the mode aliasing, which would corrupt any other
        field whose value happened to collide with a legacy mode spelling.

        ``None`` means the file declares nothing (or is unreadable) -- distinct from an
        empty tuple, and the distinction is the point: :meth:`template_modes` may assume
        a mode for an UNANNOTATED template, but must never override an explicit one.

        A file saved in another encoding still reads: a declaration is ASCII, so a
        character that does not decode as UTF-8 (in a comment) is replaced.
        """
        text = _ScriptTemplateInternal._text(template_path)
        return None if text is None else _ScriptTemplateInternal._values(text, field)

    @staticmethod
    def declared(template_path) -> ScriptDeclaration:
        """What a script says of itself (:class:`~pythontk.ScriptDeclaration`), read
        without running it, from the file as it is written.

        Its header is the comment lines above its first line of code (``#``, ``//``,
        ``--`` or ``;``), and a line of it that starts with one of the words states
        that one (``# Mode: round_trip``). A comment in the code that starts with a
        word is a comment; a ``Row:`` and a ``Rows:`` line read wherever they are, as
        scripts written before the header have them (:meth:`declared_rows`).

        A script written before the header states the first four as tuples
        (``ScriptDeclaration.OLD``), which read too. A header line wins, and a script
        that states one both ways, differently, is said. A line that does not read is
        said by its number and the rest still reads, so one typo never hides the
        script. A bridge says each when it runs the script.

        Weighed: inline script metadata (PEP 723, a ``# /// script`` block of TOML),
        the standard for a Python script's own declarations -- it is Python's alone,
        and these scripts are also Lua, JavaScript and MaxScript (``//``, ``--``,
        ``;``); its TOML needs a reader Python 3.9 lacks. So a word a line, in any
        comment.

        Returns:
            The declaration; every word ``None`` (no rows) for a script that says
            nothing or cannot be read. What could not be read is its ``problems``.
        """
        said = ScriptDeclaration()
        text = _ScriptTemplateInternal._text(template_path)
        if text is None:
            return said
        name = Path(template_path).name
        header = [word for word in ScriptDeclaration.words() if word not in ScriptDeclaration.ANYWHERE]
        where: Dict[str, int] = {}
        for number, line in enumerate(text.splitlines(), 1):
            if not line.strip():
                continue
            comment = _ScriptTemplateInternal._COMMENT.match(line)
            if comment is None:
                break  # its first line of code
            word, colon, value = comment.group(1).partition(":")
            if not colon or word not in header:
                continue
            if word in where:
                said.problems.append(f"{name}, line {number}: {word} is stated on line {where[word]} already, which is used.")
                continue
            try:
                said.state(word, _ScriptTemplateInternal._stated(word, value.split()))
            except ValueError as error:
                said.problems.append(f"{name}, line {number}: {error}")
                continue  # it states nothing: a later line, or the old tuple, still may
            where[word] = number
        for word, old in ScriptDeclaration.OLD.items():
            values = _ScriptTemplateInternal._values(text, old)
            if values is None:
                continue
            try:
                stated = _ScriptTemplateInternal._stated(word, list(values), tuple_of=True)
            except ValueError as error:
                said.problems.append(f"{name}: {old}: {error}")
                continue
            if word not in where:
                said.state(word, stated)
            elif said.stated(word) not in (None, stated):
                said.problems.append(f"{name}: its {word} line and its {old} disagree; the line is used.")
        said.rows = _ScriptTemplateInternal._rows(text)
        keys = (key.group(1) for line in _ScriptTemplateInternal._ROWS_LINE.findall(text) for key in map(ScriptTemplate._ROW_KEY.match, line.split()) if key)
        said.uses = list(dict.fromkeys(keys))
        return said

    #: The kinds a script's ``Row:`` line may declare (a parameter row's kinds).
    ROW_KINDS = ("bool", "int", "float", "str", "choice", "path", "file")
    #: ``Row:`` options and the row field each sets.
    _ROW_OPTIONS = {
        "min": "minimum",
        "max": "maximum",
        "step": "step",
        "decimals": "decimals",
        "choices": "choices",
        "tooltip": "tooltip",
        "section": "section",
        "placeholder": "placeholder",
    }
    _ROW_LINE = re.compile(r"^[ \t]*(?:#|//|--|;)[ \t]*Row:[ \t]*(.*)$", re.MULTILINE)
    _ROW_KEY = re.compile(r"^__([A-Z][A-Z0-9_]*)__$")
    #: One ``Row:`` token: an option is an UNQUOTED ``name=`` before its
    #: value; a value is double- or single-quoted (kept whole, backslashes
    #: and the other quote included) or bare. A token opening a quote it
    #: never closes matches nothing, so the line does not parse.
    _ROW_TOKEN = re.compile(
        r"""[ \t]*(?:(?P<name>[A-Za-z_][A-Za-z0-9_]*)=)?"""
        r"""(?:"(?P<dq>[^"]*)"|'(?P<sq>[^']*)'|(?P<bare>[^\s"'][^\s]*))"""
    )

    @staticmethod
    def declared_rows(template_path) -> List[Dict[str, Any]]:
        """The settings a script declares for itself, one header line each::

            # Row: __ITERATIONS__ int 4 "Iterations" min=1 max=64 tooltip="Passes."
            // Row: __SOFTEN__ bool on
            # Row: __MODE__ choice Fast "Mode" choices=Fast|Best

        A line is a comment (``#``, ``//``, ``--`` or ``;``) starting ``Row:``,
        then the row's ``__KEY__`` token, its kind (:attr:`ROW_KINDS`), an
        optional default and label, and ``option=value`` pairs (``min``,
        ``max``, ``step``, ``decimals``, ``choices`` split on ``|``,
        ``tooltip``, ``section``, ``placeholder``). So a script a person wrote
        shows its own rows in the panel that runs it, where a panel's registry
        knows only the built-in ones; the panel reads them without running the
        script. A line that does not parse is skipped (one typo never hides the
        script), as is a key's second declaration; a file saved in another
        encoding reads as :meth:`declared_values` reads it. An option is an unquoted
        ``name=value``; a quoted default or label holding ``=`` is the
        default or the label.

        Weighed: ``shlex`` (the header's first reader) -- it drops the quotes
        that tell a quoted ``"a=b"`` default from an ``a=b`` option, and its
        escapes eat a Windows path's backslashes; ``argparse`` / ``getopt``
        -- they parse ``--flag`` lists, not positional values followed by
        ``name=value`` pairs; a script's own docstring or a sidecar JSON --
        the header is the one place a person's script states its rows
        without running it. So one token pattern reads the line
        (:attr:`_ROW_TOKEN`).

        Returns:
            ``[{"key", "kind", "default", ...}, ...]`` in file order: a
            parameter row's fields (``AttributeSpec``'s), typed by the kind.
        """
        text = _ScriptTemplateInternal._text(template_path)
        return [] if text is None else _ScriptTemplateInternal._rows(text)

    @staticmethod
    def _parse_row(line: str) -> Optional[Dict[str, Any]]:
        """One ``Row:`` line's fields, or ``None`` when it does not parse."""
        tokens: List[Tuple[Optional[str], str]] = []  # (option name, value)
        line, pos = line.rstrip(), 0
        while pos < len(line):
            match = ScriptTemplate._ROW_TOKEN.match(line, pos)
            if match is None or match.end() == pos:
                return None
            value = next(v for v in match.group("dq", "sq", "bare") if v is not None)
            tokens.append((match.group("name"), value))
            pos = match.end()
            if pos < len(line) and not line[pos].isspace():
                return None  # a quote closed mid-token: no token of the line
        if len(tokens) < 2 or tokens[0][0] or tokens[1][0]:
            return None
        key = ScriptTemplate._ROW_KEY.match(tokens[0][1])
        kind = tokens[1][1]
        if not key or kind not in ScriptTemplate.ROW_KINDS:
            return None
        row: Dict[str, Any] = {"key": key.group(1), "kind": kind}
        rest = tokens[2:]
        default = rest.pop(0)[1] if rest and rest[0][0] is None else None
        try:
            for name, value in rest:
                if name is None:
                    row.setdefault("label", value)
                    continue
                field = ScriptTemplate._ROW_OPTIONS.get(name)
                if field is None:
                    return None
                if field == "choices":
                    row[field] = [c for c in value.split("|") if c]
                elif field in ("minimum", "maximum", "step"):
                    row[field] = int(value) if kind == "int" else float(value)
                elif field == "decimals":
                    row[field] = int(value)
                else:
                    row[field] = value
            row["default"] = ScriptTemplate._row_value(kind, default, row.get("choices"))
        except ValueError:
            return None
        ordered = {"key": row.pop("key"), "kind": row.pop("kind"), "default": row.pop("default")}
        ordered.update(row)
        return ordered

    @staticmethod
    def _row_value(kind: str, text: Optional[str], choices=None) -> Any:
        """*text* as a *kind* value; ``None`` gives the kind's empty value."""
        if kind == "bool":
            if text is None:
                return False
            word = text.lower()
            if word in ("1", "on", "true", "yes"):
                return True
            if word in ("0", "off", "false", "no"):
                return False
            raise ValueError(text)
        if kind == "int":
            return 0 if text is None else int(text)
        if kind == "float":
            return 0.0 if text is None else float(text)
        if kind == "choice" and text is None:
            return choices[0] if choices else ""
        return "" if text is None else text

    @staticmethod
    def declared_modes(
        template_path, field: str = "BRIDGE_MODES"
    ) -> Optional[Tuple[str, ...]]:
        """Return the MODES a template declares, legacy spellings folded to the canon.

        :meth:`declared_values` plus :meth:`normalize_modes` -- the strict read, used
        where a template's contract is non-negotiable (a script that has to write a
        specific artifact). ``None`` still means "declares nothing"; anything the alias
        table does not name passes through untouched, since deciding what is acceptable
        belongs to the bridge's ``allowed`` tuple, not to the reader.
        """
        if field == ScriptDeclaration.OLD["Mode"]:  # the header's line, or the tuple
            modes = ScriptTemplate.declared(template_path).modes
            return None if modes is None else tuple(modes)
        declared = ScriptTemplate.declared_values(template_path, field)
        return None if declared is None else ScriptTemplate.normalize_modes(declared)

    @staticmethod
    def template_modes(
        template_path,
        allowed: Sequence[str] = (SEND_TO,),
        field: str = "BRIDGE_MODES",
    ) -> Tuple[str, ...]:
        """Return the modes a template declares: its header's ``Mode`` line, or the
        ``<field> = (...)`` tuple of a script written before the header.

        Falls back to ``(allowed[0],)`` when the file is unreadable, declares no such
        field, or declares only values outside *allowed* -- so a custom template a user
        drops in unannotated still works with the bridge it was dropped into.
        """
        fallback = (allowed[0],) if allowed else (SEND_TO,)
        declared = ScriptTemplate.declared_modes(template_path, field)
        if declared is None:
            return fallback
        valid = tuple(mode for mode in declared if mode in allowed)
        return valid or fallback

    @staticmethod
    def list_template_modes(
        template_dirs,
        extension: str = ".py",
        allowed: Sequence[str] = (SEND_TO,),
        field: str = "BRIDGE_MODES",
    ) -> List[Tuple[str, str]]:
        """Return ``[(stem, mode), ...]`` for every (template, mode) pairing in
        *template_dirs* (one folder or an ordered sequence, :meth:`list_templates`)."""
        out: List[Tuple[str, str]] = []
        for path in ScriptTemplate.list_templates(template_dirs, extension):
            for mode in ScriptTemplate.template_modes(path, allowed, field):
                out.append((path.stem, mode))
        return out

    @staticmethod
    def child_path(path) -> str:
        """*path* as a rendered template hands it to the app it launches.

        Forward slashes (safe inside any string literal), and spelled so an app
        that opens files through the ANSI code page can open it: Maya said "File
        not found" for a payload under a folder that code page cannot hold (a
        Cyrillic name on cp1252), so such folders become their 8.3 names
        (:meth:`pythontk.AppLauncher.ansi_safe_path`; a no-op for every other path
        and off Windows).

        Parameters:
            path: A file or folder path, or ``None`` / ``""``.

        Returns:
            str: The path to substitute, or ``""`` for no path.
        """
        if not path:
            return ""
        from pythontk.core_utils.app_launcher import AppLauncher

        return str(AppLauncher.ansi_safe_path(str(path))).replace("\\", "/")

    @classmethod
    def import_text(cls, roots: Mapping[str, str]) -> str:
        """The lines that let a launched app import *roots*' packages, and nothing
        that lies beside them.

        A folder on the child's ``sys.path`` offers it everything the folder holds,
        and a pip folder holds what was built for the app that filled it: handed
        one, a Maya loaded Blender's numpy and failed. These lines answer for the
        named packages alone, and for a compiled one once: it cannot load twice in a
        process, and an application's own imports the scripts of its name.

        Parameters:
            roots: ``{package: the folder that holds it}``
                (:meth:`pythontk.HandoffBridge.package_roots`); one with no folder
                is left to the child.
        """
        held = {name: cls.child_path(root) for name, root in roots.items() if root}
        return (
            "import importlib.machinery, sys\n"
            "class _Toolkits:\n"
            f"    ROOTS = {held!r}\n"
            "    @classmethod\n"
            "    def find_spec(cls, name, path=None, target=None):\n"
            "        root = cls.ROOTS.get(name) if path is None else None\n"
            "        spec = importlib.machinery.PathFinder.find_spec(name, [root]) if root else None\n"
            "        if spec and (spec.origin or '').endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES)):\n"
            "            del cls.ROOTS[name]\n"
            "        return spec\n"
            "sys.meta_path.insert(0, _Toolkits)\n"
        )

    @staticmethod
    def render_template(template_path, context: Dict[str, str]) -> str:
        """Substitute ``__KEY__`` placeholders in *template_path* using *context*.

        Thin wrapper over :meth:`pythontk.StrUtils.replace_delimited` (``__``/``__``
        delimiters) so the substitution rule lives in one place.

        Strict UTF-8, unlike the declaration readers: a replaced character inside a
        string literal would run a wrong script.

        Raises:
            UnicodeDecodeError: The file is not saved as UTF-8.
        """
        text = Path(template_path).read_text(encoding="utf-8")
        return StrUtils.replace_delimited(text, context)

    @staticmethod
    def unresolved(text: str, comment: str = "#") -> List[str]:
        """The keys of the ``__KEY__`` slots a rendered script still holds, sorted: ones
        nothing gave a value.

        Parameters:
            text: The script, rendered.
            comment: What opens a comment in the script's language. A line of it is no
                code and may name a slot.

        Example:
            unresolved("n = __ITERATION__") --> ['ITERATION']
        """
        code = (line for line in text.splitlines() if not line.lstrip().startswith(comment))
        return sorted({key for line in code for key in ScriptTemplate._SLOT.findall(line)})

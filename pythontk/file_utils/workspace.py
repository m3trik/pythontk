# !/usr/bin/python
# coding=utf-8
"""Shared project-workspace model + ``workspace.mel`` codec.

A *workspace* is the ecosystem's project concept: a root directory plus named
file rules (``scene`` → ``scenes``, ``sourceImages`` → ``sourceimages``, …)
that say where each kind of file lives. Maya's ``workspace.mel`` marker file is
the on-disk serialization — despite the extension it is a flat, order-tolerant
rule store (``workspace -fr "rule" "path";`` lines) that Maya round-trips
losslessly *including rule names it does not recognize*, which makes it a
legitimate shared format rather than a Maya-only one: a single project folder
serves Maya (natively) and Blender (via ``blendertk``) at the same time.

Pure-Python mechanism only — **no** DCC import, per the pythontk charter
(mirrors ``file_utils.usd``: the dependency-free floor beneath the DCC
adapters). Three composable primitives:

- :func:`parse_workspace_mel` / :func:`write_workspace_mel` — the codec. The
  writer is merge-preserving: managed rules update their existing lines in
  place, unrecognized MEL (comments, variables, hand-written lines) survives
  verbatim, and an unchanged file is never rewritten.
- :class:`Workspace` — the model: root + rules, semantic directory resolution
  (rule → existing conventional folder → default), load/save/create,
  discovery (:meth:`Workspace.find`, :meth:`Workspace.find_containing`,
  :meth:`Workspace.for_scene` -- the one scene-to-project rule both DCCs
  share), and the permanent-file tree both DCCs write into
  (:meth:`Workspace.cache_dir`, ``movie_dir``, ``images_dir``,
  ``export_dir`` / ``export_path``, ``backup_dir``, ``relative`` /
  ``absolute``).
- :class:`WorkspaceTemplates` — named rule sets: the persistent answer to
  "how is a *new* project built?", shared by every DCC adapter.

Downstream: ``mayatk`` keeps ``cmds.workspace`` as the in-Maya authority for
the *active* project (Maya parses the marker natively); ``blendertk`` — which
has no native project system — builds its current-workspace resolver and
rule-fed folder accessors on this module.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional, Sequence

#: The marker file that makes a directory a workspace (Maya's project file).
WORKSPACE_MARKER = "workspace.mel"

#: Maya-standard file-rule template used when creating a workspace from
#: scratch. Deliberately a curated subset — Maya fills in any rule it misses
#: with its own defaults on project load; consumers resolve semantically via
#: :meth:`Workspace.resolve_dir`, never by hardcoding folder names.
DEFAULT_FILE_RULES: Dict[str, str] = {
    "scene": "scenes",
    "mayaAscii": "scenes",
    "mayaBinary": "scenes",
    "sourceImages": "sourceimages",
    "images": "images",
    "movie": "movies",
    "sound": "sound",
    "audio": "sound",
    "scripts": "scripts",
    "autoSave": "autosave",
    "fileCache": "cache/nCache",
    "alembicCache": "cache/alembic",
    "OBJ": "data",
    "FBX": "data",
}

#: Display labels for well-known file rules — Maya's own Project Window
#: vocabulary, in its Primary → Secondary display order. Rule editors show
#: these "nice names" (falling back to the raw key for custom rules) and use
#: the dict's order to sort rows, so a shared project reads the same way in
#: both DCCs and in Maya's native window.
RULE_NICE_NAMES: Dict[str, str] = {
    # Primary Project Locations
    "scene": "Scenes",
    "templates": "Templates",
    "images": "Images",
    "sourceImages": "Source Images",
    "renderData": "Render Data",
    "clips": "Clips",
    "sound": "Sound",
    "scripts": "Scripts",
    "diskCache": "Disk Cache",
    "movie": "Movies",
    "translatorData": "Translator Data",
    "timeEditor": "Time Editor",
    "autoSave": "AutoSave",
    "sceneAssembly": "Scene Assembly",
    # Secondary Project Locations (the commonly shared subset)
    "offlineEdit": "Offline Edits",
    "3dPaintTextures": "3D Paint Textures",
    "depth": "Depth",
    "iprImages": "IPR Images",
    "shaders": "Shaders",
    "particles": "Particle Cache",
    "fluidCache": "Fluid Cache",
    "fileCache": "File Cache",
    "mayaAscii": "Maya Ascii",
    "mayaBinary": "Maya Binary",
    "mel": "mel",
    "OBJ": "OBJ",
    "audio": "audio",
    "move": "move",
    # Translator / Custom Data Locations
    "FBX": "FBX",
    "FBX export": "FBX export",
    "OBJexport": "OBJ export",
    "alembicCache": "Alembic Cache",
}

#: Rules that name where scene files live, most specific first. One tuple so the
#: readers (:attr:`Workspace.scene_dir`) and the writer (:meth:`Workspace.promote`)
#: can never disagree about which rules mean "scene".
SCENE_RULES: Sequence[str] = ("scene", "mayaAscii", "mayaBinary")

_HEADER = "//Maya Project Definition"

# One `workspace -fr "name" "value";` (or long-form -fileRule) line. Quoted
# fields may contain MEL escapes (\" and \\) and spaces ("FBX export").
_RULE_LINE_RE = re.compile(
    r"^\s*workspace\s+(?:-fr|-fileRule)\s+"
    r'"((?:[^"\\]|\\.)*)"\s+"((?:[^"\\]|\\.)*)"\s*;\s*$'
)

# A numbered save of a Maya scene (autosave, Increment & Save): <stem>.0001.ma
_BACKUP_NAME_RE = re.compile(r"(.+)\.\d{4}\.(ma|mb)$")
#: The folders Maya saves numbered copies into: Increment & Save's and autosave's.
_BACKUP_FOLDERS = ("incrementalsave", "autosave")


class _WorkspaceInternal(object):
    """Internal helpers for Workspace."""

    @staticmethod
    def _ensure(folder: str, create: bool) -> str:
        """*folder*, made first when *create*."""
        if create:
            os.makedirs(folder, exist_ok=True)
        return folder

    @staticmethod
    def _unescape(s: str) -> str:
        return re.sub(r"\\(.)", r"\1", s)

    @staticmethod
    def _escape(s: str) -> str:
        return s.replace("\\", "\\\\").replace('"', '\\"')


class Workspace(_WorkspaceInternal):
    """A project workspace: root directory + named file rules.

    Rules map a semantic name to a directory (workspace-relative unless
    absolute). An *unmarked* workspace (no ``workspace.mel``) is the same model
    with an empty rule set — resolution falls through to existing conventional
    folders, then defaults — so casual folders-of-scenes work with zero
    ceremony and :meth:`save`/:meth:`create` *promote* them when asked.
    """

    def __init__(self, root: str, rules: Optional[Dict[str, str]] = None):
        self.root = os.path.normpath(root)
        self.rules: Dict[str, str] = dict(rules) if rules else {}

    def __repr__(self) -> str:
        return f"Workspace({self.root!r}, rules={len(self.rules)})"

    def __fspath__(self) -> str:
        return self.root

    def __eq__(self, other):
        if isinstance(other, Workspace):
            return os.path.normcase(self.root) == os.path.normcase(other.root)
        return NotImplemented

    def __hash__(self):
        return hash(os.path.normcase(self.root))

    # ------------------------------------------------------------------ marker
    @property
    def marker_path(self) -> str:
        return os.path.join(self.root, WORKSPACE_MARKER)

    @property
    def is_marked(self) -> bool:
        return os.path.isfile(self.marker_path)

    # ------------------------------------------------------------- persistence
    @classmethod
    def load(cls, root: str) -> "Workspace":
        """The workspace at *root* — rules parsed from its marker when present,
        empty (unmarked) otherwise."""
        ws = cls(root)
        if ws.is_marked:
            ws.rules = Workspace.parse_workspace_mel(ws.marker_path)
        return ws

    def save(
        self, create_dirs: bool = False, remove: Sequence[str] = ()
    ) -> "Workspace":
        """Persist the rules to the marker file (merge-preserving — see
        :func:`write_workspace_mel`). ``create_dirs`` also makes each
        workspace-relative rule directory; *remove* drops the named rules from
        the file (an editor passes the rules the user deleted)."""
        os.makedirs(self.root, exist_ok=True)
        Workspace.write_workspace_mel(self.marker_path, self.rules, remove=remove)
        if create_dirs:
            for rel in set(self.rules.values()):
                if rel and rel != "." and not os.path.isabs(rel):
                    os.makedirs(
                        os.path.normpath(os.path.join(self.root, rel)), exist_ok=True
                    )
        return self

    @classmethod
    def create(
        cls,
        root: str,
        rules: Optional[Dict[str, str]] = None,
        create_dirs: bool = True,
    ) -> "Workspace":
        """Create (or promote) *root* as a marked workspace.

        *rules* defaults to :data:`DEFAULT_FILE_RULES`. Idempotent on an
        already-marked workspace: its existing rules win — the template only
        fills in missing keys — so promoting never clobbers a project.
        """
        ws = cls.load(root)
        for k, v in (
            dict(DEFAULT_FILE_RULES) if rules is None else dict(rules)
        ).items():
            ws.rules.setdefault(k, v)
        return ws.save(create_dirs=create_dirs)

    @classmethod
    def promote(
        cls,
        root: str,
        scene_exts: Sequence[str] = (),
        rules: Optional[Dict[str, str]] = None,
    ) -> Optional["Workspace"]:
        """Mark *root* as a project by describing the layout it ALREADY has.

        The inverse of :meth:`create`, which imposes a layout: this reads one.
        Scene files sitting directly in *root* (matched by *scene_exts*, e.g.
        ``(".ma", ".mb")`` or ``(".blend",)``) mean the scene rule is ``.``;
        an existing ``textures/`` with no ``sourceimages/`` means that is where
        textures live. Everything else comes from *rules* (default
        :data:`DEFAULT_FILE_RULES`). Creates no directories and — via
        :meth:`create` — never clobbers an existing marker's rules.

        Both DCC adapters call this rather than each describing a folder their
        own way; a divergence here would make the two disagree about the same
        project, which is the one thing the shared format exists to prevent.
        Returns None when *root* is not an existing directory.
        """
        if not (root and os.path.isdir(root)):
            return None
        out = dict(DEFAULT_FILE_RULES) if rules is None else dict(rules)

        def _has(sub: str) -> bool:
            return os.path.isdir(os.path.join(root, sub))

        exts = tuple(e.lower() for e in scene_exts)
        try:
            flat = bool(exts) and any(
                f.lower().endswith(exts) for f in os.listdir(root)
            )
        except OSError:
            flat = False
        if flat and not _has("scenes"):
            primary, *aliases = SCENE_RULES
            out[primary] = "."
            # Only aliases already in play — a caller's custom rule set shouldn't
            # silently grow per-format rules it never asked for.
            for alias in aliases:
                if alias in out:
                    out[alias] = "."
        if _has("textures") and not _has("sourceimages"):
            out["sourceImages"] = "textures"
        return cls.create(root, rules=out, create_dirs=False)

    # -------------------------------------------------------------- resolution
    def _abs(self, value: str) -> str:
        v = str(value)
        return os.path.normpath(v if os.path.isabs(v) else os.path.join(self.root, v))

    def resolve(self, *rule_names: str, default: Optional[str] = None) -> Optional[str]:
        """Absolute directory for the first present rule; *default*
        (workspace-relative unless absolute) when none is; None when neither."""
        for name in rule_names:
            if name in self.rules:
                return self._abs(self.rules[name])
        return self._abs(default) if default is not None else None

    def resolve_dir(
        self,
        rule_names: Sequence[str],
        conventions: Sequence[str] = (),
        default: Optional[str] = None,
    ) -> Optional[str]:
        """Semantic directory lookup: rule → first *existing* conventional
        subdir → *default*. A present rule is authoritative even when its folder
        doesn't exist yet (rules say where files *should* go); conventions only
        match folders that actually exist."""
        hit = self.resolve(*rule_names)
        if hit is not None:
            return hit
        for c in conventions:
            p = self._abs(c)
            if os.path.isdir(p):
                return p
        return self._abs(default) if default is not None else None

    @property
    def scene_dir(self) -> str:
        """Where scene files live (rule ``scene``/``mayaAscii``/``mayaBinary``,
        an existing ``scenes/``, else the root)."""
        return self.resolve_dir(SCENE_RULES, ("scenes",), default=".")

    @property
    def source_images_dir(self) -> str:
        """Where textures live (rule ``sourceImages``, an existing
        ``sourceimages/`` or ``textures/``, else ``sourceimages/``)."""
        return self.resolve_dir(
            ("sourceImages",), ("sourceimages", "textures"), default="sourceimages"
        )

    def media_dir(self, source: str) -> str:
        """Where the media of the scene file *source* that has no file of its own goes:
        ``<source images>/<its name in [0-9A-Za-z_]>``, whichever application wrote the scene
        and whichever reads it (nothing is created by asking)."""
        stem = os.path.splitext(os.path.basename(os.fspath(source)))[0]
        return os.path.join(self.source_images_dir, re.sub(r"[^0-9A-Za-z_]", "_", stem))

    # ------------------------------------------------------- project structure
    # The permanent-file tree mayatk and blendertk share. Every folder resolves
    # through the rules (never a name hard-coded at a call site), under Maya's
    # own rule names, so a Maya project stays a normal Maya project and a
    # Blender project gets the same tree. Asking writes nothing; ``create=True``
    # makes the folder the caller is about to write into.

    def cache_dir(self, kind: str, create: bool = False) -> str:
        """Where a project-resident cache of *kind* lives: the rule
        ``<kind>Cache`` when present (Maya's own ``alembicCache``, a studio's
        ``bakeCache``), else ``cache/<kind>`` (Maya's ``cache/alembic``,
        ``cache/nCache`` shape).

        For results a saved scene REFERENCES -- a bake, a transcoded clip --
        which must travel with the project; a regenerable cache no scene names
        belongs in :meth:`UserConfig.cache_dir <pythontk.UserConfig.cache_dir>`,
        scratch in :class:`TempArtifacts <pythontk.TempArtifacts>`.

        Parameters:
            kind: The cache's kind, e.g. ``"bake"``, ``"audio"``.
            create: Create the folder.

        Returns:
            The folder (absolute).
        """
        return self._ensure(
            self.resolve_dir((f"{kind}Cache",), default=f"cache/{kind}"), create
        )

    def movie_dir(self, create: bool = False) -> str:
        """Where movies go (rule ``movie``, else ``movies/``)."""
        return self._ensure(self.resolve_dir(("movie",), default="movies"), create)

    def images_dir(self, create: bool = False) -> str:
        """Where rendered images go (rule ``images``, else ``images/``)."""
        return self._ensure(self.resolve_dir(("images",), default="images"), create)

    def export_dir(self, create: bool = False) -> str:
        """Where exported deliverables go (Maya's ``FBX export`` rule, then
        ``FBX``, else ``data/``)."""
        return self._ensure(
            self.resolve_dir(("FBX export", "FBX"), default="data"), create
        )

    @staticmethod
    def export_name(scene_path: Optional[str], extension: str) -> str:
        """The file name an export of the scene *scene_path* takes: the
        scene's own name (only the extension comes off: ``hero.rig.ma`` gives
        ``hero.rig``), ``untitled`` while unsaved, with *extension*."""
        stem = os.path.splitext(os.path.basename(scene_path or ""))[0]
        return (stem or "untitled") + extension

    def export_path(
        self, scene_path: Optional[str], extension: str, create: bool = False
    ) -> str:
        """Where an export of the scene *scene_path* goes by default: the
        export folder (:meth:`export_dir`) under :meth:`export_name`.

        Parameters:
            scene_path: The scene file; empty or None while unsaved.
            extension: The export's extension, with its dot (``".fbx"``).
            create: Create the folder.

        Returns:
            The file path (absolute).
        """
        return os.path.join(
            self.export_dir(create=create), self.export_name(scene_path, extension)
        )

    @staticmethod
    def backup_dir(scene_path: str, create: bool = False) -> str:
        """Where backups of *scene_path* go: Maya's own incremental-save folder,
        ``<scene dir>/incrementalSave/<scene file name>/``.

        Beside the scene rather than under a rule: it is where Maya's
        ``Increment & Save`` keeps them, so both DCCs' backups of one scene
        meet in one place.

        Parameters:
            scene_path: The scene file.
            create: Create the folder.

        Returns:
            The folder (absolute).
        """
        scene = os.path.abspath(scene_path)
        folder = os.path.join(
            os.path.dirname(scene), "incrementalSave", os.path.basename(scene)
        )
        return _WorkspaceInternal._ensure(os.path.normpath(folder), create)

    @staticmethod
    def is_backup(path: str) -> bool:
        """True if *path* is a backup of a scene, not a scene: Maya's autosave and
        ``Increment & Save`` both write ``<stem>.<4 digits>.ma`` (or ``.mb``), into
        the ``autoSave`` rule's folder and :meth:`backup_dir`. A scene browser lists
        none of them, on either DCC.

        A path is read where it lies, since a scene may be named for its year or
        its shot (``building.2026.ma``): a numbered save is a backup under one of
        those folders or beside the scene it numbers. A bare name is read by its
        name alone.

        Parameters:
            path: A file path or name.

        Returns:
            Whether the file is a numbered save.
        """
        path = str(path or "")
        named = _BACKUP_NAME_RE.match(os.path.basename(path))
        folder = os.path.dirname(path)
        if not named or not folder:
            return bool(named)
        parts = os.path.normpath(os.path.abspath(folder)).lower().split(os.sep)
        if any(part in _BACKUP_FOLDERS for part in parts):
            return True
        return os.path.isfile(os.path.join(folder, f"{named.group(1)}.{named.group(2)}"))

    def relative(self, path: str) -> str:
        """*path* spelled for storing: relative to the root (POSIX separators)
        when inside the project, else the absolute path as it is.

        A record that names a project file this way survives the project being
        moved or mounted elsewhere; one outside it is kept absolute rather than
        as a ``../`` chain, which would name a different file once the project
        moved without its neighbors. Read back by :meth:`absolute`.

        Parameters:
            path: An absolute path (a relative one is returned as given).

        Returns:
            The spelling to store (``""`` for an empty *path*).
        """
        if not path:
            return ""
        path = os.fspath(path)
        if not os.path.isabs(path):
            return path.replace("\\", "/")
        from pythontk.file_utils._file_utils import FileUtils

        norm = os.path.normpath(path)
        if FileUtils.is_under(norm, self.root):
            return FileUtils.portable_path(norm, self.root)
        return norm.replace("\\", "/")

    def absolute(self, stored: str) -> str:
        """The absolute path a :meth:`relative` spelling names: joined to the
        root when relative, as it is when absolute (``""`` for an empty one)."""
        if not stored:
            return ""
        from pythontk.file_utils._file_utils import FileUtils

        return os.path.normpath(FileUtils.resolve_portable_path(stored, self.root))

    # --------------------------------------------------------------- discovery
    @staticmethod
    def _holds_scene(directory: str, exts: tuple) -> bool:
        try:
            return any(
                f.lower().endswith(exts) and os.path.isfile(os.path.join(directory, f))
                for f in os.listdir(directory)
            )
        except OSError:
            return False

    @classmethod
    def find(
        cls,
        root_dir: str,
        recursive: bool = False,
        scene_exts: Sequence[str] = (),
        require_marker: bool = False,
    ) -> List["Workspace"]:
        """Workspaces under *root_dir* (the root itself included).

        Marked directories (containing :data:`WORKSPACE_MARKER`) always count.
        With *scene_exts* (e.g. ``(".blend",)``), a directory directly holding
        such files counts as an unmarked workspace — unless it sits inside a
        marked one (a project's ``scenes/`` folder is part of that project, not
        its own workspace) or ``require_marker`` is set. ``recursive=False``
        looks at *root_dir* and its immediate children only. Sorted root first,
        then alphabetically.
        """
        if not (root_dir and os.path.isdir(root_dir)):
            return []
        exts = tuple(e.lower() for e in scene_exts)
        root_norm = os.path.normpath(root_dir)

        def classify(d: str) -> Optional[bool]:
            """True = marked, False = heuristic candidate, None = not a workspace."""
            if os.path.isfile(os.path.join(d, WORKSPACE_MARKER)):
                return True
            if exts and not require_marker and cls._holds_scene(d, exts):
                return False
            return None

        candidates: Dict[str, bool] = {}
        if recursive:
            for dirpath, _dirnames, _files in os.walk(root_norm):
                flag = classify(dirpath)
                if flag is not None:
                    candidates[os.path.normpath(dirpath)] = flag
        else:
            flag = classify(root_norm)
            if flag is not None:
                candidates[root_norm] = flag
            try:
                names = sorted(os.listdir(root_norm))
            except OSError:
                names = []
            for name in names:
                sub = os.path.join(root_norm, name)
                if os.path.isdir(sub):
                    flag = classify(sub)
                    if flag is not None:
                        candidates[os.path.normpath(sub)] = flag

        stop = os.path.normcase(os.path.dirname(root_norm))

        def under_marked(d: str) -> bool:
            cur = os.path.dirname(d)
            while cur and os.path.normcase(cur) != stop:
                if os.path.isfile(os.path.join(cur, WORKSPACE_MARKER)):
                    return True
                nxt = os.path.dirname(cur)
                if nxt == cur:
                    break
                cur = nxt
            return False

        keep = [d for d, marked in candidates.items() if marked or not under_marked(d)]
        keep.sort(key=lambda p: (p != root_norm, p.lower()))
        return [cls.load(d) for d in keep]

    @classmethod
    def find_containing(cls, path: str) -> Optional["Workspace"]:
        """The nearest marked workspace containing *path* (file or directory),
        walking up — the shared analog of mayatk's
        ``EnvUtils.find_workspace_using_path``. None when no marker is found."""
        if not path:
            return None
        cur = os.path.abspath(path)
        if not os.path.isdir(cur):
            cur = os.path.dirname(cur)
        while cur:
            if os.path.isfile(os.path.join(cur, WORKSPACE_MARKER)):
                return cls.load(cur)
            nxt = os.path.dirname(cur)
            if nxt == cur:
                return None
            cur = nxt
        return None

    @classmethod
    def spelling(cls, path: str) -> Optional["Workspace"]:
        """The project that what the file *path* says of other files is spelled from:
        :meth:`find_containing`'s, and in a script run for another machine the one that holds
        the file there (``RemotePaths.project_of``). To name files by alone: that one's
        folders are not on this machine."""
        from pythontk.file_utils.remote_paths import RemotePaths

        root = RemotePaths.of_run().project_of(path)
        return cls(root) if root else cls.find_containing(path)

    @classmethod
    def for_path(cls, path: str) -> Optional["Workspace"]:
        """The workspace *path* belongs to: the nearest marked ancestor
        (:meth:`find_containing`), else its own folder as an *unmarked*
        workspace — so a casual folder-of-scenes still resolves to something
        with working rule lookups. None when *path* is empty or its folder
        doesn't exist.

        The tail of every DCC adapter's current-workspace resolver; they differ
        only in how they pick the ambient path (Maya's active project, Blender's
        session pin + open file), not in how a path is resolved.
        """
        if not path:
            return None
        ws = cls.find_containing(path)
        if ws is not None:
            return ws
        d = path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))
        return cls.load(d) if os.path.isdir(d) else None

    @classmethod
    def for_scene(
        cls, scene_path: Optional[str], session_root: Optional[str] = None
    ) -> Optional["Workspace"]:
        """The project a scene's files belong to -- the ONE rule both DCCs use.

        Where every permanent file a tool writes for a scene goes (a bake, a
        cache, a backup), and the boundary it keeps when it renames or retires
        files. First match wins:

        1. The scene's nearest MARKED ancestor (a ``workspace.mel`` in its
           folder or above) -- even with a session root set, below it or above
           it: a pin on a folder of several projects must not open the others'
           folders, and a project's own marker names it more exactly than a pin.
        2. Else *session_root* (Maya's active project, Blender's pinned
           workspace), when it contains the scene.
        3. Else the scene's own folder, as an unmarked workspace.

        An unsaved scene (no path) has the session root's workspace, loaded as
        given, or None without one. None too when the folder resolved does not
        exist. Never a temp-dir fallback: a caller with None has nowhere
        permanent to write, and says so. A scratch copy standing in for a
        scene (a Reference Manager's twin) is resolved by passing the scene it
        stands in for.

        Parameters:
            scene_path: The scene file; empty or None while unsaved.
            session_root: The session's current project root, if any.

        Returns:
            The workspace, or None.
        """
        session = os.path.abspath(session_root) if session_root else None
        if session is not None and not os.path.isdir(session):
            session = None
        if not scene_path:
            return cls.load(session) if session else None
        scene = os.path.abspath(os.fspath(scene_path))
        marked = cls.find_containing(scene)
        if marked is not None:
            return marked
        if session is not None:
            from pythontk.file_utils._file_utils import FileUtils

            if FileUtils.is_under(scene, session):
                return cls.load(session)
        folder = os.path.dirname(scene)
        return cls.load(folder) if os.path.isdir(folder) else None

    @staticmethod
    def parse_workspace_mel(source: str) -> Dict[str, str]:
        """File rules from a ``workspace.mel`` — *source* is a path or the file's text.

        Later duplicates of a rule win (MEL executes top to bottom). Lines that are
        not file rules (comments, ``workspace -v`` variables, hand-written MEL) are
        ignored here — :func:`write_workspace_mel` preserves them verbatim instead.
        """
        if "\n" not in source and os.path.isfile(source):
            # utf-8-sig: tolerate a BOM (e.g. PowerShell-written files) — no-op otherwise.
            with open(source, "r", encoding="utf-8-sig", errors="replace") as f:
                text = f.read()
        else:
            text = source.lstrip("﻿")
        rules: Dict[str, str] = {}
        for line in text.splitlines():
            m = _RULE_LINE_RE.match(line)
            if m:
                rules[_WorkspaceInternal._unescape(m.group(1))] = (
                    _WorkspaceInternal._unescape(m.group(2))
                )
        return rules

    @staticmethod
    def write_workspace_mel(
        path: str,
        rules: Dict[str, str],
        preserve: bool = True,
        remove: Sequence[str] = (),
    ) -> bool:
        """Write / merge file *rules* into the ``workspace.mel`` at *path*.

        ``preserve=True`` (default) never destroys what it can't parse: each managed
        rule updates its first existing line in place (later duplicates of that rule
        collapse into it), new rules are appended after the last rule line, and every
        other line — comments, variables, hand-authored MEL — survives verbatim.
        ``preserve=False`` rewrites the file canonically (header + rules only).

        *remove* names rules whose lines should be **dropped** — the only way a rule
        ever leaves the file, since the merge deliberately never deletes on its own
        (an editor computes ``set(old) - set(new)`` and passes it here). A name in
        both *rules* and *remove* is written (rules win).

        Rule values are normalized to forward slashes (Maya's own convention). A
        content-identical result is not rewritten. Returns True when the file changed.
        """
        rules_out = {str(k): str(v).replace("\\", "/") for k, v in rules.items()}
        remove_set = {str(r) for r in remove} - set(rules_out)
        existing_text = None
        if os.path.isfile(path):
            # utf-8-sig: a BOM (e.g. PowerShell-written files) would otherwise glue
            # to the first rule line and defeat the in-place merge.
            with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
                existing_text = f.read()

        def rule_line(name: str) -> str:
            return f'workspace -fr "{_WorkspaceInternal._escape(name)}" "{_WorkspaceInternal._escape(rules_out[name])}";'

        if preserve and existing_text is not None:
            out: List[str] = []
            handled: set = set()
            last_rule_idx = -1
            for line in existing_text.splitlines():
                m = _RULE_LINE_RE.match(line)
                if m:
                    name = _WorkspaceInternal._unescape(m.group(1))
                    if name in remove_set:
                        continue  # explicit removal — drop every line of this rule
                    if name in rules_out:
                        if name in handled:
                            continue  # collapse a duplicate managed line
                        handled.add(name)
                        out.append(rule_line(name))
                    else:
                        out.append(line)
                    last_rule_idx = len(out) - 1
                else:
                    out.append(line)
            new = [rule_line(n) for n in rules_out if n not in handled]
            if new:
                pos = last_rule_idx + 1 if last_rule_idx >= 0 else len(out)
                out[pos:pos] = new
            text = "\n".join(out)
        else:
            text = "\n".join([_HEADER, ""] + [rule_line(n) for n in rules_out])

        if not text.endswith("\n"):
            text += "\n"
        if existing_text is not None and existing_text.replace("\r\n", "\n") == text:
            return False
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        return True


class WorkspaceTemplates(object):
    """Named file-rule sets — the persistent answer to *how a NEW project is built*.

    Deliberately **unnamespaced** (``user_config_root()/workspace_templates``,
    no owning package): a ``workspace.mel`` is a shared Maya/Blender project, so
    the templates that define one are shared too. A template saved from
    Blender's Workspace Editor is what Maya's ``create_workspace`` builds from,
    and the reverse — one studio layout, both DCCs.

    The *active* template (the store's ``.active`` pointer, set by :meth:`save`)
    is the default every new workspace is seeded from; with none saved,
    :meth:`rules` falls back to :data:`DEFAULT_FILE_RULES`.
    """

    #: Preset-collection name under the ecosystem user-config root.
    STORE_NAME = "workspace_templates"

    #: Folders under the user-config root that releases before 2026-08 kept
    #: this store in (the concept was Blender-only before Maya grew the twin
    #: API), migrated into the shared store on first access. Saved locations,
    #: spelled as they were saved -- not packages this one knows.
    _LEGACY_FOLDERS = ("blendertk",)

    @classmethod
    def store(cls) -> Any:
        """The backing :class:`pythontk.PresetStore`.

        Built fresh per call — construction is field assignment only, and a
        cached instance would freeze an already-resolved ``user_dir``, defeating
        the ``$UITK_PRESETS_ROOT`` sandbox tests rely on.
        """
        from pythontk.core_utils.presets.store import PresetStore

        store = PresetStore(cls.STORE_NAME)
        cls._migrate_legacy(store)
        return store

    @classmethod
    def _migrate_legacy(cls, store):
        """One-time copy of per-package template dirs into the shared store."""
        store.adopt(
            *(store.user_dir.parent / p / cls.STORE_NAME for p in cls._LEGACY_FOLDERS)
        )

    @classmethod
    def list(cls) -> List[str]:
        """Saved template names."""
        return cls.store().list()

    @classmethod
    def rules(cls, name: Optional[str] = None) -> Dict[str, str]:
        """File rules of the *name*d template — default: the active (last-saved)
        one, else :data:`DEFAULT_FILE_RULES`. Never returns an empty dict."""
        store = cls.store()
        name = name or store.active
        if name:
            try:
                data = store.load(name)
            except (KeyError, ValueError, OSError):
                data = None
            if isinstance(data, dict):
                rules = cls.rules_from(data)
                if rules:
                    return rules
        return dict(DEFAULT_FILE_RULES)

    @staticmethod
    def rules_from(data: Dict[str, Any]) -> Dict[str, str]:
        """The file rules in template payload *data*, as ``{rule: path}`` strings.

        ``_``-prefixed keys annotate the file, never name a rule: uitk
        PresetManager's ``_meta`` block, a hand-shared template's ``_comment``.
        """
        return {str(k): str(v) for k, v in data.items() if not str(k).startswith("_")}

    @classmethod
    def save(cls, name: str, rules: Dict[str, str]) -> str:
        """Save *rules* as template *name* and make it the active default."""
        store = cls.store()
        store.save(name, dict(rules))
        store.active = name
        return name

    @classmethod
    def delete(cls, name: str) -> bool:
        """Delete template *name* (the store keeps its active pointer
        consistent). True when a file was removed."""
        return cls.store().delete(name)


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

# -----------------------------------------------------------------------------
# Notes
# -----------------------------------------------------------------------------

# !/usr/bin/python
# coding=utf-8
import sys
import os
import re
import json
import functools
import logging
import ntpath
import posixpath
import traceback
from collections.abc import Mapping
from contextlib import contextmanager, suppress
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple, Union

# From this package:
from pythontk.core_utils._core_utils import CoreUtils
from pythontk.core_utils._held_file import _HeldFile
from pythontk.core_utils.help_mixin import HelpMixin
from pythontk.iter_utils._iter_utils import IterUtils


class FileUtils(HelpMixin):
    """Path plumbing: validation, traversal, atomic writes, portable paths.

    - **Validation**: ``is_valid``, ``is_under``, ``exceeds_path_length``, ``free_space``,
      ``is_locked`` / ``locking_processes``, ``is_cloud_placeholder`` (a dehydrated
      cloud-sync file, flagged without recalling it).
    - **Traversal and file operations**: ``get_dir_contents``, ``create_dir``,
      ``next_version_path``, ``copy_file`` / ``move_file``, ``import_files``,
      ``move_to_trash``, ``reveal_in_file_manager``.
    - **Writes**: ``atomic_write_text`` / ``atomic_write``, so a reader sees the old file
      or the complete new one, never a partial; ``previous_kept``, the same for a writer
      that must have the final path; ``deliver_file``, which parks a finished file beside
      a destination held open.
    - **Paths**: ``format_path``, ``remap_file_paths``, ``portable_path`` /
      ``resolve_portable_path`` / ``rebase_portable_path`` (the spelling a scene record
      stores: relative to the scene's own project).
    - **Introspection and JSON**: ``get_classes_from_path``, ``read_json`` / ``write_json``.
    """

    @staticmethod
    def is_valid(filepath: str, expected_type: Optional[str] = None) -> bool:
        """Check if a path is valid, optionally requiring a specific type ('file' or 'dir').

        Parameters:
            filepath (str): Path to check.
            expected_type (str, optional): Required type ('file' or 'dir').

        Returns:
            bool: True if valid (and matches type if given), False otherwise.
        """
        fp = os.path.expandvars(filepath)

        if expected_type == "file":
            return os.path.isfile(fp)
        elif expected_type == "dir":
            return os.path.isdir(fp)
        else:
            return os.path.exists(fp)

    @staticmethod
    def is_cloud_placeholder(filepath: str) -> bool:
        """Return True if *filepath* is an online-only cloud-sync placeholder.

        Detects "dehydrated" files managed by a cloud provider's sync engine
        (OneDrive, Dropbox, Google Drive, Nextcloud, ...) on Windows.  Such a
        file reports a normal ``os.stat`` (size, mtime) and satisfies
        ``os.path.isfile``, but its content lives in the cloud: opening it for
        read triggers an on-demand recall.  That recall *usually* succeeds, so
        a True result does **not** mean the file is unreadable -- it only marks
        the file as cloud-managed.  When a recall does fail (sometimes surfaced
        as ``OSError(22, 'Invalid argument')``) the cause is typically the sync
        client not running or the volume being out of space, not the
        placeholder state itself -- so treat a True result as "cloud-managed,
        so the sync client is relevant", not as a diagnosis.

        Reads the Windows ``st_file_attributes`` bitmask for the OFFLINE /
        RECALL_ON_OPEN / RECALL_ON_DATA_ACCESS flags.  Does **not** trigger a
        recall (``os.stat`` reads placeholder metadata only).  Always returns
        False on non-Windows platforms, or when the path can't be stat'd.

        Parameters:
            filepath (str): Path to test (environment variables are expanded).

        Returns:
            bool: True if the file is an unhydrated cloud placeholder.
        """
        # Windows FILE_ATTRIBUTE_* flags set on online-only placeholders.
        offline = 0x00001000  # FILE_ATTRIBUTE_OFFLINE
        recall_on_open = 0x00040000  # FILE_ATTRIBUTE_RECALL_ON_OPEN
        recall_on_data_access = 0x00400000  # FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
        fp = os.path.expandvars(filepath)
        try:
            attrs = os.stat(fp).st_file_attributes  # Windows-only stat field
        except (OSError, ValueError, AttributeError):
            return False
        return bool(attrs & (offline | recall_on_open | recall_on_data_access))

    @staticmethod
    def is_under(path: str, directory: str, inclusive: bool = True) -> bool:
        """Is *path* inside *directory*?

        A pure shape test on the two strings — no filesystem access, no
        ``abspath``: resolving a relative path here would silently measure it
        against the process CWD, which is almost never the base a caller means
        (a DCC resolves against its project root). Both arguments must
        therefore already be absolute, or relative to the same base.

        Separators and (on Windows) case are normalized, and the comparison
        lands on a separator boundary — a bare ``startswith`` puts
        ``/proj2/x.png`` inside ``/proj``.

        Parameters:
            path (str): The path to test.
            directory (str): The directory it might live under.
            inclusive (bool): Whether *path* == *directory* counts as inside.

        Returns:
            bool: True when *path* is inside *directory*.
        """
        if not (path and directory):
            return False
        p = os.path.normcase(os.path.normpath(path))
        d = os.path.normcase(os.path.normpath(directory))
        if p == d:
            return inclusive
        return p.startswith(d.rstrip(os.sep) + os.sep)

    @staticmethod
    def is_same_file(path_a: str, path_b: str) -> bool:
        """Whether two paths name ONE file (or folder) on disk, however spelled.

        A comparison of spellings cannot see a junction, a symlink, a ``subst``
        drive or a mapped drive against its UNC path -- and a gather that took
        such an alias of its source for a second copy deleted the only one when
        it "removed the redundant source". Asks the filesystem when both exist,
        else compares the normalized spellings.

        Parameters:
            path_a (str): A path.
            path_b (str): Another path.

        Returns:
            bool: True when both name the same file.
        """
        try:
            return os.path.samefile(path_a, path_b)
        except (OSError, ValueError, TypeError):
            spell = lambda p: os.path.normcase(os.path.abspath(str(p)))  # noqa: E731
            return spell(path_a) == spell(path_b)

    @staticmethod
    def copy_into(path: str, folder: str, copied: Optional[Dict[str, str]] = None) -> str:
        """Copy the file *path* into *folder* under its own name; return the copy's path.

        A file of that name already there with the same content is the copy
        (:meth:`has_same_content`); one with other content keeps its name, and the
        copy takes a free one (:meth:`unique_path`), or is the one an earlier call
        numbered so. *folder* is made where missing.

        Parameters:
            path (str): The file to copy.
            folder (str): Where its copy goes.
            copied (dict): What a batch has copied, ``{a file's real path: its copy}``,
                read and added to: a file many of the batch's callers name is copied once.

        Returns:
            str: The copy's path.
        """
        import shutil

        key = os.path.normcase(os.path.realpath(path))
        target = copied.get(key) if copied is not None else None
        if target is None:
            os.makedirs(folder, exist_ok=True)
            stem, ext = os.path.splitext(os.path.basename(path))
            target = os.path.join(folder, stem + ext)
            if os.path.isfile(target) and not FileUtils.has_same_content(path, target):
                there = os.listdir(folder)
                numbered = re.compile(rf"{re.escape(stem)}_\d+{re.escape(ext)}", re.I)
                copies = (os.path.join(folder, name) for name in sorted(there) if numbered.fullmatch(name))
                target = next(
                    (copy for copy in copies if FileUtils.has_same_content(path, copy)), None
                ) or FileUtils.unique_path(folder, stem, ext, claims=there)
            if not os.path.isfile(target):
                shutil.copy2(path, target)
            if copied is not None:
                copied[key] = target
        return target

    @staticmethod
    def has_same_content(path_a: str, path_b: str) -> bool:
        """Whether two existing files hold byte-identical content.

        The test before a copy reuses a file already at its destination. Size
        is not one: two same-named maps of one resolution are the same size in
        every uncompressed or block-compressed format, and a move that trusted
        size deleted the new bake and kept the stale one.

        Parameters:
            path_a (str): A file path.
            path_b (str): Another file path.

        Returns:
            bool: False when either is missing, unreadable or not a file.
        """
        import filecmp

        try:
            return filecmp.cmp(path_a, path_b, shallow=False)
        except (OSError, ValueError, TypeError):
            return False

    @staticmethod
    def file_digest(
        path: Union[str, "os.PathLike[str]"], algorithm: str = "sha256", ends: Optional[int] = None
    ) -> str:
        """The digest of a file's bytes, read in blocks, so a large one is never held whole.

        Parameters:
            path: The file.
            algorithm: A name ``hashlib`` knows (``"sha256"``, ``"md5"``...).
            ends: Of a file longer than two of these, read only this many bytes at its start
                and at its end: a quick id for a large one. Two that differ are two contents;
                two alike may still differ between (:meth:`has_same_content` settles it).
                Default: every byte.

        Returns:
            The digest in lowercase hex, as ``sha256sum`` prints it.

        Raises:
            OSError: The file is missing or cannot be read.
            ValueError: ``hashlib`` knows no such algorithm.
        """
        import hashlib

        digest = hashlib.new(algorithm)
        with open(path, "rb") as file:
            if ends and os.fstat(file.fileno()).st_size > 2 * ends:
                digest.update(file.read(ends))
                file.seek(-ends, os.SEEK_END)
            for block in iter(lambda: file.read(1 << 20), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def is_absolute(text: str) -> bool:
        """Whether *text* is an absolute path on any system, whichever system reads it: what a
        file that travels says of another. (:meth:`is_rooted_path` asks of this one.)

        Example:
            >>> [FileUtils.is_absolute(p) for p in ("C:\\\\maps\\\\a.png", "O:/maps/a.png", "/home/maps/a.png", "maps/a.png", "")]
            [True, True, True, False, False]
        """
        return ntpath.isabs(text) or posixpath.isabs(text)

    @staticmethod
    def is_rooted_path(text: str) -> bool:
        """Does *text* name a full path rather than a subdirectory?

        Deliberately stricter than ``os.path.isabs``, which calls a rooted but
        driveless ``"/new"`` absolute on Windows and then resolves it to the
        *current drive's* root — so a user typing ``"/new"`` into a
        directory field as a separator-spelled ``"new"`` silently lands
        somewhere else entirely. A path counts as rooted only with a drive or
        UNC share (Windows), or a leading ``/`` (POSIX).

        A drive alone is not enough: ``"C:new"`` carries a drive but no root,
        and Windows resolves it against the current directory *on that drive* —
        the same trap as ``"/new"`` in another spelling. The drive must be
        followed by a separator. (A UNC share is inherently rooted, so
        ``splitdrive`` returning ``"//server/share"`` needs no such check.)

        Parameters:
            text (str): The directory entry to classify.

        Returns:
            bool: True when *text* is a full path; False when it names a
            subdirectory (including "" ).
        """
        if not text:
            return False
        drive, remainder = os.path.splitdrive(text)
        if drive:
            # "C:" needs a root after it; a UNC share ("//server/share") is one.
            return remainder[:1] in ("/", "\\") or drive[:1] in ("/", "\\")
        return os.sep == "/" and text.startswith("/")

    @classmethod
    def resolve_output_dir(cls, entry: str, base: Optional[str]) -> Optional[str]:
        """Resolve a user-typed output-directory *entry* against *base*.

        The one rule behind every "optional output directory" field: empty
        means *base*, a full path (:meth:`is_rooted_path`) wins outright, and
        anything else is a subdirectory of *base* — which is the portable
        spelling, since it survives the project being moved or copied.

        The entry is treated as typed-by-a-human: surrounding whitespace and
        the quotes a path picks up when pasted out of a file manager are
        stripped, ``~`` and environment variables expand, and a bare entry's
        own leading/trailing separators are dropped so, on Windows, ``"/new/"``
        and ``"new"`` name the same folder (on POSIX ``"/new/"`` is a full
        path, and wins).

        Never returns a *relative* path: a relative result would be created
        against the process CWD by the eventual ``os.makedirs``, and in a DCC
        that is wherever the app happened to be launched from. With no *base*
        to resolve against, a subdirectory entry is unanswerable and ``None``
        is returned so the caller can fall back to its own default.

        Parameters:
            entry (str): The field's text.
            base (str): Directory a subdirectory entry is relative to.

        Returns:
            str: The absolute output directory, or None when neither the entry
            nor *base* can supply one.
        """
        text = (entry or "").strip().strip("\"'").strip()
        if not text:
            return base or None
        text = os.path.expanduser(os.path.expandvars(text))
        if cls.is_rooted_path(text):
            return os.path.normpath(text)
        if not base:
            return None
        # A subdirectory entry's drive (the "C:" of a drive-relative "C:new")
        # names no root, so it cannot be honored -- and left on, os.path.join
        # would discard *base* and hand back the relative entry unchanged.
        text = os.path.splitdrive(text)[1]
        return os.path.normpath(os.path.join(base, text.strip("/\\").strip()))

    @classmethod
    def relativize_output_dir(cls, path: str, base: Optional[str]) -> str:
        """The portable spelling of *path* for a :meth:`resolve_output_dir` field.

        Its exact inverse, and the one place a browse dialog's answer becomes
        field text: a dialog can only hand back an absolute path, but the
        spelling that survives the project being moved (or a teammate opening
        their copy) is the one relative to *base*. So *path* under *base*
        becomes that relative subdirectory, *path* == *base* becomes ``""``
        (which the field reads as "the default"), and anything outside is
        returned absolute -- that is what the user picked, and there is no
        shorter honest way to write it.

        Parameters:
            path (str): The absolute directory the dialog returned.
            base (str): Directory the field's entries are relative to.

        Returns:
            str: The text to put in the field (``""`` for *base* itself).
        """
        if not path:
            return ""
        if not base or not cls.is_under(path, base):
            # VERBATIM, not normalized: this is the value the dialog already
            # wrote into the field, and re-spelling its separators would show
            # the user an edit they did not make.
            return path
        relative = cls.convert_to_relative_path(path, base, prepend_base=False)
        return "" if relative in (".", "") else relative

    @classmethod
    def portable_path(cls, path: str, base: Optional[str]) -> str:
        """The spelling of *path* (a file or a folder) that a scene record stores.

        Relative to *base* wherever a relative spelling reaches it --
        ``sound/vo.wav`` under it, a ``../`` chain beside it
        (``../library/hit.wav``) -- so a teammate's copy of the project,
        mounted anywhere beside the same neighbors, resolves the same file;
        ``"."`` for *base* itself. Absolute where none does: another drive or
        share, or no *base* (an unsaved scene). Forward slashes either way.

        *base* must be the SCENE'S OWN project -- the one its file lives in
        (``Workspace.for_path``) -- never the session's (maintainer rule,
        2026-09-23). A chain spelled from whatever project a session had set
        walked off the drive root when read under another and named a
        different file, which the next write then stored for good (measured
        2026-09-22); a base that moves with the scene cannot drift that way,
        and a Save As into another project re-spells the record
        (:meth:`rebase_portable_path`). Texture paths are Maya's and Blender's
        own and keep their spelling. Inverse: :meth:`resolve_portable_path`.

        Parameters:
            path (str): Absolute path.
            base (str): The scene's own project root.

        Returns:
            str: The spelling to store (``""`` for an empty *path*).
        """
        if not path:
            return ""
        norm = os.path.normpath(path)
        if base and cls.is_rooted_path(norm):
            try:
                norm = os.path.relpath(norm, os.path.normpath(base))
            except ValueError:
                pass  # another drive or share: no relative spelling reaches it
        return norm.replace("\\", "/")

    @classmethod
    def rebase_portable_path(
        cls, stored: str, old_base: Optional[str], new_base: Optional[str]
    ) -> str:
        """*stored*, a :meth:`portable_path` spelling from *old_base*, spelled
        from *new_base* instead -- the same file, as a scene saved into another
        project must now name it.

        With the two bases equal it is the normalizer: an absolute value (a
        record written before the rule, or one that crossed a hand-off) is
        spelled relative wherever a relative spelling reaches. A relative
        value with no *old_base* cannot be resolved and is kept as it is.

        Parameters:
            stored (str): The spelling a record holds.
            old_base (str): The project it was spelled from.
            new_base (str): The project it is spelled from now.

        Returns:
            str: The new spelling (``""`` for an empty value).
        """
        if not stored:
            return ""
        return cls.portable_path(cls.resolve_portable_path(stored, old_base), new_base)

    @classmethod
    def resolve_portable_path(cls, stored: str, base: Optional[str]) -> str:
        """The absolute path a :meth:`portable_path` spelling names from *base*.

        An absolute *stored* value (a record written before the rule, or a
        cross-drive path) comes back as it is, normalized -- and so does one
        that merely starts at a root (``/audio/x.wav`` on Windows), which is
        relative to nothing: joined, it would keep only *base*'s drive. Without
        a *base* a relative value cannot be resolved and is returned unchanged.

        Parameters:
            stored (str): The spelling a record holds.
            base (str): Directory it is relative to.

        Returns:
            str: Absolute path with forward slashes (``""`` for an empty value).
        """
        if not stored:
            return ""
        if cls.is_rooted_path(stored) or stored[:1] in ("/", "\\") or not base:
            return os.path.normpath(stored).replace("\\", "/")
        return os.path.normpath(os.path.join(base, stored)).replace("\\", "/")

    @staticmethod
    @functools.lru_cache(maxsize=1)
    def path_length_limit() -> int:
        """The longest path this OS will accept, in characters.

        Windows caps a path at ``MAX_PATH`` (260) unless the machine opts into
        long paths (``LongPathsEnabled``), which raises it to the extended-length
        maximum of 32767. POSIX reports ``PATH_MAX`` via ``pathconf``, falling
        back to the near-universal 4096.

        A limit is about what will *travel*, not only what this machine will
        open: a 300-character path that works here breaks on the next artist's
        box, in a zip, or in a DCC that still calls the ANSI API.

        Cached for the process: this is an OS constant, and flipping the
        registry value only takes effect for processes started afterwards, so
        a per-call registry read would answer the same thing every time.

        Returns:
            int: Maximum path length in characters.
        """
        if os.name == "nt":
            try:
                import winreg

                with winreg.OpenKey(
                    winreg.HKEY_LOCAL_MACHINE,
                    r"SYSTEM\CurrentControlSet\Control\FileSystem",
                ) as key:
                    enabled, _type = winreg.QueryValueEx(key, "LongPathsEnabled")
            except (ImportError, OSError):
                enabled = 0
            # 32767 is the extended-length maximum (\\?\-prefixed paths).
            return 32767 if enabled else 260
        try:
            limit = os.pathconf("/", "PC_PATH_MAX")
        except (AttributeError, OSError, ValueError):
            limit = None
        return int(limit) if limit else 4096

    @staticmethod
    def exceeds_path_length(path: str, limit: Optional[int] = None) -> bool:
        """Is *path* longer than the OS path-length limit?

        Measures the ABSOLUTE form — the string the filesystem ultimately
        sees. A relative path is resolved against the CWD, which is a guess:
        a caller whose paths resolve against something else (a DCC project
        root, a library file) must resolve them itself first and pass the
        result, or the answer measures the wrong string. Resolving is still
        the right default — measuring a relative path verbatim would silently
        under-report, and a missed over-long path is the failure this exists
        to catch. Empty paths never exceed.

        Parameters:
            path (str): Path to measure (environment variables expanded).
            limit (int, optional): Override the OS limit — pass a stricter
                budget to leave room for a deeper destination tree.

        Returns:
            bool: True when the path is over the limit.
        """
        if not path:
            return False
        cap = FileUtils.path_length_limit() if limit is None else int(limit)
        return len(os.path.abspath(os.path.expandvars(path))) > cap

    @staticmethod
    def free_space(path: str) -> Optional[int]:
        """Return free space (bytes) on the volume that holds *path*.

        Resolves *path* to its nearest existing ancestor (so it works whether
        *path* is a file, a directory, or a not-yet-created child) and queries
        that volume.  Reads volume metadata only -- never opens, reads, or
        hydrates *path* (so it's safe to call on a cloud placeholder).

        Useful for turning an opaque read/write failure into a checkable
        cause: a full or nearly-full volume is a common, concrete reason an
        ``open()`` fails even though ``os.path.isfile`` succeeded (a cloud
        file can't hydrate with no room to land).

        Parameters:
            path (str): Any path on the volume to measure (env vars expanded).

        Returns:
            int | None: Free bytes on the volume, or None if it can't be
                queried (e.g. no part of the path resolves to a real location).
        """
        import shutil

        probe = os.path.expandvars(path)
        # Walk up to the first existing location; disk_usage needs one.
        while probe and not os.path.exists(probe):
            parent = os.path.dirname(probe)
            if parent == probe:  # reached a drive root / relative dead-end
                return None
            probe = parent
        try:
            return shutil.disk_usage(probe).free
        except OSError:
            return None

    @staticmethod
    def is_locked(filepath: str) -> bool:
        """Is *filepath* held open by another process, so it cannot be replaced?

        Windows refuses to delete a file, rename onto it, or truncate it while
        another process holds it without ``FILE_SHARE_DELETE``/
        ``FILE_SHARE_WRITE`` -- the ``[WinError 32] used by another process``
        that a viewer, an editor or a preview causes simply by having the file
        open. POSIX permits all three, so this is nearly always False there,
        which is precisely why the case goes unhandled until it costs a long
        job its output.

        Belongs to the same family as :meth:`free_space`: turn an opaque write
        failure into a checkable cause, and check it BEFORE the work rather
        than at the write that discards it.

        Probes by opening for APPEND -- the cheapest request needing the same
        write access as a replace, and the only one that touches no bytes (no
        truncation, no mtime change). A missing file is not locked (nothing
        holds it) and neither is a directory; both answer False so the caller
        needs no guard.

        Parameters:
            filepath (str): Path to probe (environment variables expanded).

        Returns:
            bool: True when the file exists but cannot be opened for writing.
        """
        fp = os.path.expandvars(filepath)
        if not os.path.isfile(fp):
            return False
        try:
            with open(fp, "ab"):
                return False
        except OSError:
            return True

    @staticmethod
    def locking_processes(filepath: str) -> List[str]:
        """Names of the processes currently holding *filepath* open.

        Diagnostic only. It answers the one question a lock message never
        does -- WHICH process -- turning a hunt into a five-second fix. The
        verdict must always come from :meth:`is_locked`: a lock this cannot
        attribute is still a lock, and this returns an empty list on every
        platform but Windows, when the API is unavailable, and whenever it
        declines to answer.

        Uses the Restart Manager (``rstrtmgr``), the service installers use to
        ask what to close; it needs no elevation and reports the current
        process too, which is worth keeping -- a caller holding its own handle
        is the likeliest lock a caller can actually fix.

        Parameters:
            filepath (str): Path to query (environment variables expanded).

        Returns:
            list[str]: ``"<app name> (PID <n>)"`` per holder, deduplicated and
                sorted. Empty when nothing holds it or nothing can be learned.
        """
        fp = os.path.expandvars(filepath)
        if os.name != "nt" or not os.path.exists(fp):
            return []
        try:
            import ctypes
            from ctypes import wintypes

            rm = ctypes.WinDLL("rstrtmgr")
        except (ImportError, OSError, AttributeError):
            return []

        class _RmUniqueProcess(ctypes.Structure):
            _fields_ = [
                ("dwProcessId", wintypes.DWORD),
                ("ProcessStartTime", wintypes.FILETIME),
            ]

        class _RmProcessInfo(ctypes.Structure):
            # CCH_RM_MAX_APP_NAME 255 and CCH_RM_MAX_SVC_NAME 63, each +1 for
            # the terminator. The struct is passed by size, so these widths are
            # not cosmetic -- shrinking either misaligns every later field.
            _fields_ = [
                ("Process", _RmUniqueProcess),
                ("strAppName", ctypes.c_wchar * 256),
                ("strServiceShortName", ctypes.c_wchar * 64),
                ("ApplicationType", ctypes.c_int),
                ("AppStatus", ctypes.c_ulong),
                ("TSSessionId", wintypes.DWORD),
                ("bRestartable", wintypes.BOOL),
            ]

        ERROR_MORE_DATA = 234
        session = wintypes.DWORD()
        # CCH_RM_SESSION_KEY is a GUID rendered as 32 hex chars, +1 terminator.
        key = ctypes.create_unicode_buffer(33)
        try:
            if rm.RmStartSession(ctypes.byref(session), 0, key) != 0:
                return []
        except OSError:
            return []
        try:
            names = (ctypes.c_wchar_p * 1)(fp)
            if rm.RmRegisterResources(session, 1, names, 0, None, 0, None) != 0:
                return []
            needed, count = ctypes.c_uint(0), ctypes.c_uint(0)
            reasons = wintypes.DWORD()
            rc = rm.RmGetList(
                session,
                ctypes.byref(needed),
                ctypes.byref(count),
                None,
                ctypes.byref(reasons),
            )
            # A first call sized at zero reports what it needs; anything else
            # (including a clean 0 for "nothing holds it") has nothing to read.
            if rc != ERROR_MORE_DATA or not needed.value:
                return []
            infos = (_RmProcessInfo * needed.value)()
            count.value = needed.value
            if (
                rm.RmGetList(
                    session,
                    ctypes.byref(needed),
                    ctypes.byref(count),
                    infos,
                    ctypes.byref(reasons),
                )
                != 0
            ):
                return []
            return sorted(
                {
                    f"{infos[i].strAppName or '?'} (PID {infos[i].Process.dwProcessId})"
                    for i in range(count.value)
                }
            )
        except OSError:
            return []
        finally:
            rm.RmEndSession(session)

    @classmethod
    def describe_lock(cls, filepath: str) -> str:
        """One sentence naming *filepath*'s holder, or "" when it is free.

        The message every caller of :meth:`is_locked` would otherwise assemble
        by hand, so the wording of this failure stays the same wherever it is
        reported. Falsy when the file can be replaced, so it doubles as the
        test. A file that does not exist yet is free here;
        :meth:`describe_unwritable` also asks the folder that will take it.

        Parameters:
            filepath (str): Path to probe (environment variables expanded).

        Returns:
            str: e.g. ``"in use by Google Chrome (PID 8421)"``, or
                ``"in use by another process"`` when the holder cannot be
                named, or ``"read-only"`` when the file's own flag refuses the
                write (a version-control checkout's) -- closing a program
                would not free it. Empty string when the file is not locked.
        """
        if not cls.is_locked(filepath):
            return ""
        if not os.access(os.path.expandvars(filepath), os.W_OK):
            return "read-only"
        holders = cls.locking_processes(filepath)
        return (
            f"in use by {', '.join(holders)}"
            if holders
            else "in use by another process"
        )

    @classmethod
    def describe_unwritable(cls, filepath: str) -> str:
        """Why writing *filepath* would fail, or "" when nothing says it would.

        :meth:`describe_lock` answers for the file itself (held open, or
        read-only); a file that does not exist yet reads as free there, yet it
        still needs a folder that takes a new file. That is proven by creating
        and removing a uniquely named probe file in it, because ``os.access``
        cannot answer: on Windows it reads the read-only attribute alone, so a
        folder whose ACL denies this user passes it. A folder that does not
        exist yet is made at the write inside its nearest existing ancestor,
        so that ancestor is the one probed (nothing is created on the way).

        Parameters:
            filepath (str): The file a write will create or replace
                (environment variables expanded).

        Returns:
            str: :meth:`describe_lock`'s sentence when the file is held or
                read-only; ``"the folder is not writable: <reason>"`` when its
                folder refuses a new file; empty otherwise, so it doubles as
                the test.
        """
        why = cls.describe_lock(filepath)
        if why:
            return why
        folder = os.path.dirname(os.path.abspath(os.path.expandvars(filepath)))
        while not os.path.isdir(folder):
            parent = os.path.dirname(folder)
            if parent == folder:  # nothing on the path exists: no folder to ask
                return ""
            folder = parent
        import uuid

        # Short: the probe spends the folder's path budget (Windows' 260).
        probe = os.path.join(folder, f".write_{uuid.uuid4().hex[:8]}.tmp")
        try:
            os.close(os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except OSError as error:
            return f"the folder is not writable: {error.strerror or error}"
        try:
            os.remove(probe)
        except OSError:
            pass  # a folder that takes a file it will not give back still takes it
        return ""

    @staticmethod
    def format_bytes(size_bytes, unknown: str = "(unknown)") -> str:
        """Render a byte count using the largest unit that keeps the number small.

        GB for >=1 GB, MB for >=1 MB, KB for >=1 KB, otherwise raw bytes. File
        sizes in a single listing routinely span six orders of magnitude (an
        icon next to a 4K texture), so a fixed unit always looks wrong for half
        the rows.

        Parameters:
            size_bytes (int | float | None): Byte count. Non-numeric input is
                returned as ``str(size_bytes)`` so partially-populated records
                render without a guard at every call site.
            unknown (str): Rendered for ``None``.

        Returns:
            str: e.g. "512 bytes", "2.0 KB", "2.00 MB", "3.00 GB".
        """
        if size_bytes is None:
            return unknown
        try:
            n = float(size_bytes)
        except (TypeError, ValueError):
            return str(size_bytes)
        if n >= 1024**3:
            return f"{n / 1024**3:,.2f} GB"
        if n >= 1024**2:
            return f"{n / 1024**2:,.2f} MB"
        if n >= 1024:
            return f"{n / 1024:,.1f} KB"
        return f"{int(n):,} bytes"

    @classmethod
    def format_bytes_delta(cls, before, after, unknown: str = "(unknown)") -> str:
        """Render a ``before -> after`` size transition with a percent delta.

        Parameters:
            before (int | None): Original byte count.
            after (int | None): Resulting byte count.
            unknown (str): Rendered for a missing side.

        Returns:
            str: e.g. "12.00 MB -> 3.00 MB (-75%)". The percentage is omitted
                when either side is missing or *before* is zero.
        """
        rendered = (
            f"{cls.format_bytes(before, unknown)} -> {cls.format_bytes(after, unknown)}"
        )
        try:
            pct = (float(after) - float(before)) / float(before) * 100
        except (TypeError, ValueError, ZeroDivisionError):
            return rendered
        return f"{rendered} ({pct:+.0f}%)"

    @staticmethod
    def create_dir(filepath: str) -> None:
        """Create a directory if one doesn't already exist.

        Parameters:
            filepath (str): The path to where the file will be created.
        """
        fp = os.path.expandvars(filepath)  # convert any env variables to their values.
        try:
            if not os.path.exists(fp):
                os.makedirs(fp)
        except OSError as error:
            print(
                "{} in create_dir\n\t# Error: {}.\n\tConfirm that the following path is correct: #\n\t{}".format(
                    __file__, error, fp
                )
            )

    @staticmethod
    def next_version_path(
        filepath: str,
        format: str = "{stem}_v{n:03d}{ext}",
        start: int = 1,
        extensions: Iterable[str] = (),
    ) -> str:
        """Return the next available versioned path for `filepath`.

        Scans the parent directory for siblings whose names match `format`
        and returns the path with `n` set to one past the highest existing
        version. If the input basename itself matches `format`, its version
        is also used as a floor so the result is always newer than the input.
        `start` is used only when no on-disk version is found AND the input
        basename is not itself versioned; it is a fallback, not a minimum
        floor (an existing v005 returns v006 even if `start=10`).

        Parameters:
            filepath (str): Path used to derive the directory, stem, and ext.
            format (str): Format string with fields `stem`, `ext`, and `n`
                (e.g. "{stem}_v{n:03d}{ext}"). The `n` width controls output
                zero-padding only — matching is width-agnostic.
            start (int): Version returned when no existing match is found.
            extensions (Iterable[str]): Sibling extensions whose versions are
                taken too (see :meth:`next_version_number`); the result keeps
                `filepath`'s own.

        Returns:
            str: The next versioned path (not created on disk).
        """
        fp = os.path.expandvars(filepath)
        directory = os.path.dirname(fp) or "."
        basename = os.path.basename(fp)

        m = FileUtils._version_pattern(
            format, r"(?P<stem>.+?)", r"(?P<ext>\.[^.]+)"
        ).match(basename)
        if m:
            root, real_ext = os.path.splitext(basename)
            stem = m.group("stem") if "stem" in m.re.groupindex else root
            ext = m.group("ext") if "ext" in m.re.groupindex else real_ext
            input_n = int(m.group("n"))
        else:
            stem, ext = os.path.splitext(basename)
            input_n = 0

        highest = (
            FileUtils.next_version_number(
                directory, format, stem=stem, ext=ext, extensions=extensions
            )
            - 1
        )
        floor = max(input_n, highest)
        next_n = floor + 1 if floor else start
        return os.path.join(directory, format.format(stem=stem, ext=ext, n=next_n))

    @staticmethod
    def next_version_number(
        directory: str,
        format: str = "{stem}_v{n:03d}{ext}",
        stem: str = "",
        ext: str = "",
        start: int = 1,
        extensions: Iterable[str] = (),
    ) -> int:
        """Return one past the highest version `format` already holds in `directory`.

        The scan half of :meth:`next_version_path`, for a caller whose name is a
        whole template rather than a stem to decorate -- a counter anywhere in a
        user-typed pattern (``v{n:03d}_hero{ext}``). Files only; matching is
        width-agnostic, so ``{n:03d}`` finds ``v7`` and ``v007`` alike.

        Parameters:
            directory (str): The folder to scan; a missing one holds nothing.
            format (str): A ``str.format`` template with an ``{n}`` field and
                optionally ``{stem}`` / ``{ext}``. Literal braces are doubled.
            stem (str): The value ``{stem}`` matches.
            ext (str): The value ``{ext}`` matches.
            start (int): Returned when nothing matches.
            extensions (Iterable[str]): More values ``{ext}`` matches. A
                deliverable written as several files at once (an ``.fbx`` and
                its ``.glb``) versions as ONE: a number any of them holds is
                taken, so the set stays paired -- and a GLB-only export, which
                leaves no ``.fbx`` behind, still finds its own.

        Returns:
            int: The next free version number.

        Raises:
            ValueError: `format` has no ``{n}`` field, or a field other than
                ``n`` / ``stem`` / ``ext``.
        """
        exts = "|".join(re.escape(e) for e in dict.fromkeys([ext, *extensions]))
        sibling = FileUtils._version_pattern(format, re.escape(stem), f"(?:{exts})")
        highest = 0
        try:
            with os.scandir(os.path.expandvars(directory) or ".") as entries:
                for entry in entries:
                    match = entry.is_file() and sibling.match(entry.name)
                    if match:
                        highest = max(highest, int(match.group("n")))
        except (FileNotFoundError, NotADirectoryError):
            pass
        return highest + 1 if highest else start

    @staticmethod
    def _version_pattern(format: str, stem: str, ext: str) -> "re.Pattern":
        """A regex matching every name `format` renders, ``{n}`` a digit run.

        *stem* / *ext* are regex fragments: a literal value escaped, or a named
        group when the name is being parsed. A second ``{n}`` repeats the first
        (a backreference) rather than opening a second group of the same name.
        """
        import string

        parsed = list(string.Formatter().parse(format))
        fields = {f for _, f, _, _ in parsed if f is not None}
        if "n" not in fields:
            raise ValueError("format must contain an '{n}' field")
        unknown = fields - {"n", "stem", "ext"}
        if unknown:
            raise ValueError(f"unsupported field(s) in format: {sorted(unknown)}")

        parts, counted = [], False
        for literal, field, _spec, _conv in parsed:
            parts.append(re.escape(literal))
            if field == "n":
                parts.append(r"(?P=n)" if counted else r"(?P<n>\d+)")
                counted = True
            elif field == "stem":
                parts.append(stem)
            elif field == "ext":
                parts.append(ext)
        return re.compile("^" + "".join(parts) + "$")

    @staticmethod
    def unique_path(
        folder: str,
        stem: str,
        ext: str,
        taken: Optional[set] = None,
        claims: Optional[Union[Mapping, Iterable[str]]] = None,
        owners: Iterable[str] = (),
        avoid: Iterable[str] = (),
    ) -> str:
        """``<folder>/<stem><ext>``, or the first ``<stem>_<k><ext>`` this write may take.

        The one naming rule for a batch of outputs that must land neither on
        each other nor on a file something outside the batch still reads. A
        spelling is passed over when

        * *taken* holds it: an output earlier in this batch. The chosen path
          is added to it, so one set threads a whole batch together;
        * *avoid* holds it: a file the batch still needs (a source it has not
          consumed yet);
        * a reader outside *owners* claims its file name. *claims* maps a file
          name to what reads it, so a name read only by the *owners* of this
          write (an object re-baking its own map) stays theirs to replace,
          while a name anyone else reads does not. A plain collection of names
          claims each one outright.

        Only these three decide. The disk is not consulted, so a file nobody
        claims is simply replaced -- a re-run writing over its own output.
        Paths compare the way the filesystem does (``os.path.normcase``), file
        names without case.

        Parameters:
            folder (str): The directory the file goes in.
            stem (str): The name without its extension (``Crate_Lightmap``).
            ext (str): The extension, with or without its dot; or, from an
                underscore on, all of the name that stays behind the number
                (``_horizon.png``).
            taken (set): This batch's outputs so far, updated in place. ``None``
                starts an empty one.
            claims (Mapping | Iterable[str]): ``{file_name: readers}``, or file
                names claimed outright.
            owners (Iterable[str]): The readers this write replaces.
            avoid (Iterable[str]): Paths that must not be written.

        Returns:
            str: The chosen path, ``os.path.join(folder, <file name>)``.
        """
        ext = ext if not ext or ext.startswith((".", "_")) else f".{ext}"
        taken = set() if taken is None else taken
        if isinstance(claims, Mapping):
            readers = {str(k).lower(): frozenset(v or ()) for k, v in claims.items()}
        else:  # names claimed outright: no owner can take one back
            readers = {str(k).lower(): None for k in claims or ()}
        owners = frozenset(owners)

        def key(path: str) -> str:
            return os.path.normcase(os.path.abspath(path))

        blocked = {key(p) for p in taken} | {key(p) for p in avoid}
        k = 0
        while True:
            candidate = os.path.join(
                folder, f"{stem}{ext}" if k == 0 else f"{stem}_{k}{ext}"
            )
            k += 1
            if key(candidate) in blocked:
                continue
            claim = readers.get(os.path.basename(candidate).lower(), frozenset())
            if claim is None or claim - owners:
                continue
            taken.add(candidate)
            return candidate

    @staticmethod
    def get_dir_contents(
        dirPath,
        content="file",
        recursive=False,
        num_threads=1,
        inc_files=[],
        exc_files=[],
        inc_dirs=[],
        exc_dirs=[],
        group_by_type=False,
    ):
        """Get the contents of a directory and any of its children.

        Parameters:
            dirPath (str): The path to the directory.
            content (str/list): Return files and directories. Can be a single string or a list of strings.
                                      (valid: 'file'(default), 'filename', 'filepath', 'dir', 'dirpath')
            recursive (bool): When False, return the contents of the root dir only. When True, includes sub-directories.
            num_threads (int): Specifies the number of threads to use for processing directories and files.
                           A value of 1 (default) or 0 means no multithreading, -1 means use all available cores.
            inc_files (str/list): Include only specific files.
            exc_files (str/list): Exclude specific files.
            inc_dirs (str/list): Include only specific child directories.
            exc_dirs (str/list): Exclude specific child directories.
            group_by_type (bool): When set to True, returns a dictionary where each key corresponds to a 'content',
                                  and the value is a list of items of that type.
        Returns:
            list/dict: A list or dictionary containing the results based on the `content` and `group_by_type` parameters.
                Each directory's entries come in NTFS order (upper-cased, then as written) on every file
                system, and a recursive listing walks depth first in that order.

        Examples:
            # Example 1: Basic usage with default `content`
            result = get_dir_contents('/path/to/directory')

            # Example 2: Specifying multiple return types
            result = get_dir_contents('/path/to/directory', content=['filename', 'filepath'])

            # Example 3: Using the `group_by_type` flag
            result = get_dir_contents('/path/to/directory', content=['filename', 'filepath'], group_by_type=True)
            result['filename']  # ['file1', 'file2', ...],
            result['filepath']  # ['/path/to/file1', '/path/to/file2', ...]

        """
        from itertools import chain

        path = os.path.expandvars(dirPath)
        options = IterUtils.make_iterable(content)
        options_set = set(options)  # Fast lookup for option checks

        # Pre-determine which types we need to collect
        need_files = bool(options_set & {"file", "filename", "filepath"})
        need_dirs = bool(options_set & {"dir", "dirpath"})

        # Check if filtering is needed
        has_file_filter = bool(inc_files or exc_files)
        has_dir_filter = bool(inc_dirs or exc_dirs)

        grouped_result = {opt: [] for opt in options}

        def listing_order(name):
            # What NTFS returns, so Windows results stay as they were; a Linux
            # file system lists a directory in no particular order.
            return (name.upper(), name)

        # Non-recursive: use scandir for single directory (faster than os.walk)
        if not recursive:
            try:
                with os.scandir(path) as entries:
                    files = []
                    dirs = []
                    for entry in entries:
                        if entry.is_file() and need_files:
                            files.append(entry.name)
                        elif entry.is_dir() and need_dirs:
                            dirs.append(entry.name)

                    # Apply filters only if needed
                    if has_file_filter and files:
                        files = IterUtils.filter_list(files, inc_files, exc_files)
                    if has_dir_filter and dirs:
                        dirs = IterUtils.filter_list(dirs, inc_dirs, exc_dirs)
                    files.sort(key=listing_order)
                    dirs.sort(key=listing_order)

                    # Build results based on requested options
                    for opt in options:
                        if opt == "file":
                            grouped_result[opt] = files
                        elif opt == "filename":
                            grouped_result[opt] = [
                                os.path.splitext(f)[0] for f in files
                            ]
                        elif opt == "filepath":
                            grouped_result[opt] = [os.path.join(path, f) for f in files]
                        elif opt == "dir":
                            grouped_result[opt] = dirs
                        elif opt == "dirpath":
                            grouped_result[opt] = [os.path.join(path, d) for d in dirs]
            except OSError:
                pass  # Return empty results on error

            return (
                grouped_result
                if group_by_type
                else list(chain.from_iterable(grouped_result.values()))
            )

        # Recursive mode
        def process_directory(root, dirs, files):
            # Dir filtering already happened in walk_pruned (which prunes the
            # walk itself); re-filtering here would wrongly re-drop children
            # inside an included subtree. Only files still need filtering.
            if has_file_filter:
                files = IterUtils.filter_list(files, inc_files, exc_files)

            temp_result = {}
            for opt in options:
                if opt == "dir":
                    temp_result[opt] = dirs
                elif opt == "dirpath":
                    temp_result[opt] = [os.path.join(root, d) for d in dirs]
                elif opt == "file":
                    temp_result[opt] = files
                elif opt == "filename":
                    temp_result[opt] = [os.path.splitext(f)[0] for f in files]
                elif opt == "filepath":
                    temp_result[opt] = [os.path.join(root, f) for f in files]

            return temp_result

        def walk_pruned(base):
            # Prune excluded/non-included dirs in-place so os.walk (topdown)
            # never descends into them; otherwise files under a filtered
            # subtree would still be collected.
            #
            # inc_dirs selects SUBTREES: once a directory matches, all of its
            # descendants are included (only exc_dirs still applies below it).
            # Re-applying inc at every depth silently dropped everything under
            # a matched dir whose children didn't also match the pattern.
            inc_roots: set = set()

            def _under_inc(root):
                # inc_roots entries are already normcased; is_under normcases
                # both sides again, which is idempotent.
                return any(FileUtils.is_under(root, p) for p in inc_roots)

            for root, dirs, files in os.walk(base, topdown=True):
                dirs.sort(key=listing_order)  # In place: the walk descends in it.
                if has_dir_filter:
                    if inc_dirs and _under_inc(root):
                        dirs[:] = IterUtils.filter_list(dirs, None, exc_dirs)
                    else:
                        dirs[:] = IterUtils.filter_list(dirs, inc_dirs, exc_dirs)
                        if inc_dirs:
                            for d in dirs:
                                inc_roots.add(os.path.normcase(os.path.join(root, d)))
                yield root, dirs, sorted(files, key=listing_order)

        if num_threads == -1 or num_threads > 1:
            import multiprocessing
            from concurrent.futures import ThreadPoolExecutor

            num_cores = (
                multiprocessing.cpu_count() if num_threads == -1 else num_threads
            )
            with ThreadPoolExecutor(max_workers=num_cores) as executor:
                # Pass a copy of dirs so workers never touch the walker's list;
                # results are taken in walk order, not as they complete.
                futures = [
                    executor.submit(process_directory, root, list(dirs), files)
                    for root, dirs, files in walk_pruned(path)
                ]

                for future in futures:
                    data = future.result()
                    for opt in options:
                        grouped_result[opt].extend(data[opt])
        else:
            for root, dirs, files in walk_pruned(path):
                data = process_directory(root, dirs, files)
                for opt in options:
                    grouped_result[opt].extend(data[opt])

        return (
            grouped_result
            if group_by_type
            else list(chain.from_iterable(grouped_result.values()))
        )

    @staticmethod
    def open_explorer(path: str, create_dir: bool = False, logger=None) -> bool:
        """Open the file explorer at the given path.

        Parameters:
            path (str): The path to open.
            create_dir (bool): If True, create the directory if it doesn't exist.
            logger (logging.Logger, optional): Logger to output warnings/errors.

        Returns:
            bool: True if successful, False otherwise.
        """
        import subprocess

        if not path:
            if logger:
                logger.warning("open_explorer: No path provided.")
            return False

        path = os.path.expandvars(path)

        if create_dir and not os.path.exists(path):
            try:
                os.makedirs(path)
            except OSError as e:
                if logger:
                    logger.error(
                        f"open_explorer: Failed to create directory {path}: {e}"
                    )
                return False

        if not os.path.exists(path):
            if logger:
                logger.warning(f"open_explorer: Path does not exist: {path}")
            return False

        try:
            if sys.platform == "win32":
                os.startfile(path)
            elif sys.platform == "darwin":
                subprocess.Popen(["open", path])
            else:
                from pythontk.core_utils.app_launcher import AppLauncher

                subprocess.Popen(["xdg-open", path], env=AppLauncher.desktop_env())
            return True
        except Exception as e:
            if logger:
                logger.error(f"open_explorer: Failed to open path {path}: {e}")
            return False

    @staticmethod
    def get_file_contents(
        filepath: str,
        as_list: bool = False,
        encoding: str = "utf-8",
        default: Optional[Union[str, List[str]]] = None,
    ) -> Optional[Union[str, List[str]]]:
        """Read a text file, whole or as a list of lines, or return *default*.

        Deliberately lenient -- `errors="replace"` says so -- so a read failure
        answers *default* rather than raising. The parameter exists so that
        contract is visible in the SIGNATURE: it used to live only in this
        docstring, and a caller that had not read it fed the None straight on.
        Measured 2026-08-20: `_PkgVersionUtils.update_version` handed it to
        `enumerate` and raised `TypeError: 'NoneType' object is not iterable`
        mid version-bump, nowhere near the read that failed.

        Mirrors :meth:`read_json`'s shape, the sibling primitive for the same
        "cannot be read" case. *default* is last rather than second so no
        positional caller of the older signature changes meaning.

        Parameters:
            filepath (str): The path to an existing text based file.
            as_list (bool): Return as a list of lines rather than one string.
            encoding (str): The encoding to use when reading the file.
            default: Returned when the read fails. Pass `[]` alongside
                `as_list=True`, or `""`, to give a caller something it can
                iterate without a None check.

        Returns:
            (list/str/None) The lines when `as_list`, otherwise the whole text;
            *default* (None unless given) when an OSError is caught, whose
            traceback is printed to stderr either way.
        """
        try:
            with open(filepath, "r", encoding=encoding, errors="replace") as f:
                return f.readlines() if as_list else f.read()
        except OSError:
            traceback.print_exc()
            return default

    @staticmethod
    def write_to_file(filepath, lines):
        """Write the given list contents to the given file.

        Parameters:
            filepath (str): The path to an existing text based file.
            lines (list): A list of strings to write to the file.
        """
        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.writelines(lines)
        except OSError:
            traceback.print_exc()

    @staticmethod
    def read_json(filepath, default=None, encoding: str = "utf-8"):
        """Parse the JSON document at *filepath*, or return *default*.

        Tolerant of BOTH halves of "cannot be read": the file being absent or
        unreadable (``OSError``) and its contents not being JSON
        (``ValueError``, which ``json.JSONDecodeError`` subclasses). The
        package previously re-derived this with at least six different catch
        sets -- ``JSONDecodeError`` alone, ``ValueError``,
        ``(OSError, ValueError)``, ``FileNotFoundError`` ... -- which are not
        equivalent: ``JSONDecodeError`` does not catch a missing file, so half
        the call sites raised where the other half fell back.

        Parameters:
            filepath (str): Path to the JSON document.
            default: Returned when the file cannot be read or parsed.
            encoding (str): Text encoding (default "utf-8").

        Returns:
            The decoded document, or *default*.
        """
        try:
            with open(filepath, "r", encoding=encoding) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return default

    @classmethod
    def write_json(
        cls,
        filepath,
        data,
        *,
        indent=2,
        encoding: str = "utf-8",
        sort_keys: bool = False,
    ) -> None:
        """Serialize *data* to *filepath* atomically, creating parent dirs.

        Serializes BEFORE touching the file, which is the whole difference
        from the retired :meth:`set_json`: that one truncated the target and
        then serialized, so a value ``json`` could not encode destroyed the
        previous contents. Here an unencodable value raises with the existing
        file untouched, and the write itself goes through
        :meth:`atomic_write_text`, so a reader sees either the old document or
        the complete new one.

        Parameters:
            filepath (str): Destination path; missing parents are created.
            data: Any JSON-serializable value.
            indent: ``json.dumps`` indent; ``None`` for the compact form.
            encoding (str): Text encoding (default "utf-8").
            sort_keys (bool): Sort object keys, for a stable diff.

        Raises:
            TypeError: *data* is not JSON-serializable (before any write).
        """
        content = json.dumps(data, indent=indent, sort_keys=sort_keys)
        parent = os.path.dirname(os.path.abspath(os.fspath(filepath)))
        if parent:
            os.makedirs(parent, exist_ok=True)
        cls.atomic_write_text(filepath, content, encoding=encoding)

    @staticmethod
    def replace_file(src: str, dst: str) -> None:
        """``os.replace(src, dst)`` that waits out a momentary Windows lock.

        A sync client, a virus scanner or the search indexer opens a file just
        after it changes, and for that moment Windows refuses to rename onto or
        away from it (``WinError 5`` / ``32``) -- on a synced drive, routinely
        the second quick rewrite of the same small file. Retried, then raised;
        any other error raises at once, as before.

        The moment lasts as long as that reader takes to read the file
        through, so the wait grows with it: about a second for a small file,
        plus a tenth of a second per MiB of *src*, capped at a minute. A flat
        second lost two in-place passes on a freshly written 218 MB FBX in a
        synced export folder (production, 2026-10-07).

        Parameters:
            src: The finished file.
            dst: The path it replaces (or takes, when absent).

        Raises:
            OSError: whatever ``os.replace`` raises once the wait is over, or
                at once for anything but a momentary lock.
        """
        _HeldFile.replace(src, dst)

    @staticmethod
    def atomic_write_text(filepath: str, content: str, encoding: str = "utf-8") -> None:
        """Write text to a file atomically.

        :meth:`atomic_write` with a text writer: the text goes to a ``.part``
        beside the target, flushed to disk, then renamed onto it. The rename
        is atomic on POSIX and Windows, so readers either see the old file or
        the complete new file — never a partial write. This matters for
        cloud-synced directories and for any file other processes may read
        while we're writing. A write that fails leaves the target untouched
        and takes its ``.part`` with it; one a killed process left behind is
        swept, once stale, by a later write into the same folder.

        The result has the mode any write would give it: an existing file keeps
        its own, a new one gets ``0o666`` less the umask. ``tempfile`` creates
        ``0o600``, and ``os.replace`` keeps the temp's mode, so on POSIX every
        rewrite of a shared file (the scene-data sidecar beside a delivery) left
        it readable by its owner alone.

        Parameters:
            filepath (str): Destination path; its directory must exist.
            content (str): Text to write.
            encoding (str): Text encoding (default "utf-8").

        Raises:
            OSError: The write or the promotion failed (target unchanged).
        """
        import stat

        filepath = os.fspath(filepath)

        def write(part: str) -> None:
            # Text mode, as the writer always was: "\n" lands as os.linesep.
            with open(part, "w", encoding=encoding) as tmp:
                tmp.write(content)
                tmp.flush()
                os.fsync(tmp.fileno())
            if os.name == "posix":
                try:
                    os.chmod(part, stat.S_IMODE(os.stat(filepath).st_mode))
                except FileNotFoundError:
                    pass  # a new file keeps the umask'd mode it was created with

        FileUtils.atomic_write(filepath, write)

    #: Seconds between two sweeps of one folder's stale ``.part`` files by
    #: :meth:`atomic_write` in one process.
    _ATOMIC_SWEEP_INTERVAL = 600.0
    #: :meth:`atomic_write`'s temp store prefix: a dot name, hidden on POSIX
    #: and skipped by every listing that skips dot files (``.atomic_<hex>.part``).
    _ATOMIC_PREFIX = ".atomic"

    @staticmethod
    def atomic_write(
        target: str, write: Callable[[str], Any], promote: bool = True, typed: bool = False
    ) -> str:
        """Produce *target* through *write*, so no reader meets a partial file.

        *write* is handed a sibling ``.atomic_<hex>.part`` path (a short dot
        name, so the temp never costs a deep target its path budget) and
        leaves the whole file there however it likes -- a stream, a copy, a
        subprocess. Beside the
        target, so the ``os.replace`` that promotes it is a rename within one
        volume, atomic on POSIX and Windows: a reader sees the previous file or
        the complete new one. A raise inside *write* (disk full is the realistic
        case for a multi-hundred-MB payload) removes the partial file and leaves
        *target* as it was, and so does a promotion that fails.

        Why a copy needs this: ``shutil.move`` renames only within one volume
        -- on Windows not even then, over an existing file -- and otherwise
        copies straight onto the destination, which truncates it before a byte
        of the new file is written.

        The ``.part`` is a :class:`TempArtifacts` allocation, so one stranded by
        a process that dies mid-write is swept, once stale, by a later write
        into the same directory -- at most once every few minutes per folder
        in a process (``sweep_interval``), so a batch of sidecars saved into
        one folder does not rescan it per file. :meth:`atomic_write_text` is
        this, for text.

        Parameters:
            target: The file to produce or replace; its directory must exist.
            write: Called with the ``.part`` path; leaves the complete file there.
            promote: ``False`` returns the written ``.part`` unpromoted, for a
                caller that must release a handle on *target* first (Windows
                refuses to replace a file that is open or memory-mapped); that
                caller owns the ``os.replace``.
            typed: Give the ``.part`` the target's own extension after it, for an
                application that goes by a file's extension.

        Returns:
            *target*, or the ``.part`` path when *promote* is ``False``.

        Raises:
            Whatever *write* raises, and ``OSError`` from the promotion --
            *target* unchanged either way.
        """
        import secrets

        from pythontk.file_utils.temp_artifacts import TempArtifacts

        target = os.fspath(target)
        scratch = TempArtifacts(
            FileUtils._ATOMIC_PREFIX,
            policy="scoped",
            dir=os.path.dirname(os.path.abspath(target)),
            sweep_interval=FileUtils._ATOMIC_SWEEP_INTERVAL,
        )
        # A short random name, not the store's full tag: the part spends the
        # TARGET folder's path budget, and a deep target must not fail on its
        # temp alone (Windows' 260). 48 random bits between writers of one
        # folder in one moment.
        kind = os.path.splitext(target)[1] if typed else ""
        part = scratch.path(extension=f".part{kind}", name=secrets.token_hex(6))
        try:
            write(part)
            if promote:
                FileUtils.replace_file(part, target)
        except BaseException:
            scratch.cleanup()
            raise
        return target if promote else part

    @staticmethod
    def find_mapped(mapped: Any, sub: bytes, start: int = 0) -> int:
        """Where *sub* first stands in the memory map *mapped* from *start* on; -1 where
        it does not: ``mmap.find``, which kills the process on some files.

        Before Python 3.11.5 it reads one byte past the map, and a file that fills its
        last page has none there (measured on 3.11.4, Maya 2025's, with files under
        30 KB: a small FBX, one in 256)."""
        size, tail = len(mapped), len(mapped) - len(sub)
        at = mapped.find(sub, start, size - 1)
        return tail if at < 0 and tail >= start and mapped[tail:size] == sub else at

    @staticmethod
    @contextmanager
    def previous_kept(target: str) -> Iterator[None]:
        """Keep the file at *target* until the body has written it anew, whole.

        :meth:`atomic_write` for a writer that is handed the final path and
        cannot be given another: an application's exporter that states the path
        in the file, or whose hook runs after its path is settled. The file
        that was there stays in place while the body runs, so what watches the
        folder (a game engine, a sync client) does not see it gone; a copy
        waits beside it under a ``.part`` name, deleted once the body is done.
        When the body raises, or leaves no file, the previous one is back, its
        time included; where there was none, what the body left is deleted. So
        nobody takes half a file for a whole one. One that cannot be put back is
        said, with the copy's name.

        Where the disk has no room for the copy, the file itself is set aside.
        One that can be neither copied nor renamed is written over as it would
        have been.

        Parameters:
            target: The file the body writes; it need not exist yet.
        """
        import secrets
        import shutil

        from pythontk.file_utils.temp_artifacts import TempArtifacts

        target = os.fspath(target)
        aside: Optional[str] = None
        was = os.stat(target) if os.path.isfile(target) else None
        if was:
            part = TempArtifacts(
                FileUtils._ATOMIC_PREFIX,
                policy="scoped",
                dir=os.path.dirname(os.path.abspath(target)),
                sweep_interval=FileUtils._ATOMIC_SWEEP_INTERVAL,
            ).path(extension=".part", name=secrets.token_hex(6))
            # copyfile, not copy2: a copy as old as its file would be stale to a sweep.
            for keep in (shutil.copyfile, FileUtils.replace_file):
                with suppress(OSError):
                    keep(target, part)
                    aside = part
                    break
            else:
                with suppress(OSError):  # the half copy a full disk left
                    os.remove(part)

        def put_back() -> None:
            now = os.stat(target) if os.path.isfile(target) else None
            if now and (now.st_mtime_ns, now.st_size) == (was.st_mtime_ns, was.st_size):
                with suppress(OSError):  # never written: read-only, or held by a reader
                    os.remove(aside)
                return
            try:
                try:
                    FileUtils.replace_file(aside, target)
                except OSError:  # held open against a rename, not against a write
                    shutil.copyfile(aside, target)
                    os.remove(aside)
                os.utime(target, ns=(was.st_atime_ns, was.st_mtime_ns))
            except OSError as error:
                logging.getLogger(__name__).error(
                    "%s is not as it was before the write (%s). That file is %s: take it from there, "
                    "for a later write into the folder clears it away.",
                    *(target, error, aside),
                )
                raise

        try:
            yield
        except BaseException:
            with suppress(OSError):
                if aside is not None:
                    put_back()
                elif was is None:
                    os.remove(target)
            raise
        if aside is None:
            return
        if os.path.isfile(target):
            with suppress(OSError):
                os.remove(aside)
        else:  # The body's writer deleted it, wrote nothing and said nothing.
            put_back()

    @classmethod
    def deliver_file(cls, staged: str, destination: str) -> Tuple[str, Optional[str]]:
        """Put the finished *staged* file at *destination*, or park it beside.

        Copied into a ``.part`` beside the destination and promoted
        (:meth:`atomic_write`): the stage is usually another volume, where a
        rename cannot reach, and a half-copied file never takes the
        destination's name. A destination held open (a viewer, a sync client
        uploading it) refuses the promotion; the finished file is then moved
        beside it as ``<stem>_unplaced_vNNN<ext>`` (:meth:`next_version_path`),
        so a run's output is never lost with its stage. Built for exporters that
        finish a file locally and deliver it once into a synced folder
        (mayatk / blendertk Scene Exporter, 2026-10-08).

        Parameters:
            staged: The finished file.
            destination: Where it ships.

        Returns:
            ``(path, None)`` when it landed at *destination*; ``(path, reason)``
            when it did not -- *path* the parked copy, or *staged* itself when
            the destination's folder takes no file at all.
        """
        import shutil

        try:
            cls.copy_file(
                staged, os.path.dirname(destination), os.path.basename(destination)
            )
            return destination, None
        except OSError as e:
            reason = cls.describe_lock(destination) or str(e)
        parked = cls.next_version_path(
            destination, format="{stem}_unplaced_v{n:03d}{ext}"
        )
        try:
            shutil.move(staged, parked)
        except OSError:
            # Across volumes a move is a copy first, and one cut short (the
            # disk the delivery just filled) leaves a truncated file under a
            # name that reads as the finished output. The stage still holds it.
            if os.path.exists(staged):
                try:
                    os.remove(parked)
                except OSError:
                    pass
            parked = staged
        return parked, reason

    @staticmethod
    def copy_file(
        file_path: str,
        destination: str,
        new_name: Optional[str] = None,
        overwrite: bool = True,
        create_dir: bool = True,
    ) -> str:
        """Copies a file to a specified folder, ensuring the folder exists.

        Atomic (:meth:`atomic_write`): the copy goes to a ``.part`` beside the
        target and replaces it in one move, so a failed copy (disk full, an
        I/O error) leaves an existing target whole and no partial file under
        its name. Data and metadata, as ``shutil.copy2``.

        Parameters:
            file_path (str): Path to the file to be copied.
            destination (str): Target directory.
            new_name (str, optional): New name for the copied file.
            overwrite (bool, optional): Allow overwriting an existing file.
            create_dir (bool, optional): Auto-create destination dir.

        Returns:
            str: Path to the copied file.
        """
        import shutil

        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        if create_dir:
            os.makedirs(destination, exist_ok=True)

        file_name = new_name or os.path.basename(file_path)
        destination_path = os.path.join(destination, file_name)

        if not overwrite and os.path.exists(destination_path):
            raise FileExistsError(f"File already exists: {destination_path}")

        FileUtils.atomic_write(
            destination_path, lambda part: shutil.copy2(file_path, part)
        )
        return destination_path

    @classmethod
    def move_file(
        cls,
        file_path: Union[str, List[Union[str, Tuple[str, str]]]],
        destination: str,
        new_name: Optional[str] = None,
        overwrite: bool = True,
        create_dir: bool = True,
        verbose: bool = False,
    ) -> Union[str, List[str]]:
        """Moves one or more files to a specified folder.

        Parameters:
            file_path (str | list): File path or list of file paths (or (dir, filename) tuples).
            destination (str): Folder to move files into.
            new_name (str, optional): Rename a single file. Ignored when moving multiple files.
            overwrite (bool): Whether to overwrite existing files.
            create_dir (bool): Create the destination folder if it doesn't exist.
            verbose (bool): Print each move result.

        Returns:
            str | list: New file path(s).
        """
        file_paths = IterUtils.make_iterable(file_path)
        results = []

        if create_dir:
            os.makedirs(destination, exist_ok=True)

        for entry in file_paths:
            if isinstance(entry, tuple):
                dir_path, filename = entry
                src_path = os.path.join(dir_path, filename).replace("\\", "/")
            else:
                src_path = entry.replace("\\", "/")

            if not os.path.exists(src_path):
                raise FileNotFoundError(f"File not found: {src_path}")

            name = (
                new_name
                if isinstance(file_path, str) and new_name
                else os.path.basename(src_path)
            )
            dst_path = os.path.join(destination, name)

            if not overwrite and os.path.exists(dst_path):
                raise FileExistsError(f"File already exists: {dst_path}")
            cls._move_into_place(src_path, dst_path)
            dst_path = dst_path.replace("\\", "/")

            if verbose:
                print(f"Moved: {src_path} -> {dst_path}")

            results.append(dst_path)

        return (
            results[0]
            if isinstance(file_path, str) and not isinstance(file_path, (list, tuple))
            else results
        )

    @staticmethod
    def _move_into_place(src: str, dst: str) -> None:
        """Move *src* to *dst*, never deleting or truncating *dst* on the way.

        On one volume a move is a rename, atomic already -- onto a free *dst*,
        or over an existing one by one :meth:`replace_file` -- and a refusal
        leaves *src* where it was and *dst* as it was, so the caller can retry
        under another name (a destination held open by a DCC's texture cache
        is the usual cause). Across volumes a move is a
        copy, so it is staged beside *dst* and swapped in by one
        :meth:`replace_file`: a failure anywhere leaves *dst* as it was, or
        absent, and a swap that fails puts *src* back. Deleting first and
        moving second lost both when the move failed (a full disk, a folder the
        user cannot write), and a cross-volume move straight onto *dst* left it
        truncated.

        The stage is a hidden sibling no :class:`TempArtifacts` sweep matches.
        A moved file keeps its source's mtime, so a week-old source staged as an
        ``atomic_write_*`` temp read as stale to the sweep any concurrent
        :meth:`atomic_write` into the folder runs first, and was deleted between
        the stage and the swap (a thread-pooled texture archive lost the
        textures it moved). A process killed mid-move leaves the stage whole
        where the log line names it, never swept.

        Raises:
            OSError: The move or the swap failed; *dst* is untouched.
        """
        import errno
        import logging
        import shutil
        import uuid

        if not os.path.exists(dst):
            parent = os.path.dirname(os.path.abspath(dst))
            if os.stat(src).st_dev == os.stat(parent).st_dev:
                shutil.move(src, dst)  # a rename here; one patch point for tests
                return
        else:
            # Not staged on one volume: the stage's fixed-length name is
            # LONGER than a short dst's own, so beside a dst near a path's 260
            # characters (Maya is not long-path aware) it could not exist, and
            # the overwrite failed where the rename alone succeeds.
            try:
                FileUtils.replace_file(src, dst)
                return
            except OSError as error:
                if error.errno != errno.EXDEV:
                    raise
        # A fixed-length name, as atomic_write_text's: one built on dst's name
        # (+23 characters) could not exist beside a dst near a limit -- a
        # name's 255 characters, a path's 260 in a process that is not
        # long-path aware -- and every overwrite into it failed.
        staged = os.path.join(
            os.path.dirname(os.path.abspath(dst)), f".{uuid.uuid4().hex[:12]}.moving"
        )
        log = logging.getLogger(__name__)
        try:
            shutil.move(src, staged)
        except BaseException:
            if os.path.lexists(staged):
                if os.path.isfile(src) and not os.path.isdir(staged):
                    # A file's unlink is all or nothing: src is whole, so the
                    # stage is a partial or duplicate copy.
                    try:
                        os.remove(staged)
                    except OSError:
                        pass
                else:
                    # src is gone, or a directory the move may have part
                    # emptied: the stage can hold the only whole copy.
                    log.error(
                        "move_file: interrupted; %s is (partly) at %s", src, staged
                    )
            raise
        try:
            FileUtils.replace_file(staged, dst)
        except BaseException:
            try:
                shutil.move(staged, src)
            except BaseException:
                log.error("move_file: could not restore %s; it is at %s", src, staged)
            raise

    @classmethod
    def import_files(
        cls,
        paths: Iterable[str],
        folder: Optional[str],
        mode: str = "copy",
        on_conflict: Union[str, Callable[[str], bool]] = "reuse",
        validate: Optional[Callable[[str], Tuple[bool, str]]] = None,
        strict: bool = False,
    ) -> dict:
        """Bring *paths* into a project *folder*, or take them where they are.

        One import policy a panel and a script share (the HDR Manager's Add of
        an HDR into ``sourceimages``, through ``HdrManager.import_hdrs``). Each
        file, in order:

        1. *validate* refuses a source it fails, in every mode
           (``ImgUtils.validate_image_integrity``: a partly synced cloud file is
           never imported).
        2. ``mode="link"`` takes the source where it is.
        3. A source already anywhere under *folder* is taken in place.
        4. ``"copy"`` / ``"move"`` bring it to ``<folder>/<name>``: copied
           atomically (:meth:`copy_file`), moved without ever truncating the
           destination (:meth:`move_file`). A same-named file already there is
           *on_conflict*'s: ``"reuse"`` takes it when *validate* passes it and
           refuses the source when not, so an existing file is never clobbered
           by default; ``"overwrite"`` replaces it; a callable decides (the
           panel's prompt) -- True replaces it, False cancels the import there.

        A refused source, or a copy or move that fails, is left out (logged, with
        why) and the rest go on; under *strict* the first refusal stops the
        import instead, so the one file a user picked by hand can be explained
        rather than counted.

        Parameters:
            paths: The files to import.
            folder: The project folder. "copy" / "move" need it to exist; "link"
                does not read it.
            mode: ``"copy"``, ``"move"`` or ``"link"``.
            on_conflict: ``"reuse"``, ``"overwrite"``, or ``(existing) -> bool``.
            validate: ``(path) -> (ok, reason)``; None takes every file.
            strict: Stop at the first refusal (``failed``) instead of leaving
                it out.

        Returns:
            dict: ``added`` -- each file now usable, in order (its place in
            *folder*, or the source where it is); ``skipped`` -- ``[(source,
            reason)]``, each left out; ``io`` -- whether a file was copied or
            moved; ``failed`` -- under *strict*, the refusal that stopped the
            import, ``{"path", "reason", "destination"}`` (``destination`` None
            when *validate* refused the source itself), else None;
            ``cancelled`` -- whether *on_conflict* declined.

        Raises:
            ValueError: An unknown *mode* or *on_conflict*, or "copy" / "move"
                without an existing *folder* (worded for the user: a panel
                shows it as it is).
        """
        import logging

        log = logging.getLogger(__name__)
        if mode not in ("copy", "move", "link"):
            raise ValueError(f"Unknown import mode {mode!r}: copy, move or link.")
        if not callable(on_conflict) and on_conflict not in ("reuse", "overwrite"):
            raise ValueError(
                f"Unknown on_conflict {on_conflict!r}: reuse, overwrite or a callable."
            )
        if mode != "link" and not (folder and os.path.isdir(folder)):
            raise ValueError(
                f"No folder to {mode} into: {folder} does not exist."
                if folder
                else f"No folder to {mode} into: set a project first."
            )
        result = {
            "added": [],
            "skipped": [],
            "io": False,
            "failed": None,
            "cancelled": False,
        }

        def refuse(path: str, reason: str, destination: Optional[str] = None) -> bool:
            """Leave *path* out; True when that stops the import (*strict*)."""
            log.warning("Not imported: %s (%s)", path, reason)
            if strict:
                result["failed"] = {
                    "path": path,
                    "reason": reason,
                    "destination": destination,
                }
                return True
            result["skipped"].append((path, reason))
            return False

        for path in paths:
            if validate is not None:
                ok, reason = validate(path)
                if not ok:
                    if refuse(path, reason):
                        break
                    continue
            if mode == "link":
                result["added"].append(path)
                continue
            if cls.is_under(path, folder):
                result["added"].append(os.path.normpath(path))
                continue
            final = os.path.normpath(os.path.join(folder, os.path.basename(path)))
            if os.path.exists(final):
                if callable(on_conflict):
                    if not on_conflict(final):
                        result["cancelled"] = True
                        break
                elif on_conflict == "reuse":
                    ok, reason = validate(final) if validate else (True, "")
                    if ok:
                        result["added"].append(final)
                        continue
                    if refuse(path, f"{final} exists and is unusable ({reason})", final):
                        break
                    continue
            try:
                if mode == "copy":
                    cls.copy_file(path, folder)
                else:
                    cls.move_file(path, folder)
            except OSError as error:
                if refuse(path, str(error), final):
                    break
                continue
            result["added"].append(final)
            result["io"] = True
        return result

    @classmethod
    def remove_files(
        cls,
        paths: Iterable[str],
        warn: Optional[Callable[[str], Any]] = None,
        keep: Iterable[str] = (),
    ) -> List[str]:
        """Remove each file of *paths* still on disk; return the ones removed.

        A cleanup's one call: a path already gone, empty or repeated is
        skipped, a folder is never removed, a file one of *keep* names
        (:meth:`is_same_file`: however spelled) stays, and a file that cannot
        go -- held open by another program, read-only -- stays, and *warn*
        gets one message naming each with its reason (:meth:`describe_lock`),
        where a hand-written ``except OSError: pass`` left it unsaid.

        Weighed: :meth:`move_to_trash` keeps a file restorable and touches
        nothing where the trash would not keep it;
        :meth:`FileDependencies.remove_superseded` sets aside what a write's
        references no longer read; ``TempArtifacts`` removes the folders it
        registered, whole, as far as they will go. None removes the named files
        a cleanup made and says which stayed.

        Parameters:
            paths: The files to remove.
            warn: Called once with that message when a file stays (a logger's
                ``warning``); ``None`` keeps the call quiet.
            keep: Files something still reads, which stay.

        Returns:
            list: The paths removed, as *paths* spelled them, in their order.

        Example:
            >>> FileUtils.remove_files([])
            []
        """
        keep = [k for k in keep if k]
        removed, kept = [], []
        for path in dict.fromkeys(p for p in paths if p):
            if not os.path.isfile(path):
                continue
            if any(cls.is_same_file(path, k) for k in keep):
                continue
            try:
                os.remove(path)
            except OSError as error:
                why = cls.describe_lock(path) or error.strerror or str(error)
                kept.append(f"{path} ({why})")
            else:
                removed.append(path)
        if kept and warn is not None:
            from pythontk.str_utils._str_utils import StrUtils

            warn(
                f"Not removed, {StrUtils.counted(len(kept), 'file')} left on "
                f"disk: {StrUtils.listed(kept)}."
            )
        return removed

    @staticmethod
    @contextmanager
    def held_aside(paths: Iterable[str]):
        """Hold each file of *paths* out of its folder for the block.

        Its name is free inside the block -- a rebuild writes its new file
        there, where a free-name rule would have written ``<name>_1`` beside
        it -- and a clean exit lets the held file go, replaced. A raise puts
        each back, over whatever the block left at its name, so a failed
        rebuild hands the old files back, and re-raises the block's error.
        Held in a scoped :class:`TempArtifacts` store, which keeps (and
        names) one that could not go back; the others still go.

        Parameters:
            paths: The files to hold; one not on disk, or repeated, is skipped.

        Yields:
            list: The paths held, as *paths* spelled them, in their order.
        """
        import shutil

        from pythontk.file_utils.temp_artifacts import TempArtifacts

        held = {}
        with TempArtifacts.scoped("held_aside") as store:
            try:
                for path in dict.fromkeys(p for p in paths if p):
                    if os.path.isfile(path):
                        temp = store.path(extension=os.path.splitext(path)[1])
                        shutil.move(path, temp)
                        held[path] = temp
                yield list(held)
            except BaseException:
                for path, temp in held.items():
                    try:
                        shutil.move(temp, path)
                    except OSError:
                        pass  # the store keeps it, and names it (its __exit__)
                raise

    @staticmethod
    def move_to_trash(path: str) -> Optional[str]:
        """Move the file *path* to the platform's trash, where it can be restored.

        The Recycle Bin on Windows; on Linux the freedesktop.org trash (the
        home trash, else the volume's own ``.Trash-$uid``); ``~/.Trash`` on
        macOS. Never a permanent delete. Windows' own recycle call deletes a
        file permanently, without a word, wherever the Recycle Bin will not
        keep it -- a network share, a removable or SUBST drive, a bin set to
        "remove files immediately" or smaller than the file, a path longer
        than ``MAX_PATH`` -- so each case is checked first, and there nothing
        is touched: the answer is ``None``, and what to do instead is the
        caller's (:meth:`FileDependencies.set_aside` moves the file into a
        folder beside it).

        Parameters:
            path (str): The file to move (a folder is refused).

        Returns:
            str | None: Where the file is now, inside the trash (on Windows the
            Recycle Bin's ``$R`` file). ``""`` when Windows reported it recycled
            but no Recycle Bin record names it (logged: it may have been
            deleted permanently). ``None`` when its volume keeps no trash that
            would hold it -- the file is untouched.

        Raises:
            FileNotFoundError: *path* does not exist.
            IsADirectoryError: *path* is a folder.
            OSError: The move failed (the file is held open, say); the file is
                where it was.
        """
        from pythontk.file_utils._trash import _TrashInternal

        return _TrashInternal.run(path)

    @staticmethod
    def can_trash(path: str) -> bool:
        """Whether :meth:`move_to_trash` would take the file *path* to a trash
        that keeps it -- asked before anything moves, for a prompt that must
        say "to the Recycle Bin" or "permanently". The same checks the move
        makes (on Windows: the drive, the policy, the bin's own settings, the
        path length); the move stays the answer that counts, so a caller whose
        move is then refused treats the file as still there.

        Parameters:
            path (str): The file to ask about.

        Returns:
            bool: False for a missing path, a folder, or a volume whose trash
            would not keep it.
        """
        from pythontk.file_utils._trash import _TrashInternal

        return _TrashInternal.can_trash(path)

    @staticmethod
    def trash_name() -> str:
        """What this platform calls its trash, for a sentence: "Recycle Bin"
        on Windows, "Trash" elsewhere."""
        return "Recycle Bin" if sys.platform.startswith("win") else "Trash"

    @classmethod
    def reveal_in_file_manager(cls, path, _runner=None):
        """Open the OS file manager showing ``path`` (selecting the file when supported, else
        opening its containing folder). Cross-platform (Windows / macOS / Linux).

        On Linux a file is selected through the freedesktop ``FileManager1``
        D-Bus interface (Nautilus, Dolphin, Nemo, Thunar, Caja): the session bus
        starts the manager, so none of this process's environment reaches it.
        Where no such service answers, the containing folder opens via
        ``xdg-open`` under :meth:`AppLauncher.desktop_env`.

        Parameters:
            path (str): File or directory to reveal.
            _runner (callable): Testing seam — receives each launch arg list instead of
                ``subprocess``. For the Linux D-Bus call its truthy return means the
                file manager answered; otherwise the folder opens instead.

        Returns:
            list: The launch command + args used (also handy for testing/logging).

        Raises:
            FileNotFoundError: when the containing directory does not exist.
        """
        import subprocess
        import sys
        from pathlib import Path

        from pythontk.core_utils.app_launcher import AppLauncher

        def launch(args):
            if args[0] == "dbus-send":  # synchronous: its answer decides
                try:
                    return (
                        subprocess.run(args, capture_output=True, timeout=10).returncode
                        == 0
                    )
                except (OSError, subprocess.SubprocessError):
                    return False
            env = AppLauncher.desktop_env() if args[0] == "xdg-open" else None
            subprocess.Popen(args, env=env)
            return True

        run = _runner or launch
        # Absolute first: a file URI cannot spell a relative path, a bare
        # name's dirname is "", and a file manager resolves a relative path
        # against its OWN working directory.
        target = os.path.abspath(str(path))
        folder = target if os.path.isdir(target) else os.path.dirname(target)
        if not os.path.isdir(folder):
            raise FileNotFoundError(f"Directory not found: {folder}")
        select = os.path.isfile(target)  # only files can be selected

        if sys.platform.startswith("win"):
            args = ["explorer", "/select,", target] if select else ["explorer", folder]
        elif sys.platform == "darwin":
            args = ["open", "-R", target] if select else ["open", folder]
        else:
            if select:
                args = [
                    "dbus-send",
                    "--session",
                    "--print-reply",
                    "--dest=org.freedesktop.FileManager1",
                    "/org/freedesktop/FileManager1",
                    "org.freedesktop.FileManager1.ShowItems",
                    # as_uri percent-encodes ',', which dbus-send splits arrays on
                    f"array:string:{Path(target).as_uri()}",
                    "string:",
                ]
                if run(args):
                    return args
            args = ["xdg-open", folder]

        run(args)
        return args

    @classmethod
    def get_file_info(cls, paths, info, hash_algo=None, force_tuples=False):
        """Returns file and directory information for a list of file strings based on specified parameters.

        This method will traverse each path, obtaining information as per the `info` parameter.

        Parameters:
            paths (str/list): Path(s) to a file or directory.
            info (str/list): A single string or a list of strings containing types of information to be returned.
                 Supported types are as follows:
                 - 'file': Returns the name of the file including extension (if it's a file).
                 - 'filename': Returns the name of the file excluding extension (if it's a file).
                 - 'filepath': Returns the full file path.
                 - 'dir': Returns the parent directory name of the file or directory.
                 - 'dirpath': Returns the full path of the parent directory of the file or directory.
                 - 'timestamp': Returns the last modification timestamp of the file (if it's a file).
                 - 'unixtimestamp': Returns the last modification Unix timestamp of the file (if it's a file).
                 - 'size': Returns the size of the file (if it's a file).
                 - 'filetype': Returns the extension of the file (if it's a file).
                 - 'permissions': Returns the file permissions (if it's a file).
                 - 'owner': Returns the owner's user ID of the file (if it's a file).
                 - 'group': Returns the group ID of the file (if it's a file).
                 - 'hash': Returns the hash of the file using the specified algorithm (if it's a file and hash_algo is provided).
            hash_algo (str, optional): A string specifying the hash algorithm to be used. Supported algorithms are those in Python's hashlib library (e.g., 'md5', 'sha1', 'sha256'). Default is None.
            force_tuples (bool, optional): If True, ensures that the result is always returned as tuples even if only one item is specified in `info`. If False, returns single values as is without wrapping in a tuple. Default is False.

        Returns:
            list: A list of tuples. Each tuple contains requested information in the same order as the types specified
                in `info`. If a type of information is not applicable (for instance, requesting 'size' for a directory),
                its place in the tuple will be None.
        """
        import time
        from stat import filemode
        from pathlib import Path

        options = IterUtils.make_iterable(info)
        results = []

        for _path in IterUtils.make_iterable(paths):
            path = os.path.expandvars(_path)
            path_obj = Path(path)
            if not path_obj.exists():
                continue

            is_file = path_obj.is_file()
            stats = path_obj.stat() if is_file else None

            info_dict = {
                "file": path_obj.name if is_file else None,
                "filename": path_obj.stem if is_file else None,
                "filepath": str(path_obj) if is_file else None,
                "dir": path_obj.parent.name,
                "dirpath": str(path_obj.parent),
                "timestamp": time.ctime(stats.st_mtime) if is_file else None,
                "unixtimestamp": stats.st_mtime if is_file else None,
                "size": stats.st_size if is_file else None,
                "filetype": path_obj.suffix if is_file else None,
                "permissions": filemode(stats.st_mode) if is_file else None,
                "owner": stats.st_uid if is_file else None,
                "group": stats.st_gid if is_file else None,
                "hash": cls.file_digest(path, hash_algo) if is_file and hash_algo else None,
            }

            info = [info_dict[option] for option in options]

            if any(x is not None for x in info):
                if len(options) == 1 and not force_tuples:
                    results.append(info[0])
                else:
                    results.append(tuple(info))

        return results

    @staticmethod
    @CoreUtils.listify
    def format_path(
        p: Union[str, List[str]],
        section: Union[str, None] = None,
        replace: Union[str, None] = None,
    ) -> Union[str, List[str]]:
        """Format a given filepath(s).
        When a section arg is given, the correlating section of the string will be returned.
        If a replace arg is given, the stated section will be replaced by the given value.

        Parameters:
            p (str/list): The filepath(s) to be formatted.
            section (str, optional): The desired subsection of the given path.
                 - path: path minus filename,
                 - dir: directory name,
                 - file: filename plus ext,
                 - name: filename minus ext,
                 - ext: file extension,
                    (if None is given, the fullpath will be returned)
            replace (str, optional): The value to replace the section with.

        Returns:
            (str/list) List if 'strings' given as list.

        Raises:
            ValueError: If the section is not valid.
        """
        valid_sections = {"path", "dir", "file", "name", "ext", None}
        if section not in valid_sections:
            raise ValueError(
                f"Invalid section: {section}. Valid options are: {', '.join(filter(None, valid_sections))}"
            )

        if not isinstance(p, str):
            return p

        p = os.path.expandvars(p)  # convert any env variables to their values.
        p = re.sub(
            r"(?<!\\)\\(?!\\)", "/", p
        )  # Replace single backslashes, not followed by another backslash, with forward slashes.
        p = p.rstrip("/")  # strip trailing forward slashes.
        if re.fullmatch(r"[A-Za-z]:", p):  # preserve drive roots: "C:/" != "C:"
            p += "/"

        fullpath = p if "/" in p else ""
        fn = p.split("/")[-1]
        filename = fn if "." in fn and not fn.startswith(".") else ""
        path = "/".join(p.split("/")[:-1]) if filename else p
        directory = p.split("/")[-2] if (filename and path) else p.split("/")[-1]
        name = (
            "".join(filename.rsplit(".", 1)[:-1]) if filename else "" if fullpath else p
        )
        ext = filename.rsplit(".", 1)[-1]

        result = {
            "path": path,
            "dir": directory,
            "file": filename,
            "name": name,
            "ext": ext,
        }.get(section, p)

        if replace:
            from pythontk.str_utils._str_utils import StrUtils

            result = StrUtils.rreplace(p, result, replace, 1)

        return result

    @staticmethod
    @CoreUtils.listify
    def convert_to_relative_path(
        file_path: str,
        base_dir: str,
        prepend_base: bool = True,
        check_existence: bool = False,
    ) -> Union[str, List[str]]:
        """Convert an absolute file path to a relative path based on the given base directory.

        If the file path and the base directory are on different drives, no
        relative path exists: only the FILE NAME is kept (under *base_dir*'s
        name when *prepend_base*). Callers that must keep such a file
        resolvable test ``FileUtils.is_under`` first and keep it absolute.

        Parameters:
            file_path (str): The absolute file path to convert.
            base_dir (str): The base directory to which the path should be made relative.
            prepend_base (bool): Whether to prepend the base directory to the relative path.
            check_existence (bool): Whether to check the existence of the base directory.

        Returns:
            str: The relative file path.

        Raises:
            FileNotFoundError: If check_existence is True and the base directory does not exist.
        """
        if check_existence and not os.path.exists(base_dir):
            raise FileNotFoundError(f"The base directory does not exist: {base_dir}")

        # Get drive letters
        file_drive, file_path_without_drive = os.path.splitdrive(file_path)
        base_drive, base_path_without_drive = os.path.splitdrive(base_dir)

        # If the drives are different, keep only the file name. Case-folded
        # like is_under: "o:" and "O:" are one drive on Windows.
        if os.path.normcase(file_drive) != os.path.normcase(base_drive):
            relative_path = os.path.basename(file_path)
        else:
            # Calculate the relative path
            relative_path = os.path.relpath(file_path, base_dir)

        if prepend_base:
            return os.path.join(os.path.basename(base_dir), relative_path).replace(
                "\\", "/"
            )

        return relative_path.replace("\\", "/")

    @staticmethod
    def remap_file_paths(
        source_paths: List[str], target_dir: str, base_dir: str
    ) -> List[Tuple[str, str, str]]:
        """
        Remap a list of file paths to a new directory while preserving their relative
        structure with respect to a base directory.

        Parameters:
            source_paths (List[str]): List of original file paths.
            target_dir (str): Target root directory to remap files into.
            base_dir (str): Directory to compute relative paths from.

        Returns:
            List[Tuple[str, str, str]]: List of tuples:
                (lookup_key, new_full_path, relative_path_or_mapped_path)
                - lookup_key: Lowercased relative path (if under base_dir) or filename
                - new_full_path: Full remapped file path under the target_dir
                - relative_path_or_mapped_path: Relative path for Maya or similar use
        """
        results = []

        base_dir_norm = os.path.normpath(base_dir).replace("\\", "/")
        base_dir_name = os.path.basename(base_dir_norm)

        for original_path in source_paths:
            original_norm = os.path.normpath(original_path).replace("\\", "/")

            if FileUtils.is_under(original_norm, base_dir_norm):
                rel_path = os.path.relpath(original_norm, base_dir_norm).replace(
                    "\\", "/"
                )
                lookup_key = rel_path.lower()
                new_path = os.path.join(target_dir, rel_path).replace("\\", "/")
            else:
                filename = os.path.basename(original_norm)
                lookup_key = filename.lower()
                new_path = os.path.join(target_dir, filename).replace("\\", "/")

            new_path_norm = os.path.normpath(new_path).replace("\\", "/")

            if FileUtils.is_under(new_path_norm, base_dir_norm):
                rel_path = os.path.relpath(new_path_norm, base_dir_norm).replace(
                    "\\", "/"
                )
                mapped_path = f"{base_dir_name}/{rel_path}"
            else:
                mapped_path = new_path_norm

            results.append((lookup_key, new_path_norm, mapped_path))

        return results

    @classmethod
    def append_path(cls, path, **kwargs):
        """Append a directory to the python path.

        Parameters:
            path (str): The directory to be appended to the system path.
            kwargs (optional): Any file related keyword arguments that 'get_dir_contents' allows.
                    ie. recursive, num_threads, inc_dirs, exc_dirs. But not: dirPath or returned_type.
        Returns:
            list:  The appended paths.

        Example:
            ptk.append_path(<path>, recursive=True, exc_dirs="_*")
        )
        """
        root_dir = os.path.dirname(os.path.abspath(path))
        appended_paths = []
        for directory in cls.get_dir_contents(root_dir, "dirpath", **kwargs):
            sys.path.append(directory)
            appended_paths.append(directory)
        return appended_paths

    @staticmethod
    def get_object_path(obj, inc_filename: bool = False) -> str:
        """Retrieve the absolute file path associated with a Python object.
        This method can take different Python objects such as modules, classes, callable objects, or even
        the built-in __file__ variable, and tries to extract the file path associated with the object.

        Parameters:
            obj (object/str): A Python object. This can be a module, class, callable, built-in __file__ variable, or a string file path.
            inc_filename (bool, optional): Flag to decide whether to include the filename in the returned path. Defaults to False.
                If the object is a package, the package directory is considered as the filename.

        Returns:
            str: The absolute file path associated with the input object. If the input is a string, the absolute path of the string is returned.
                If include_filename is set to False, only the directory containing the file is returned.
        Raises:
            ValueError: If the file path for the given object cannot be determined.
        """
        from types import ModuleType
        import os
        import inspect

        def fail_msg(obj):
            return ValueError(
                f"\nUnable to determine the file path for the given object: {obj} Type: {type(obj)}"
                f"\nPerhaps the object is not a module, class, function, or was run from an interactive source."
            )

        if obj is None:
            return ""

        elif isinstance(obj, str):
            filepath = obj

        elif isinstance(obj, ModuleType):
            if hasattr(obj, "__file__"):
                filepath = obj.__file__
            elif hasattr(obj, "__path__"):
                filepath = obj.__path__[0]
            else:
                filepath = None

        else:  # Handle class or function objects
            try:
                clss = obj if callable(obj) else obj.__class__
            except AttributeError:
                raise fail_msg(obj)

            # Attempt to get the module directly
            mod_name = clss.__module__
            filepath = None  # ensure defined when mod_name is absent from sys.modules

            # If module is in sys.modules, retrieve file
            if mod_name in sys.modules:
                module = sys.modules[mod_name]
                filepath = getattr(module, "__file__", None)

            # Handle __main__ case
            if filepath is None and mod_name == "__main__":
                main_file = getattr(sys.modules["__main__"], "__file__", None)
                if main_file:
                    filepath = main_file

            # If we still don't have a filepath, scan the call stack for an
            # already-loaded module that defines this class. Frame globals ARE
            # each running module's namespace — never import or exec source
            # files here: executing a caller's file re-runs its side effects
            # (exec'ing pytest/__main__.py mid-test launched a nested test
            # session).
            if not filepath:
                for frame_record in inspect.stack():
                    frame_globals = frame_record[0].f_globals
                    _filepath = frame_globals.get("__file__")

                    # Ignore interactive execution sources
                    if not _filepath or (
                        _filepath.startswith("<") and _filepath.endswith(">")
                    ):
                        continue

                    candidate = frame_globals.get(clss.__name__)
                    if candidate is clss or inspect.isclass(candidate):
                        filepath = _filepath
                        break

        if filepath is None:
            raise fail_msg(obj)

        if not inc_filename:
            filepath = os.path.dirname(filepath)

        return os.path.abspath(filepath)

    @staticmethod
    def canonical_module_path(filepath):
        """The dotted module path a .py file has by its location on disk.

        Walks up the parent directories while each is a Python package (has
        an ``__init__.py``) and joins their names with the file stem; a
        package's own ``__init__.py`` names the package. Needs no
        ``sys.path`` entry or import, so it also answers for a script run
        as ``__main__`` (a launcher finding the package it belongs to).

        Parameters:
            filepath (str): A ``.py`` file.

        Returns:
            (str/None) e.g. ``"pkg.sub.mod"`` (``"pkg.sub"`` for
            ``pkg/sub/__init__.py``), or None when the file is not a ``.py``
            inside a package -- a caller importing it then needs a synthetic
            loader.
        """
        from pathlib import Path

        p = Path(filepath).resolve()
        if p.suffix != ".py":
            return None
        parts = [] if p.stem == "__init__" else [p.stem]
        cur = p.parent
        found_package = False
        while (cur / "__init__.py").exists():
            parts.append(cur.name)
            found_package = True
            parent = cur.parent
            if parent == cur:
                break
            cur = parent
        if not found_package or not parts:
            return None
        return ".".join(reversed(parts))

    #: Class names per scanned file, keyed by its identity on disk (path, mtime,
    #: size) and the scan mode: a Switchboard re-scans every slot file on each
    #: construction, and parsing + walking the same unchanged files was 95% of
    #: uitk's switchboard tests (measured 2026-10-21: 22,757 parses in one
    #: module, 299 of 315 s). An edit changes the key, so it is parsed again.
    _CLASS_NAMES_CACHE: dict = {}

    @classmethod
    def _class_names_in(cls, filepath: str, top_level_only: bool) -> Tuple[str, ...]:
        """The class names *filepath* defines -- top level only, or at any
        depth -- parsed once per version of the file."""
        import ast

        stat = os.stat(filepath)
        key = (
            os.path.normcase(os.path.abspath(filepath)),
            stat.st_mtime_ns,
            stat.st_size,
            bool(top_level_only),
        )
        names = cls._CLASS_NAMES_CACHE.get(key)
        if names is None:
            with open(filepath, "r", encoding="utf-8-sig") as file:
                module_ast = ast.parse(file.read())
            nodes = module_ast.body if top_level_only else ast.walk(module_ast)
            names = tuple(node.name for node in nodes if isinstance(node, ast.ClassDef))
            cls._CLASS_NAMES_CACHE[key] = names
        return names

    @classmethod
    def get_classes_from_path(
        cls,
        path,
        returned_type=["classname", "filepath"],
        inc=[],
        exc=[],
        top_level_only=True,
        force_tuples=False,
        on_error=None,
    ):
        """Scan the specified directory or Python file and retrieve class information from each file.

        Loading strategy: when a file lives inside a recognizable package
        (its parent directory chain has ``__init__.py``), the canonical
        Python import is used so the returned ``classobj`` values are
        identical to what ``from <pkg>.<mod> import Cls`` produces. This
        triggers the parent packages' ``__init__.py`` if they have not
        already been imported. For loose ``.py`` files outside any
        package, a synthetic module name (``<stem>_ptk_loader_<id>``) is
        used and removed from ``sys.modules`` after loading.

        Importing runs a module, so a file whose source defines no class is
        never imported -- it could contribute no row. Callers that scan whole
        package trees (Switchboard slot discovery) rely on this.

        Parameters:
            path (str): The path to the directory or Python file to scan for classes.
            returned_type (str/list): A single string or a list of strings representing the type of information to return.
                Supported options are:
                - classname: Returns the name of the class.
                - classobj: Returns the class object.
                - file: Returns the name of the file including extension (if it's a file).
                - filename: Returns the name of the file excluding extension (if it's a file).
                - filepath: Returns the file path of the Python file where the class is defined.
                - module: Returns the module object where the class is defined.
            inc (list, optional): A list of class names to include in the results.
            exc (list, optional): A list of class names to exclude from the results.
            top_level_only (bool, optional): If True, only retrieves top-level classes. If False, retrieves all classes within the specified path.
            force_tuples (bool, optional): If True, ensures that the result is always returned as tuples even if only one item is specified in `returned_type`.
            on_error (callable, optional): Called with the path and the exception of each file that could not be
                imported, which gives no row (default: a debug log line). A packaged module's is its own import's.

        Returns:
            list: A list of tuples, where each tuple contains information about a class found in the Python files in the directory or Python file.

        Raises:
            FileNotFoundError: If the provided path does not exist or is not a directory or Python file.
            ValueError: If an invalid option is provided in `returned_type`.
        """
        import importlib.util
        import sys
        from pathlib import Path

        if not os.path.exists(path):
            raise FileNotFoundError(f"Path {path} doesn't exist")
        elif os.path.isfile(path) and not path.endswith(".py"):
            return []
        elif os.path.isdir(path):
            filenames = [fn for fn in os.listdir(path) if fn.endswith(".py")]
        else:
            filenames = [os.path.basename(path)]
            path = os.path.dirname(path)

        options = IterUtils.make_iterable(returned_type)
        results = []

        valid_options = {
            "file",
            "filename",
            "filepath",
            "classobj",
            "classname",
            "module",
        }
        if not all(option in valid_options for option in options):
            raise ValueError(
                f"Invalid option in returned_type. Valid options are {', '.join(valid_options)}, got {options}"
            )

        for filename in filenames:
            filepath = os.path.join(path, filename)
            classes = cls._class_names_in(filepath, top_level_only)

            # A file with no class definition can contribute no row, so it is
            # never imported: importing RUNS it. Slot discovery scans whole
            # package trees with this, and a class-less scratch script there
            # executed at every DCC start (a probe that launched Maya did so
            # recursively -- a new hung instance every ~20 s).
            if not classes:
                continue

            module_name = Path(filename).stem

            # Prefer canonical Python imports when the file is inside a
            # recognizable package, so the resulting class objects are
            # identical to what ``from <pkg>.<name> import Cls`` produces.
            # Without this, registry-loaded classes diverge from canonical
            # imports and ``isinstance`` / ``==`` checks across the two
            # paths fail. Falls back to the synthetic loader for loose
            # .py files or when canonical import raises.
            module_obj = None
            import_error = None
            canonical_name = cls.canonical_module_path(filepath)
            if canonical_name:
                try:
                    module_obj = importlib.import_module(canonical_name)
                except Exception as e:
                    import_error = e

            if module_obj is None:
                unique_module_name = f"{module_name}_ptk_loader_{id(filepath)}"
                spec = importlib.util.spec_from_file_location(
                    unique_module_name, filepath
                )
                module_obj = importlib.util.module_from_spec(spec)
                sys.modules[unique_module_name] = module_obj
                load_failed = False
                try:
                    spec.loader.exec_module(module_obj)
                except Exception as e:
                    import logging

                    # A module of a package fails here on its relative imports
                    # whatever was wrong with it: its own import says what.
                    error = import_error or e
                    logging.getLogger(__name__).debug("Skipping %s: %s", filepath, error)
                    if on_error is not None:
                        on_error(filepath, error)
                    load_failed = True
                finally:
                    # Always clean up the synthetic name — it exists to
                    # avoid sys.modules pollution. Canonical imports are
                    # left in sys.modules where Python's import system
                    # expects them.
                    if (
                        unique_module_name in sys.modules
                        and sys.modules[unique_module_name] is module_obj
                    ):
                        del sys.modules[unique_module_name]
                if load_failed:
                    continue

            for class_name in classes:
                info = {
                    "file": filename,
                    "filename": module_name,
                    "filepath": filepath,
                    "classobj": module_obj.__dict__.get(class_name),
                    "classname": class_name,
                    "module": module_obj,
                }
                if len(options) == 1 and not force_tuples:
                    results.append(info[options[0]])
                else:
                    results.append(tuple(info[option] for option in options))

        if inc or exc:
            results = IterUtils.filter_list(
                results, inc=inc, exc=exc, nested_as_unit=True
            )
        return results


# --------------------------------------------------------------------------------------------

if __name__ == "__main__":
    ...

# --------------------------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------------------------

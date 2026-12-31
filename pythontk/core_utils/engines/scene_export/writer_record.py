# !/usr/bin/python
# coding=utf-8
"""Which files of one kind a scene wrote, and so may write over or delete.

The scenes of a project share its texture folder, and a Save As copy, an import
or a reference reads files another scene wrote. Nothing on disk tells whose a
file is, so each scene states its own in a record of its tool's: a
:class:`~pythontk.core_utils.engines.scene_export.scene_records.RecordSpec` with
``stamps``, whose payload is ``{file: the scene file that wrote it}``. The store
keeps the stamps true through a first save, a rename and a save into another
project; :class:`WriterRecord` is how a tool reads and writes one. A second
record beside it, ``{file: the digest of what was written}``, tells a file that
was replaced since from the one the scene wrote. Two scenes may write one picture
under one name in two projects, and either's record comes to stand in the other's
folder: a tool whose files hold text writes :attr:`WriterRecord.author` in each,
so the digest alone tells whose it is.
"""

import contextlib
import hashlib
import os
from typing import Any, ClassVar, Dict, Iterable, Iterator, Mapping, Optional, Tuple

from pythontk.core_utils.engines.scene_export.scene_records import (
    Merge,
    RecordSpec,
    Scope,
)
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.pending_files import PendingFiles

__all__ = ["WriterRecord"]


class WriterRecord:
    """The writer record *spec* of the scene *store* reads.

    A file is told by its path, spelled from the scene's own project in lower
    case, so one name in two folders is two files. A bare name, all that is
    known of a file while the scene is unsaved, stands for the file of that name
    in the folder the tool writes to.

    Parameters:
        store: The scene's store (a ``SceneStoreBase``).
        spec: The record (a ``RecordSpec`` with ``stamps``).
        digests: The record of what was written, by the same names; without it a
            file is known by its name alone, whatever it holds now.
        keep: Read the records once and go by what they held: for one action,
            in which nothing else writes them.
    """

    #: ``{(record key, scene): {path: digest}}``: what each scene wrote this
    #: session. An undo takes the records back, never the file they name: without
    #: this, each redraw after an undo would leave one more file. Only ever read for
    #: the scene file it was written in, so a copy of that scene never owns it; for
    #: an unsaved one, until the next is opened (``PendingFiles.token``).
    _session: ClassVar[Dict[Tuple[str, str], Dict[str, str]]] = {}
    #: ``{path: (size, time, digest)}`` of the files read so far.
    _read: ClassVar[Dict[str, Tuple[int, int, str]]] = {}

    def __init__(
        self,
        store: Any,
        spec: Any,
        digests: Any = None,
        keep: bool = False,
    ) -> None:
        self.store, self.spec, self.digests = store, spec, digests
        self._kept: Optional[Dict[str, Dict[str, str]]] = {} if keep else None
        root = store.project_root()
        self._root = os.path.realpath(root) if root else None
        self._folders: Dict[str, str] = {}
        self._here: Dict[str, bool] = {}

    @staticmethod
    def specs(kind: str, owner: str, what: str) -> Tuple[Any, Any]:
        """The records *owner* declares of its files of one *kind*, each one *what*:
        ``(who wrote it, what was written)``, *spec* and *digests*. Another scene's are
        dropped where the two meet: a file they name is not this one's."""
        own = {"owner": owner, "envelope": False, "merge": Merge.OWN}
        return (
            RecordSpec(
                f"{kind}_writers",
                Scope.PRIVATE,
                1,
                description=f"{what} file to the scene file that wrote it",
                paths=True,
                stamps=True,
                **own,
            ),
            RecordSpec(
                f"{kind}_hashes",
                Scope.PRIVATE,
                1,
                description=f"{what} file to the digest of what was written",
                **own,
            ),
        )

    # -------------------------------------------------------------------- names
    def located(self, path: str) -> str:
        """*path* with its folder as it really is, a junction or a second drive
        letter resolved, in lower case: what tells one file from another."""
        folder, name = os.path.split(path)
        if folder and folder not in self._folders:
            self._folders[folder] = os.path.realpath(folder)
        return os.path.join(self._folders.get(folder, ""), name).lower()

    def _names(self, path: str) -> Tuple[str, ...]:
        """What the record may call the file at *path*, its own spelling first."""
        name = os.path.basename(path).lower()
        if self._root is None or not os.path.dirname(path):
            return (name,)
        return FileUtils.portable_path(self.located(path), self._root.lower()).lower(), name

    def _entry(self, entries: Mapping[str, str], path: str) -> Optional[str]:
        return next((entries[n] for n in self._names(str(path)) if n in entries), None)

    def digest(self, path: str) -> Optional[str]:
        """The digest of the file at *path*, or ``None`` when there is none."""
        try:
            found = os.stat(path)
            size, time, digest = self._read.get(self.located(path), (None, None, ""))
            if (size, time) != (found.st_size, found.st_mtime_ns):
                digest = FileUtils.file_digest(path)[:16]
                self._read[self.located(path)] = (found.st_size, found.st_mtime_ns, digest)
        except OSError:
            return None
        return digest

    @property
    def _scene(self) -> str:
        """The scene file, or what tells an unsaved scene from every other."""
        path = self.store.scene_path()
        return self.located(path) if path else PendingFiles.session().token

    @property
    def author(self) -> str:
        """An id of this scene, for a file that can hold text to state who wrote
        it: of its path as it is now, which it does not spell, or of the session
        while it is unsaved."""
        scene = self._scene.encode("utf-8", "surrogatepass")
        return hashlib.blake2b(scene, digest_size=8).hexdigest()

    # ------------------------------------------------------------------ entries
    def _load(self, spec: Any) -> Dict[str, str]:
        """What the record *spec* holds, for the caller to read and not change."""
        if spec is None:
            return {}
        if self._kept is not None and spec.key in self._kept:
            return self._kept[spec.key]
        held = spec.load(self.store, {})
        held = held if isinstance(held, dict) else {}
        held = {str(name): str(value or "") for name, value in held.items()}
        if self._kept is not None:
            self._kept[spec.key] = held
        return held

    @property
    def writers(self) -> Dict[str, str]:
        """``{file: the scene file that wrote it}``, ``""`` for one written while
        the scene was unsaved."""
        return dict(self._load(self.spec))

    @property
    def entries(self) -> Tuple[Dict[str, str], Dict[str, str]]:
        """The writers and the digests, as :meth:`restore` puts them back."""
        return self.writers, dict(self._load(self.digests))

    def restore(self, entries: Tuple[Dict[str, str], Dict[str, str]]) -> None:
        """Make the records hold *entries*, writing only one that changed; an
        empty one is cleared."""
        for spec, now, held in zip((self.spec, self.digests), entries, self.entries):
            if spec is not None and now != held:
                spec.save(self.store, dict(sorted(now.items())))
                if self._kept is not None:
                    self._kept[spec.key] = dict(now)

    @property
    def _written(self) -> Dict[str, str]:
        """What this scene wrote this session."""
        return self._session.setdefault((self.spec.key, self._scene), {})

    # ---------------------------------------------------------------- questions
    def wrote(self, path: str) -> bool:
        """Whether the file at *path* is as this scene wrote it: the record names
        this scene (``SceneStoreBase.written_here``) or, after an undo, it was
        written here this session; and, with a record of digests, the file still
        holds what was written. Any other file is not known to be its own."""
        stamp = self._entry(self._load(self.spec), path)
        written = self._written.get(self.located(path))
        if self.digests is None:
            return written is not None if stamp is None else self._is_here(stamp)
        digest = self.digest(path)
        if digest is None:
            return False
        return digest == written or (
            stamp is not None and digest == self.drawn(path) and self._is_here(stamp)
        )

    def _is_here(self, stamp: str) -> bool:
        if stamp not in self._here:
            self._here[stamp] = self.store.written_here(stamp)
        return self._here[stamp]

    def drawn(self, path: str) -> Optional[str]:
        """The digest the record holds for the file at *path*, whichever scene
        wrote it; ``None`` when it holds none."""
        return self._entry(self._load(self.digests), path)

    def is_current(self, path: str) -> bool:
        """Whether the file at *path* still holds what the record says was
        written there: not once another scene wrote over it, or an undo took the
        record back, nor when it is gone. Yes for a file the record does not know."""
        digest = self.digest(path)
        return digest is not None and self.drawn(path) in (None, "", digest)

    # ------------------------------------------------------------------ changes
    @contextlib.contextmanager
    def writing(self, path: str) -> Iterator[None]:
        """A block that writes the file at *path*, which is this scene's then
        (:meth:`stamp`). One written where there was none is noted as new
        (``PendingFiles.add_new``)."""
        new = not os.path.exists(path)
        yield
        self.stamp([path])
        if new:
            PendingFiles.session().add_new(path)

    def stamp(self, paths: Iterable[str]) -> None:
        """Record that this scene wrote the files at *paths*, as they are on disk
        now. A file it did not know has the entries of those gone from its folder
        dropped."""
        writers, digests = self.entries
        stamp, written = self.store.writer_stamp(), self._written
        for path in map(str, paths):
            digest = self.digest(path) or ""
            if self.digests is not None and self._entry(writers, path) is None:
                self._drop_gone(path, writers, digests)
            for entries, value in ((writers, stamp), (digests, digest)):
                for name in self._names(path):
                    entries.pop(name, None)
                if entries is writers or self.digests is not None:
                    entries[self._names(path)[0]] = value
            written[self.located(path)] = digest
        self.restore((writers, digests))

    def _drop_gone(self, path: str, *held: Dict[str, str]) -> None:
        """Take the files that are gone from the folder of *path* out of *held*."""
        folder = os.path.dirname(path)
        with contextlib.suppress(OSError):
            there = set(map(str.lower, os.listdir(folder)))
            where = os.path.dirname(self._names(path)[0])
            gone = {n for entries in held for n in entries if os.path.dirname(n) == where}
            for name in (n for n in gone if os.path.basename(n) not in there):
                for entries in held:
                    entries.pop(name, None)

    def forget(self, paths: Iterable[str]) -> None:
        """Drop the files at *paths*, gone from disk: what takes one of their
        names next may be another scene's."""
        writers, digests = self.entries
        written = self._written
        for path in map(str, paths):
            written.pop(self.located(path), None)
            for name in self._names(path):
                writers.pop(name, None)
                digests.pop(name, None)
        self.restore((writers, digests))

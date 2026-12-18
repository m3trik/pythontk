# !/usr/bin/python
# coding=utf-8
"""The sidecar -- a document of one's own, riding a payload whose format has
no form for it.

A payload (an FBX, a USD layer) states what its format states. Whatever else
needs to travel with it goes in a JSON document, read and written here by a
template the caller gives (:class:`~pythontk.SidecarSpec`): its key, its
versions and its sections. The sidecar knows no caller and keeps no list of
templates; a template is data, made wherever it is needed.

**It rides inside the payload**: an FBX's header (``FbxMedia.set_document``),
a USD layer's ``customLayerData`` (``UsdLayers.set_document``), under the
template's key. Both are read past by every importer, so nothing of it lands
in a scene, and a payload moved or kept is whole. Where the payload cannot
hold it (no file yet, a package, no library to write it with) it lies beside
it, ``<payload><suffix>``; a producer that could only write it there has its
parent put it inside (:meth:`Sidecar.fold`), and :meth:`Sidecar.read` still
reads one it finds beside a payload that holds none.

**Each section has its own version.** A writer states the frame's version and
each carried section's (``versions``); a reader refuses a document whose
frame, or any section it carries, is at a version it does not read, naming
each and the side that changes (:attr:`Sidecar.refused`). A section that
changes moves its own version alone, so a document that does not carry it is
read across releases, and none is ever read in a shape it does not know.

**Reading is tolerant, by design.** A missing or malformed document yields an
empty one rather than an exception, because a payload that landed must not
be lost to a damaged JSON file; :attr:`Sidecar.unreadable` separates "damaged"
from "a producer with nothing to say".

A document is a ``Mapping`` of its sections, so ``doc.get("a")``,
``doc["a"]``, ``"a" in doc`` and ``dict(doc)`` all behave::

    spec = ptk.SidecarSpec("notes", sections=(ptk.SidecarSection("pins", "notes"),))
    ptk.Sidecar.build(spec, pins=[1, 2]).write("scene.fbx")
    ptk.Sidecar.read("scene.fbx", spec)["pins"]  # [1, 2]
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from copy import deepcopy
from importlib import import_module
from typing import Any, Dict, Iterator, Optional

from pythontk.core_utils.sidecar.sidecar_spec import SidecarSpec
from pythontk.file_utils._file_utils import FileUtils

__all__ = ["Sidecar"]


class _SidecarInternal(Mapping):
    """Mapping plumbing and internal helpers for :class:`Sidecar`."""

    #: Sentinel telling "the reader could not use this file" apart from a
    #: document that legitimately holds ``null`` -- both of which a plain
    #: default hides.
    _UNREAD = object()

    _data: Dict[str, Any]
    _spec: SidecarSpec
    _path: Optional[str]
    _unreadable: bool

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        sections = ", ".join(sorted(self._data)) or "empty"
        return f"{type(self).__name__}({self._spec.key!r}: {sections})"

    @classmethod
    def _spec_of(cls, spec: Optional[SidecarSpec]) -> SidecarSpec:
        return cls.FREE if spec is None else spec

    @staticmethod
    def _payload_of(path: str, spec: SidecarSpec) -> str:
        """The payload *path* names, itself or by the file beside it."""
        path = str(path)
        return path[: -len(spec.suffix)] if path.endswith(spec.suffix) else path

    @classmethod
    def _holder(cls, payload: str, spec: SidecarSpec) -> Any:
        """What reads and writes a document in *payload*, ``None`` where its
        format has none."""
        holders = cls.HOLDERS if spec.holders is None else spec.holders
        name = holders.get(os.path.splitext(payload)[1].lower())
        if name is None or not os.path.isfile(payload):
            return None
        return getattr(import_module("pythontk"), name)

    @classmethod
    def _inside(cls, payload: str, spec: SidecarSpec) -> Any:
        """The document *payload* holds, ``None`` where it holds none (or is no
        file of its format), :attr:`_UNREAD` where this interpreter cannot tell."""
        holder = cls._holder(payload, spec)
        try:
            return holder.document(payload, spec.key) if holder else None
        except (OSError, ValueError):
            return None
        except RuntimeError:  # no library here to open the format
            return cls._UNREAD

    def _put_inside(self, payload: str) -> bool:
        """Write the document into *payload*; False where it cannot hold one."""
        holder = self._holder(payload, self._spec)
        try:
            return holder is not None and holder.set_document(payload, self._spec.key, self._data) is not False
        except (OSError, ValueError, RuntimeError):
            return False

    @staticmethod
    def _as_dict(loaded: Any) -> Dict[str, Any]:
        """*loaded* when it is a JSON object, else ``{}`` -- a list or a scalar
        is a file written by something else and carries no section.

        Any ``Mapping`` counts, so building one document from another (or from
        anything dict-like a caller holds) keeps the sections.
        """
        return dict(loaded) if isinstance(loaded, Mapping) else {}

    @staticmethod
    def _stamped(data: Mapping, spec: SidecarSpec) -> Dict[str, Any]:
        """*data* stating the versions this release writes: the frame's, and
        each declared section's it carries that states none yet."""
        out = dict(data)
        out.setdefault(spec.VERSION_KEY, spec.version)
        stated = out.get(spec.VERSIONS_KEY)
        versions = dict(stated) if isinstance(stated, Mapping) else {}
        for name, version in spec.stamp(out).items():
            versions.setdefault(name, version)
        if versions:
            out[spec.VERSIONS_KEY] = versions
        return out

    def _refusal(self, what: str, stated: Any, oldest: int, newest: int, release: str) -> str:
        """Why *what*, stated at *stated*, is not read: both numbers and the
        side that changes."""
        said = f"{what} is version {stated!r}, and this reader reads versions {oldest} to {newest}"
        if type(stated) is int and stated > newest:
            return f"{said}: it was sent by a newer toolkit; update the toolkit on this side."
        older = "it was sent by an older toolkit; " if type(stated) is int else ""
        resend = self._spec.resend
        cure = f"{resend} with {release} or later" if release else resend
        return f"{said}: {older}{cure}."


class Sidecar(_SidecarInternal):
    """A document at its payload's head, read and written by its template.

    Parameters:
        data: The document's sections. Non-object input is treated as empty.
        spec: What the document is (:class:`~pythontk.SidecarSpec`);
            omitted, :attr:`FREE`.
        path: Where it was read from / will be written to, when known.
        unreadable: A document was there and could not be used, or nothing
            here can say whether one is (:attr:`unreadable`).
    """

    #: What reads and writes a document in a payload of each format
    #: (``document(path, key)``, ``set_document(path, key, data)``), by its
    #: name at the package's root: a format is a row here, loaded when one is
    #: opened. A template may name its own (``SidecarSpec.holders``).
    HOLDERS: Dict[str, str] = {
        ".fbx": "FbxMedia",
        ".ma": "MaText",
        ".usd": "UsdLayers",
        ".usda": "UsdLayers",
        ".usdc": "UsdLayers",
        ".usdz": "UsdLayers",
    }
    #: A document's keys of its own, beside its sections.
    VERSION_KEY = SidecarSpec.VERSION_KEY
    VERSIONS_KEY = SidecarSpec.VERSIONS_KEY
    #: The template of a document given none: no section declared, so every
    #: section it holds is its writer's to judge.
    FREE = SidecarSpec("sidecar")

    def __init__(
        self,
        data: Any = None,
        spec: Optional[SidecarSpec] = None,
        *,
        path: Optional[str] = None,
        unreadable: bool = False,
    ) -> None:
        self._data = self._as_dict(data)
        self._spec = self._spec_of(spec)
        self._path = str(path) if path else None
        self._unreadable = bool(unreadable)

    @property
    def spec(self) -> SidecarSpec:
        """The template this document is read and written by."""
        return self._spec

    # ------------------------------------------------------------------ reading
    @classmethod
    def path_for(cls, payload_path: str, spec: Optional[SidecarSpec] = None) -> str:
        """Where the document of *payload_path* lies when it lies beside it.

        Idempotent: a path that already names that file is returned unchanged,
        so a caller holding either one can pass it without checking which.
        """
        path, suffix = str(payload_path), cls._spec_of(spec).suffix
        return path if path.endswith(suffix) else path + suffix

    @classmethod
    def read(cls, payload_path: str, spec: Optional[SidecarSpec] = None) -> "Sidecar":
        """The document of *payload_path* (the payload's path or the file
        beside it): the one inside it, else the one beside it.

        Never raises: an absent, unreadable or non-object document yields an
        empty one, because a payload that already landed must not be lost to
        a damaged JSON file. :attr:`unreadable` separates the two cases a
        caller would report differently; a document :attr:`refused` keeps its
        versions alone.
        """
        spec = cls._spec_of(spec)
        payload = cls._payload_of(payload_path, spec)
        loaded, path = cls._inside(payload, spec), payload
        if loaded is None or loaded is cls._UNREAD:
            path = cls.path_for(payload, spec)
            if not os.path.isfile(path):
                # Absent is not damaged: a producer with nothing to say.
                return cls(spec=spec, path=payload, unreadable=loaded is cls._UNREAD)
            loaded = FileUtils.read_json(path, default=cls._UNREAD)
        if loaded is cls._UNREAD:
            return cls(spec=spec, path=path, unreadable=True)
        document = cls(loaded, spec, path=path)
        if document.refused:
            # Its numbers alone: what it holds is in a shape this reader does not know.
            kept = {k: document[k] for k in (spec.VERSION_KEY, spec.VERSIONS_KEY) if k in document}
            return cls(kept, spec, path=path, unreadable=True)
        return document

    @classmethod
    def of(cls, source: Any, spec: Optional[SidecarSpec] = None) -> "Sidecar":
        """*source* as a document of *spec*, for what takes either: a document
        of it as it stands, a mapping's sections, the one the payload at a
        path carries (:meth:`read`), an empty one for ``None``."""
        spec = cls._spec_of(spec)
        if isinstance(source, Sidecar) and source.spec == spec:
            return source
        if isinstance(source, Mapping) or not source:
            return cls(source, spec)
        return cls.read(source, spec)

    @property
    def path(self) -> Optional[str]:
        """Where this document was read from, or ``None`` when built in memory."""
        return self._path

    @property
    def payload_path(self) -> Optional[str]:
        """The payload this document rides -- :attr:`path` less its suffix."""
        return self._payload_of(self._path, self._spec) if self._path else None

    @property
    def present(self) -> bool:
        """Whether the payload carries a document, readable or not: what a
        caller whose payload is wrong without one refuses on."""
        return self._unreadable or bool(self._data)

    @property
    def data(self) -> Dict[str, Any]:
        """A deep copy of the document; mutating it never reaches the document.

        Deep rather than shallow because a section is a list or a dict: with a
        shallow copy a step that sorted or filtered a section in place would
        edit the document every later step still reads. Read a section you do
        not intend to change through ``doc[section]`` instead.
        """
        return deepcopy(self._data)

    @property
    def unreadable(self) -> bool:
        """Whether a document was there and could not be used.

        An absent one is not a failure -- it is a producer with nothing to
        say -- and leaves this ``False``. ``True`` means it was there but
        damaged or :attr:`refused`, which is worth a warning at the call
        site: the caller will otherwise proceed without any of what the
        producer meant to send.
        """
        return self._unreadable

    @property
    def version(self) -> Any:
        """The document's frame version (``SidecarSpec.VERSION_KEY``), or ``None``."""
        return self._data.get(self._spec.VERSION_KEY)

    @property
    def refused(self) -> Optional[str]:
        """Why this reader does not read the document, or ``None``.

        The frame's version first: not one from its template's ``oldest`` to
        its ``version``. Then each declared section whose stated version
        (``SidecarSpec.VERSIONS_KEY``) its :class:`~pythontk.SidecarSection`
        does not read. Each is named with both numbers and the side that
        changes: a whole number above the newest was sent by a newer
        toolkit, so this side updates; any other is sent again by its
        release or later. :meth:`read` then returns the numbers alone,
        marked :attr:`unreadable`.

        A version stated for a section the template does not declare is its
        writer's to judge; a document, or a section, that states no version
        is read: one written by hand says none.
        """
        spec = self._spec
        version = self.version
        if version is not None and not (type(version) is int and spec.oldest <= version <= spec.version):
            return self._refusal(spec.title, version, spec.oldest, spec.version, spec.release)
        stated = self._data.get(spec.VERSIONS_KEY)
        if not isinstance(stated, Mapping):
            return None
        noun = spec.title[:1].lower() + spec.title[1:]
        reasons = []
        for name, value in stated.items():
            section = spec.section(name)
            if section is not None and not section.reads(value):
                what = f"The {name!r} section of {noun}"
                release = section.release or spec.release
                reasons.append(self._refusal(what, value, section.oldest, section.version, release))
        return " ".join(reasons) or None

    def carries(self, section: str) -> bool:
        """Whether *section* arrived with something worth reading.

        Truthiness, not presence: a producer writes "absent means nothing to
        say", so a section that arrived empty asks for the same no-op as one
        that never arrived.
        """
        return bool(self._data.get(section))

    # ------------------------------------------------------------------ writing
    @classmethod
    def build(cls, spec: Optional[SidecarSpec] = None, /, **sections: Any) -> "Sidecar":
        """A document of *spec* holding *sections*, dropping the ones given as
        ``None``, stating the versions this release writes
        (``SidecarSpec.stamp``).

        ``None`` is the "nothing to say" value and is omitted, so the reader's
        truthiness gate and the writer's intent agree. Anything else is kept
        verbatim -- including an empty list, which is a producer saying "I
        looked and there are none".
        """
        spec = cls._spec_of(spec)
        return cls(cls._stamped({k: v for k, v in sections.items() if v is not None}, spec), spec)

    def write(self, path: Optional[str] = None, *, indent: Optional[int] = 1) -> str:
        """Put the document inside its payload; return the path written.

        Atomically either way, so a reader sees either the old file or the
        complete new one: a truncated document would read as no section, a
        silently unfaithful read rather than a failed one. Where the payload
        cannot hold it -- it is not there yet, it is a package, or it is no
        file of a format this interpreter can write -- it lies beside it, so
        nothing is lost.

        Parameters:
            path: The payload's path or the beside file's; defaults to :attr:`path`.
            indent: JSON indent of a document written beside its payload.

        Raises:
            ValueError: No *path* given and none known.
        """
        target = path or self._path
        if not target:
            raise ValueError("No path given and this document has none.")
        payload, beside = self._payload_of(target, self._spec), self.path_for(target, self._spec)
        if self._put_inside(payload):
            if os.path.isfile(beside):
                os.remove(beside)  # an earlier write's, superseded
            self._path = payload
        else:
            FileUtils.write_json(beside, self._data, indent=indent)
            self._path = beside
        return self._path

    @classmethod
    def fold(cls, payload_path: str, spec: Optional[SidecarSpec] = None) -> "Sidecar":
        """Put a document lying beside *payload_path* inside it, for the parent
        of a producer that could only write one there; the document as the
        payload then carries it. The producer is the parent's own script, of
        its release, so the versions it states none of are this release's
        (``SidecarSpec.stamp``). A damaged one is left where it lies."""
        spec = cls._spec_of(spec)
        payload = cls._payload_of(payload_path, spec)
        beside = cls.path_for(payload, spec)
        if os.path.isfile(beside):
            loaded = FileUtils.read_json(beside, default=cls._UNREAD)
            if isinstance(loaded, Mapping):
                cls(cls._stamped(loaded, spec), spec).write(payload)
            elif loaded is not cls._UNREAD:
                cls(loaded, spec).write(payload)
        return cls.read(payload, spec)

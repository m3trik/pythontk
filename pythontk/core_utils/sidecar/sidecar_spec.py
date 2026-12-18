# !/usr/bin/python
# coding=utf-8
"""The template a document is read and written by: its key, versions and sections."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple

from pythontk.core_utils.sidecar.sidecar_section import SidecarSection

__all__ = ["SidecarSpec"]


@dataclass(frozen=True)
class SidecarSpec:
    """What a document is: given as data, read by :class:`~pythontk.Sidecar`.

    One template is one kind of document. Whoever needs one makes it, at
    import or at run time, and passes it to every :class:`~pythontk.Sidecar`
    call; the sidecar holds no list of them.

    Parameters:
        key: The document's name in its payload's head.
        sections: Its sections (:class:`~pythontk.SidecarSection`), each
            declared once.
        version: The version of its frame (its keys, where it rides) this
            release writes.
        oldest: The oldest frame version this release reads; defaults to
            *version*.
        release: The release whose writer writes *oldest*, and a section's
            where it names none: a refused document's cure, on the sending
            side.
        suffix: Appended to the payload's path where the document lies beside
            it; defaults to ``.<key>.json``.
        title: What a refusal calls the document; defaults to
            ``The '<key>' sidecar``.
        resend: The sending side's cure in a refusal.
        holders: What reads and writes the document in a payload of each
            format, ``{extension: name at the package's root}``; defaults to
            :attr:`~pythontk.Sidecar.HOLDERS`.
    """

    #: Key of a document's own version: its frame, not its sections'.
    VERSION_KEY = "version"
    #: Key of the versions of the sections a document carries, ``{section: version}``.
    VERSIONS_KEY = "versions"

    key: str
    sections: Tuple[SidecarSection, ...] = ()
    version: int = 1
    oldest: Optional[int] = None
    release: str = ""
    suffix: Optional[str] = None
    title: Optional[str] = None
    resend: str = "write it again"
    holders: Optional[Mapping[str, str]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError(f"A document's key is a word, not {self.key!r}.")
        if type(self.version) is not int or self.version < 1:
            raise ValueError(f"{self.key!r}: its version is a whole number from 1, not {self.version!r}.")
        oldest = self.version if self.oldest is None else self.oldest
        if type(oldest) is not int or not 1 <= oldest <= self.version:
            raise ValueError(f"{self.key!r}: its oldest version is 1 to {self.version}, not {oldest!r}.")
        sections = tuple(self.sections)
        names = [section.name for section in sections]
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"{self.key!r} declares {twice} more than once.")
        keys = sorted({self.VERSION_KEY, self.VERSIONS_KEY} & set(names))
        if keys:
            raise ValueError(f"{self.key!r} declares a document key as a section: {keys}.")
        set_ = object.__setattr__
        set_(self, "oldest", oldest)
        set_(self, "sections", sections)
        set_(self, "suffix", self.suffix or f".{self.key}.json")
        set_(self, "title", self.title or f"The {self.key!r} sidecar")

    def section(self, name: str) -> Optional[SidecarSection]:
        """The declared section *name*, or ``None``."""
        return next((s for s in self.sections if s.name == name), None)

    def declared(self, owner: Optional[str] = None) -> Tuple[SidecarSection, ...]:
        """The declared sections, in order; *owner*'s alone when given."""
        return tuple(s for s in self.sections if owner is None or s.owner == owner)

    def stamp(self, sections: Optional[Iterable[Any]] = None) -> Dict[str, int]:
        """``{section: version}`` this release writes, for each declared section
        among *sections* (names, or a document's keys), or for every one."""
        wanted = None if sections is None else set(sections)
        return {s.name: s.version for s in self.sections if wanted is None or s.name in wanted}

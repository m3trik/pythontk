# !/usr/bin/python
# coding=utf-8
"""One section of a sidecar document: its word, its owner and its version."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional

__all__ = ["SidecarSection"]


@dataclass(frozen=True)
class SidecarSection:
    """A section of a document, declared in its :class:`~pythontk.SidecarSpec`.

    A section's contents stay its owner's: the sidecar knows that the section
    exists and what version its shape is at, never what it holds. Its version
    moves when its shape changes, and a reader refuses a document carrying the
    section at a version it does not read.

    Parameters:
        name: The section's word in the document.
        owner: Who writes it and reads it.
        version: The version of the shape this release writes.
        oldest: The oldest version this release still reads; defaults to
            *version*.
        release: The release whose writer writes *oldest*: an older
            section's cure, on the sending side. Empty: the document's
            (``SidecarSpec.release``).
        words: The vocabulary the section's content is spelled with
            (``{"units": ["cm", "m"]}``), declared with it so a reader takes
            it from here and a pin of the section holds it.
    """

    name: str
    owner: str
    version: int = 1
    oldest: Optional[int] = None
    release: str = ""
    words: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"A section's name is a word, not {self.name!r}.")
        if type(self.version) is not int or self.version < 1:
            raise ValueError(f"{self.name!r}: its version is a whole number from 1, not {self.version!r}.")
        oldest = self.version if self.oldest is None else self.oldest
        if type(oldest) is not int or not 1 <= oldest <= self.version:
            raise ValueError(f"{self.name!r}: its oldest version is 1 to {self.version}, not {oldest!r}.")
        object.__setattr__(self, "oldest", oldest)

    def reads(self, stated: Any) -> bool:
        """Whether a reader of this release reads the section stated at *stated*:
        a whole number from :attr:`oldest` to :attr:`version`."""
        return type(stated) is int and self.oldest <= stated <= self.version

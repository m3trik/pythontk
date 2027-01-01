# !/usr/bin/python
# coding=utf-8
"""The scene records an ASCII FBX carries, stated in its text.

``_records`` edits the binary container, which every other pass reads; a person
may still export the text one, and its records are stated as well.
"""

import re
from typing import Any, Collection, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.scene_export.scene_records import Scope
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase
from pythontk.file_utils._file_utils import FileUtils


class _AsciiCarriers:
    """The carriers of one ASCII FBX of version 7 (*buf*, its bytes)."""

    _MODEL = re.compile(
        rb'^\tModel: (\d+), "Model::([^"\n]*)", "[^"\n]*" \{\r?\n(?:.*\n)*?\t\}\r?\n', re.M
    )
    _ROW = re.compile(
        rb'^\t\t\tP: "([^"\n]*)", "KString", "[^"\n]*", "([^"\n]*)", "([^"\n]*)"\r?\n', re.M
    )
    #: What stands for a character a string of the file cannot hold.
    _ESCAPES = (('"', "&quot;"), ("\n", "&lf;"), ("\r", "&cr;"))
    _ID = 4_100_000_000

    def __init__(self, buf: Any):
        self.buf = buf

    @classmethod
    def reads(cls, buf: Any) -> bool:
        """Whether *buf* is an ASCII FBX of a version read here."""
        found = re.search(rb"^\tFBXVersion: (\d+)", buf[:4096], re.M)
        return bool(found) and int(found[1]) >= 7000

    def _at(self, pattern: bytes, start: int = 0) -> Optional[int]:
        """Where the line after the first one *pattern* finds starts."""
        found = re.compile(pattern + rb"[^\n]*\n", re.M).search(self.buf, start)
        return found.end() if found else None

    def stated(
        self, target: str, texts: Mapping[str, str], keys: Collection[str], place: Mapping[str, Sequence[float]]
    ) -> Optional[str]:
        """*target*'s part: the file with *texts* on the scene's own carrier, made at
        *place* where it has none, and none of *keys* besides on any; ``None`` where that
        changes nothing."""
        name, edits = SceneStoreBase.name(Scope.DELIVERABLE), []  # type: str, List[Tuple[int, int, bytes]]
        own, left = None, dict(texts)
        end = b"\r\n" if b"\r\n" in self.buf[:4096] else b"\n"
        for model in self._MODEL.finditer(self.buf):
            called = model[2].decode("utf-8", "replace")
            if not SceneStoreBase.is_carrier(called):
                continue
            mine = called == name and self._at(rb'^\tC: "OO",%s,0\r?$' % model[1]) is not None
            for row in self._ROW.finditer(self.buf, *model.span()):
                key = row[1].decode("utf-8", "replace")
                if mine and key in left:
                    text = self._row(key, left.pop(key), row[2], end)
                elif key not in keys:
                    continue
                else:
                    text = b""
                if text != row[0]:
                    edits.append((*row.span(), text))
            if mine:
                block = self._at(rb"^\t\tProperties70:  \{", model.start())
                own = FileUtils.find_mapped(self.buf, b"\t\t}", block) if block and block < model.end() else None
        if left:
            rows = b"".join(self._row(key, text, b"U", end) for key, text in left.items())
            stands = b"".join(
                b'\t\t\tP: "%s", "%s", "", "A",%s%s' % (at.encode(), at.encode(), ",".join(f"{v:g}" for v in xyz).encode(), end)
                for at, xyz in place.items()
            )
            edits += [(own, own, rows)] if own else self._carrier(name.encode(), stands + rows, end)
        if not edits:
            return None

        def write(part: str) -> None:
            with open(part, "wb") as out:
                at = 0
                for start, stop, text in sorted(edits):
                    out.write(self.buf[at:start])
                    out.write(text)
                    at = stop
                out.write(self.buf[at:])

        return FileUtils.atomic_write(target, write, promote=False)

    @classmethod
    def _row(cls, key: str, text: str, flags: bytes, end: bytes) -> bytes:
        for held, stands in cls._ESCAPES:
            text = text.replace(held, stands)
        return b'\t\t\tP: "%s", "KString", "", "%s", "%s"%s' % (key.encode(), flags, text.encode(), end)

    def _carrier(self, name: bytes, rows: bytes, end: bytes) -> List[Tuple[int, int, bytes]]:
        """The edits that make the scene's own carrier, holding *rows*."""
        uid = self._ID
        while any(FileUtils.find_mapped(self.buf, b"%d" % each) >= 0 for each in (uid, uid + 1)):
            uid += 2
        model = b"".join(
            line + end
            for line in (
                b'\tNodeAttribute: %d, "NodeAttribute::%s", "Null" {' % (uid + 1, name),
                b'\t\tTypeFlags: "Null"',
                b"\t}",
                b'\tModel: %d, "Model::%s", "Null" {' % (uid, name),
                b"\t\tVersion: 232",
                b"\t\tProperties70:  {",
            )
        ) + rows + b"\t\t}" + end + b"\t}" + end
        wires = b"".join(b'\tC: "OO",%d,%d%s' % (*pair, end) for pair in ((uid, 0), (uid + 1, uid)))
        objects, wired = self._at(rb"^Objects:  \{"), self._at(rb"^Connections:  \{")
        if objects is None or wired is None:
            raise ValueError("an FBX without its Objects or Connections section")
        return [(objects, objects, model), (wired, wired, wires)]

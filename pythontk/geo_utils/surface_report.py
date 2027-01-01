# !/usr/bin/python
# coding=utf-8
"""What a :class:`~pythontk.geo_utils.surface_check.SurfaceCheck` may find, the limits it is held to, and
how it is told."""

import math
from typing import List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from pythontk.core_utils.operation_catalog.outcome import Issue

Point = Tuple[float, float, float]
#: One limit for every name, or a limit by name, where a name left out keeps the field's default.
Limit = Union[None, float, Mapping[str, Optional[float]]]


class SurfaceLimits(NamedTuple):
    """The most of each fault a changed mesh may have and still carry what its original does.

    ``None`` leaves a fault unread; ``math.inf`` reads it and lets any amount pass.
    """

    #: How far a corner's normal may lean from the original's there, in degrees; and on a mesh whose
    #: vertices are others now (reduced, smoothed, cut), which can only come near.
    normals: Optional[float] = 1.0
    remade_normals: Optional[float] = 35.0
    #: How far a named value may be off, in its own unit (a color's channel: 0 to 1); and on a mesh of
    #: other vertices. The first is half a step of an 8-bit color, so a trip through one passes.
    values: Limit = 0.005
    remade_values: Limit = 0.05
    #: How much of the marked edges (hard, or whatever else a caller marks) may be marked no more, and how
    #: much may be newly marked, in percent of their length; and on a mesh of other vertices. A mark counts
    #: where it shows nothing, too: on a flat face it shows at the next edit. ``None`` for a trip through
    #: a file format that writes its own.
    lines: Optional[float] = 0.0
    remade_lines: Optional[float] = None
    #: How much of the surface may wear another material, told by its name, in percent. ``None`` for a file
    #: brought in beside its original, where an application renames what it brings.
    materials: Optional[float] = 0.0
    #: How many faces may lie past the limit above, of the normals, of each value and of the materials; or how
    #: much of the surface, in percent. Either is enough. The report names those let through.
    faces: float = 0
    share: float = 0.0
    #: Things the original carries and the changed mesh does not (a color set); and the other way about.
    missing: Optional[float] = 0
    added: Optional[float] = None
    #: Faces that stand where the original has nothing, so that nothing says what they should carry.
    new: Optional[float] = 0
    #: How far from the original's surface a corner may stand and still be held to it, in percent of its
    #: size; and how far a border between two values may have moved on a mesh of other vertices.
    reach: float = 2.0
    moved: float = 0.5

    def of(self, kind: str, name: str = "", same: bool = True) -> Optional[float]:
        """The limit *name* is held to: *kind* is ``normals``, ``values``, ``lines`` or ``materials``, and
        *same* whether the vertices are the original's."""
        field = kind if same or kind == "materials" else f"remade_{kind}"
        given = getattr(self, field)
        return given.get(name, self._field_defaults[field]) if isinstance(given, Mapping) else given

    def checked(self) -> "SurfaceLimits":
        """Itself, once every limit is seen to be one.

        Raises:
            ValueError: One is below 0 or no number, or an allowance is ``None``.
        """
        for field, given in self._asdict().items():
            for limit in given.values() if isinstance(given, Mapping) else (given,):
                if limit is None and field not in ("faces", "share", "reach", "moved"):
                    continue
                if limit is None or not limit >= 0:
                    raise ValueError(f"SurfaceLimits.{field} is 0 or more, not {limit!r}.")
        return self


class SurfaceStray(NamedTuple):
    """How far one thing the surface carries is off, at the farthest."""

    #: ``normals``, ``materials`` or ``values``, and the value's name.
    kind: str
    name: str
    #: Degrees for normals, else the value's own unit; ``inf`` where one of the two has none there. A
    #: material's is a number that says nothing but whether it is another.
    worst: float
    #: The changed mesh's face it is on, and where.
    face: int
    at: Point
    #: Its faces past the limit, and how much of the surface they are, in percent.
    faces: List[int]
    share: float
    #: The material worn there, and the original's.
    wears: Tuple[str, ...] = ()


class SurfaceLines(NamedTuple):
    """How the edges marked one way differ."""

    #: What they are marked as: ``hard``.
    name: str
    #: The original's edges marked no more, and the changed mesh's newly so: each two vertex numbers of the
    #: mesh it is in.
    lost: List[Tuple[int, int]]
    new: List[Tuple[int, int]]
    #: How much of the marked length each is, in percent.
    lost_share: float
    new_share: float


class SurfaceReport(NamedTuple):
    """What :meth:`SurfaceCheck.compare` read. ``str()`` of it is a few lines to print."""

    limits: SurfaceLimits
    #: How the two were matched: by ``number``, by ``place``, or not at all (empty).
    matched: str
    #: Whether the changed mesh has the original's vertices, however its faces are cut.
    same: bool
    #: How large its surface is, in percent of the original's. No limit holds it: one that has only a part
    #: of the original's faces left can carry on them all it did.
    area: float
    #: What both carry and the limits read.
    strays: List[SurfaceStray]
    lines: List[SurfaceLines]
    #: What only one of the two carries, by name.
    missing: List[str]
    added: List[str]
    #: Faces of the changed mesh that stand where the original has nothing: they are not judged.
    new: List[int]
    #: Faces of the changed mesh with a corner that is no finite number, or a normal of no direction, where
    #: the original has fewer: they fail any limits.
    broken: List[int]

    @property
    def ok(self) -> bool:
        """Whether nothing passes its limit."""
        return not self.issues

    @property
    def issues(self) -> List[Issue]:
        """Each fault past its limit, its code one of ``surface.broken``, ``surface.unmatched``,
        ``surface.missing``, ``surface.added``, ``surface.normals``, ``surface.values``,
        ``surface.materials``, ``surface.new``, ``surface.lines``, its location the name of the value or the mark."""
        return [issue for issue, let in self._told() if not let]

    @property
    def let_through(self) -> List[Issue]:
        """What differs and passes, because the limits let some of it: the same codes."""
        return [issue for issue, let in self._told() if let]

    def _told(self) -> List[Tuple[Issue, bool]]:
        """Each difference, and whether the limits let it through."""
        told, limits = [], self.limits

        def add(code: str, message: str, where: Optional[str] = None, let: bool = False) -> None:
            told.append((Issue(code=f"surface.{code}", message=message, location=where or None), let))

        if self.broken:
            said = self._count(self.broken, "face has", "faces have")
            add("broken", f"{said} a corner or a normal that is no number (face {self.broken[0]}).")
        if not self.matched:
            add("unmatched", "No face stands where one of the original's does, so the two cannot be compared.")
            return told
        for code, names, limit, said in (
            ("missing", self.missing, limits.missing, "It is gone."),
            ("added", self.added, limits.added, "The original has none by this name."),
        ):
            for name in names if limit is not None else ():
                add(code, said, name, len(names) <= limit)
        for stray in self.strays:
            if stray.faces:
                most = max(limits.share, limits.materials) if stray.kind == "materials" else limits.share
                let = len(stray.faces) <= limits.faces or stray.share <= most
                add(stray.kind, self._strayed(stray), stray.name, let)
        if limits.new is not None and self.new:
            said = self._count(self.new, "face stands", "faces stand")
            said = f"{said} where the original has nothing (face {self.new[0]})."
            add("new", said, let=len(self.new) <= limits.new)
        for lines in self.lines:
            limit = limits.of("lines", lines.name, self.same)
            for edges, share, said in (
                (lines.lost, lines.lost_share, f"{lines.name} no more"),
                (lines.new, lines.new_share, f"{lines.name} where the original's are not"),
            ):
                if edges:
                    count = self._count(edges, "edge is", "edges are")
                    first = f"{edges[0][0]}-{edges[0][1]}"
                    said = f"{count} {said} ({self._percent(share)} of the marked length; first {first})."
                    add("lines", said, lines.name, share <= limit)
        return told

    def _strayed(self, stray: SurfaceStray) -> str:
        some = f"{self._count(stray.faces, 'face', 'faces')} ({self._percent(stray.share)} of the surface)"
        where = f"face {stray.face}, at {', '.join(f'{v:.4g}' for v in stray.at)}"
        if stray.wears:
            now, was = (name or "none" for name in stray.wears)
            verb = "wears" if len(stray.faces) == 1 else "wear"
            return f"{some} {verb} another material: {now}, where the original has {was} ({where})."
        limit = self.limits.of(stray.kind, stray.name, self.same)
        if math.isinf(stray.worst):
            return f"{some} otherwise: one of the two has nothing there ({where})."
        if stray.kind == "normals":
            return f"{some} shaded otherwise: a normal leans up to {stray.worst:.3g} degrees, past {limit:g} ({where})."
        return f"{some} otherwise: up to {stray.worst:.3g} off, past {limit:g} ({where})."

    @staticmethod
    def _count(items: Sequence, one: str, many: str) -> str:
        return f"{len(items):,} {one if len(items) == 1 else many}"

    @staticmethod
    def _percent(share: float) -> str:
        return f"{share:.0f}%" if share >= 10 else f"{share:.2g}%"

    def __str__(self) -> str:
        issues, let = self.issues, self.let_through
        read = [f"{s.name or s.kind} {f'{s.worst:.3g} ' if not s.wears else ''}off" for s in self.strays]
        matched = f"matched by {self.matched}" if self.matched else "unmatched"
        matched += "" if self.same or not self.matched else ", other vertices"
        verdict = f"{len(issues)} fault{'s' if len(issues) > 1 else ''}" if issues else "ok"
        lines = [f"surface: {'; '.join([matched, *read])}: {verdict}{f', {len(let)} let through' if let else ''}"]
        lines += [f"  {i.code:18}{i.location or '':10}{i.message}" for i in issues]
        return "\n".join(lines + [f"  let through: {i.location or i.code[8:]}: {i.message}" for i in let])

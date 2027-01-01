# !/usr/bin/python
# coding=utf-8
"""The half of a host's ``CHECKS`` that is the same in every application: judging what a tool left."""

import dataclasses
from typing import Any, Callable, Dict, Hashable, List, Mapping, Optional, Sequence, Union

import numpy as np

from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.geo_utils.deform_report import DeformLimits
from pythontk.geo_utils.shape_check import ShapeCheck, ShapeLimits
from pythontk.geo_utils.surface_report import SurfaceLimits
from pythontk.math_utils.motion_check import MotionCheck

#: What became of what a tool was to keep, a fault each. An ``Issue``'s code tells the trial one fault from
#: another wherever it shows; a sentence is told apart by its words.
After = Callable[[], List[Union[Issue, str]]]


class TrialChecks:
    """Checks for a :class:`~pythontk.testing.trial_host.TrialHost` to give under a name of its own.

    Each is called before the tool, with what the objects given hold and how to read it again, and returns
    the question asked after it.
    """

    @classmethod
    def shape(
        cls,
        held: Mapping[Hashable, Any],
        read: Callable[[], Mapping[Hashable, Any]],
        play: Callable[[], None],
        limits: Optional[ShapeLimits] = None,
    ) -> After:
        """The surface of each object: as the tool left it, and once the time is played, when keys take
        back what was written over them.

        Parameters:
            held: By object, the arrays a ``ShapeCheck`` takes.
            read: Gives the same again, ``None`` for an object that is gone.
            play: Steps the scene's time away and back.
            limits: How much of each fault may be; ``ShapeLimits()`` when ``None``.
        """

        own = ShapeLimits() if limits is None else limits

        def after() -> List[Issue]:
            left = read()
            found = cls._strayed(held, left, own)
            if not found:
                play()
                moved = {key: surface for key, surface in read().items() if not cls._same(left[key], surface)}
                found = [
                    dataclasses.replace(i, code=f"{i.code}.played", message=f"once the time is played: {i.message}")
                    for i in cls._strayed(held, moved, own)
                ]
            return found

        return after

    @staticmethod
    def _same(one: Any, other: Any) -> bool:
        if one is None or other is None:
            return one is other
        return all(a.shape == b.shape and np.allclose(a, b, atol=1e-5) for a, b in zip(one, other))

    @classmethod
    def _strayed(cls, held: Mapping[Hashable, Any], now: Mapping[Hashable, Any], limits: ShapeLimits) -> List[Issue]:
        found = []
        for key, surface in now.items():
            if surface is None:
                found.append(Issue(code="shape.gone", message="the object is gone"))
            elif not cls._same(held[key], surface):
                # Whether the surface strays is asked first, which is many times quicker than how far.
                check, asked, most = ShapeCheck(*held[key]), limits, limits.stray
                if most is not None and check.stray(*surface, limit=most) <= most:
                    asked = limits._replace(stray=None)
                found += check.compare(*surface, limits=asked, precision=5).issues
        return found

    @staticmethod
    def uvs(
        held: Mapping[Hashable, Mapping[str, Any]],
        read: Callable[[Optional[Hashable]], Mapping[str, Any]],
        noun: str = "UV set",
        limits: Optional[float] = None,
    ) -> After:
        """The UVs of each object, in every set: on it, or on what a tool made of its faces.

        Parameters:
            held: By object, a ``UvCheck`` of each of its sets, by name.
            read: The same of one object now; given ``None``, of all that the objects may have become,
                read as one.
            noun: What the application calls a set.
            limits: The farthest a UV may move (``UvCheck.compare``'s tolerance).
        """

        def after() -> List[Issue]:
            faults: List[Issue] = []
            for key, before in held.items():
                changes: Dict[str, Any] = {}
                for holder in (key, None):  # another object may hold its faces now, or some of them
                    now = read(holder)
                    found = {name: check.compare(now[name], limits) for name, check in before.items() if name in now}
                    if any(change.matched for change in found.values()):
                        changes = found
                        if all(now[name].faces >= before[name].faces for name in found):
                            break
                if not changes:
                    faults.append(Issue(code="uvs.gone", message="its UVs are gone"))
                    continue
                for name in before:
                    if name in changes:
                        faults += [dataclasses.replace(i, location=name) for i in changes[name].issues]
                    else:
                        faults.append(Issue(code="uvs.set_gone", message=f"the {noun} {name} is gone"))
            return faults

        return after

    @staticmethod
    def surface(
        held: Mapping[Hashable, Any],
        whole: Any,
        left: Callable[[Optional[Hashable]], Sequence[Any]],
        compare: Callable[..., Any],
        limits: Optional[SurfaceLimits] = None,
    ) -> After:
        """The normals, hard edges and colors of each object: on it, or, where a tool made others of its
        faces, on all they may have become, read as one.

        Parameters:
            held: By object, its ``SurfaceCheck``.
            whole: That of all of them, as one.
            left: One object as it is now, for *compare* to take, none if it is gone; given ``None``, all
                that may hold the objects' faces.
            compare: The host library's ``compare_surface``.
            limits: How much of each fault may be; ``SurfaceLimits()`` when ``None``.
        """

        def after() -> List[Issue]:
            own = SurfaceLimits() if limits is None else limits
            reports = [compare(left(key), check, own) for key, check in held.items()]
            # One that has all it had is told by itself; of one with less, another may hold the rest now.
            whole_yet = all(r.matched == "number" or r.matched and r.area > 100 - 1e-4 for r in reports)
            if not whole_yet or not all(report.ok for report in reports):
                made = compare(left(None), whole, own._replace(new=None))  # a tool may add what stands elsewhere
                if made.area < 100 - 1e-4:  # but not in place of what is gone: what those carry, nothing says
                    made = made._replace(limits=own)
                if made.ok or not whole_yet:
                    reports = [made]
            return [issue for report in reports for issue in report.issues]

        return after

    @staticmethod
    def motion(anim: Any, given: Sequence[Any], limits: Any = None, frames: Sequence[float] = (1, 4, 7, 10)) -> After:
        """How each object moves, and all beneath it. A change of its own space that is the same at every
        frame (a freeze, a new pivot) leaves its motion the one it was.

        Parameters:
            anim: The host library's ``AnimUtils``: its ``get_motion_check`` and ``compare_motion``.
            given: The objects, as those take them.
            limits: A ``MotionLimits``; its own when ``None``.
            frames: Those a trial's scenes move over.
        """
        try:
            held = anim.get_motion_check(given, frames=frames)
        except MotionCheck.NothingPlaced:
            return list
        return lambda: anim.compare_motion(None, held, limits, from_first=True).issues

    @staticmethod
    def deform(
        held: Any,
        read: Callable[[bool], Sequence[Any]],
        compare: Callable[..., Any],
        limits: Optional[DeformLimits] = None,
    ) -> After:
        """How skinned meshes deform, by their weights: on the objects given, or on what a tool made of their
        faces.

        Parameters:
            held: The ``DeformCheck`` of the objects given, read as one.
            read: Those of them there now; given ``True``, all that they may have become too.
            compare: The host library's ``compare_deform``.
            limits: How much of each fault may be; when ``None``, ``DeformLimits()``, but that a tool may add
                what stands elsewhere. Where fewer vertices than were held stand on the original, what stands
                elsewhere may be the rest of them, and is told.
        """

        own = DeformLimits(new=None) if limits is None else limits

        def after() -> List[Issue]:
            report = None
            for every in (False, True):  # others may hold what the objects given no longer do
                try:
                    report = compare(read(every), held, own)
                except ValueError:  # none is a mesh
                    continue
                if report.judged >= held.count:
                    break
            if report is None:
                return [Issue(code="deform.gone", message="its mesh is gone")]
            if limits is None and report.new and report.judged < held.count:
                report = report._replace(limits=DeformLimits())
            return list(report.issues)

        return after

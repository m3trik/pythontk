# coding=utf-8
"""What a rig may say, and which of it the converter's scenes do.

The words are the contract's own (``ptk.RigGraph.OPS``): every op, each role and channel of it, each
parameter, and of one with a set of words each of those, of one that may move a plug and keys. A new
row there is a word with no scene until one is added: ``test_maya_scene_trip.py`` holds that its scenes
say each, but those here, and ``test_blender_scene_trip.py`` that its own say those of :attr:`RigWords.BLENDER`.
"""

import typing
from typing import Any, Dict, Iterable, Iterator, List, Set, Tuple

import pythontk as ptk


class RigWords:
    """The words of the rig contract."""

    PLUG, KEYS = "by a plug", "by keys"
    #: Those a scene made in Blender alone says.
    BLENDER: Tuple[str, ...] = (
        "transform/blend sources.name", "transform/aim up_ref.along",
        "transform/ik of scale", "transform/ik blend by keys", "transform/ik blend_by", "transform/ik blend_by = goal", "transform/ik turns_end", "transform/ik turns_end = True",
        "transform/ik hinged", "transform/ik hinged = True", "transform/ik bend.*", "transform/ik on",
        "transform/ik pole_angle", "transform/ik pole_angle by a plug", "transform/ik pole_angle by keys",
        "transform/spline_ik of translate", "transform/spline_ik of scale", "transform/spline_ik carried", "transform/spline_ik carried = True", "transform/spline_ik constraints",
        "transform/spline_ik stretch.enabled", "transform/spline_ik stretch.enabled = True", "transform/spline_ik stretch.mode", "transform/spline_ik stretch.shares", "transform/spline_ik stretch.side",
        "transform/path twist.roll", "transform/path twist.roll by keys", "transform/path twist.along", "transform/path laps", "transform/path laps = True",
        "transform/matrix sources.pick", "transform/matrix sources.pick = wrapped", "transform/matrix sources.pick = near", "transform/matrix sources.own", "transform/matrix sources.own = True",
        "transform/stack", "transform/stack of offset_parent", "transform/stack constraints", "transform/stack program",
        "transform/stack sources.weight", "transform/stack sources.weight by a plug", "transform/stack sources.weight by keys", "idle/stack",
    )  # fmt: skip
    #: Those no file makes a reader say, and why.
    NEVER: Dict[str, str] = {
        **{f"transform/spline_ik twist.{way} by keys": "a handle's keys are its own attribute's, which the record names" for way in ("roll", "start", "end", "scale")},
        "transform/path twist.roll by a plug": "how a curve twists follows from all its points at once: read off it, a key a frame",
        **{f"transform/character solves {way}": "each part of it says its own numbers" for way in ("by a plug", "by keys")},
        "transform/character keying = False": "Maya gives a control rig its keying groups as it makes it (one without: ``test_ma_humanik.py``)",
        "channel/program tables": "the curves of a character's solves, which its own record says part by part",
        "channel/linear sources.weight by a plug": "a source that is another number is that number's plug",
        "channel/linear blend by a plug": "an animation layer a number drives stays behind, and what plays in it is baked, said so",
        "opaque/opaque unread": "a reader's own fault, which no scene is to find",
    }

    @classmethod
    def _ways(cls, kind: Any) -> Iterator[Any]:
        """The words a parameter of the type *kind* may be, or a list of it hold."""
        if typing.get_origin(kind) is typing.Literal:
            yield from typing.get_args(kind)
        elif kind is bool:
            yield from (False, True)
        elif typing.get_origin(kind) is list:
            for part in typing.get_args(kind):
                yield from cls._ways(part)

    @classmethod
    def _shared(cls) -> Dict[Tuple[str, str], str]:
        """``{(op, parameter): what it is called here}``: one that several ops take is one word, by the
        first of them, for one reader says it of them all."""
        first: Dict[int, str] = {}
        return {(key, path): first.setdefault(id(row), f"{key} {path}") for key, op in ptk.RigGraph.OPS.items() for path, row in op.params.items()}

    @classmethod
    def all(cls) -> List[str]:
        """Every word of the contract."""
        called, out = cls._shared(), []
        for key, op in ptk.RigGraph.OPS.items():
            out += [key, *(f"{key}, a {role}" for role in op.roles if role != "*"), *(f"{key} of {channel}" for channel in op.channels or ())]
            for path, row in op.params.items():
                name = called[key, path]
                out += [name, *((f"{name} {cls.PLUG}", f"{name} {cls.KEYS}") if row.moves else ()), *(f"{name} = {way}" for way in cls._ways(row.type))]
        return list(dict.fromkeys(out))

    @classmethod
    def of(cls, records: Iterable[Any]) -> Set[str]:
        """The words *records* (``ptk.RigRecord``) say, the default of each parameter one leaves out among them."""
        called, out = cls._shared(), set()
        for record in records:
            key, op = record.key, ptk.RigGraph.OPS[record.key]
            out.add(key)
            out.update(f"{key}, a {source.get('role')}" for source in record.sources if source.get("role") in op.roles)
            if isinstance(record.target, dict):
                out.update(f"{key} of {channel}" for channel in record.target.get("channels") or ())
            left = dict(op.params)
            for path, value in op.said(record):
                row = op.param(path)
                path = path if path in op.params else next((name for name in op.params if op.params[name] is row), "")
                if row is None or value == {}:
                    continue
                left.pop(path, None)
                name = called[key, path]
                out.add(name)
                for part in value if isinstance(value, list) else [value]:
                    out.update({f"{name} {cls.PLUG}"} if ptk.RigGraph.is_plug(part) else {f"{name} {cls.KEYS}"} if ptk.RigGraph.is_keyed(part) else ())
                    out.update(f"{name} = {way}" for way in cls._ways(row.type) if type(way) is type(part) and way == part)
            for path, row in left.items():
                out.update(f"{called[key, path]} = {way}" for way in cls._ways(row.type) if way == row.default)
        return out

    @classmethod
    def unsaid(cls, said: Set[str]) -> List[str]:
        """The words no scene says, where those made in Maya say *said*."""
        return [word for word in cls.all() if word not in said and word not in cls.BLENDER and word not in cls.NEVER]

# !/usr/bin/python
# coding=utf-8
"""A scene's census, and what a trip between two applications changed of it.

A trip (from one application to another and back) returns the scene it
took: each node under its name, type and parent, what a person added to it, its keys,
its rig and its values. :class:`SceneCensus` states what an open scene holds in one
shape that each application counts into with its own API, never the converter's
readers, so a fault of the converter cannot hide itself. :meth:`SceneCensus.differences`
holds a census taken after a trip against the one taken before, each difference
classed (:attr:`SceneCensus.KINDS`).

A host binds its count (:attr:`SceneCensus.HOST`, a :class:`CensusHost`);
:class:`PureCensusHost` counts nothing.
"""

from __future__ import annotations

import math

from typing import Any, Dict, Iterable, List, Mapping, NamedTuple, Optional, Protocol, Sequence, Tuple, runtime_checkable

from pythontk.math_utils.quaternion import Quaternion

__all__ = ["CensusDifference", "CensusHost", "PureCensusHost", "SceneCensus"]


@runtime_checkable
class CensusHost(Protocol):
    """What a census asks of the application whose scene it counts."""

    def count(self, scope: Optional[Sequence[Any]] = None) -> Mapping[str, Any]:
        """The open scene's census as :meth:`SceneCensus.to_dict` states one: the
        nodes under *scope*'s (every node where None)."""


class PureCensusHost:
    """The :class:`CensusHost` with no scene behind it: nothing is counted."""

    @staticmethod
    def count(scope: Optional[Sequence[Any]] = None) -> Mapping[str, Any]:
        return {}


class CensusDifference(NamedTuple):
    """One way a census differs from an earlier one.

    Parameters:
        kind: One of :attr:`SceneCensus.KINDS`.
        node: The node it is of (its path), the counted kind or the shot.
        detail: What differs, in words: ``"+name"`` held now and not before,
            ``"-name"`` held before and not now, ``"a -> b"`` a value that changed.
    """

    kind: str
    node: str
    detail: str = ""


class SceneCensus:
    """What a scene holds, in one shape both applications count into.

    Parameters:
        nodes: ``{path: entry}``, each node under its path of names from the scene's
            root (``"rig|arm|hand"``, namespaces dropped). An entry holds ``type``
            (the application's word for the node), ``parent`` (its parent's path,
            ``""`` at the root) and, where it has any: ``attributes`` (what a person
            added to it), ``links`` (``"attribute>node"``: what such an attribute
            links it to), ``keyed`` (its keyed channels), ``driven`` (its channels a
            rig's math drives) and ``channels`` (``{channel: value}``: its own values,
            a number or a list of numbers).
        counted: ``{kind: how many}``: nodes held by count alone, their names none
            the other application can hold (a skin's pose, construction history).
        shots: ``{name: what it is}``: each shot, its range and members in words.
        app: The application that counted it.
    """

    VERSION = 1
    #: What counts a scene: an application binds its own (:class:`CensusHost`).
    HOST: CensusHost = PureCensusHost()
    #: The kinds of difference, in the order a report lists them.
    KINDS: Tuple[str, ...] = (
        "lost", "added", "renamed", "retyped", "reparented", "attribute", "link", "keyed", "driven", "channel", "counted", "shot",
    )  # fmt: skip
    #: The fields of an entry held as sets, each a kind of difference.
    SETS: Tuple[str, ...] = ("attributes", "links", "keyed", "driven")
    #: How far a value may move and be the same (scene units, degrees, parts).
    TOLERANCE = 1e-3
    #: Channels holding a turn as three angles, each with the channel naming its
    #: order (``None``: x, then y, then z): such a channel is the same while it turns
    #: alike, however its angles are written (-180 or 180, the other solution). A
    #: host's binding names its own.
    TURNS: Mapping[str, Optional[str]] = {}
    #: The orders an order channel's number names, by number; a word names itself.
    TURN_ORDERS: Tuple[str, ...] = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")
    #: Whether a turn's angles are degrees (else radians).
    DEGREES = True

    def __init__(
        self,
        nodes: Optional[Mapping[str, Mapping[str, Any]]] = None,
        counted: Optional[Mapping[str, int]] = None,
        shots: Optional[Mapping[str, str]] = None,
        app: str = "",
    ):
        self.nodes: Dict[str, Dict[str, Any]] = {path: dict(entry) for path, entry in (nodes or {}).items()}
        self.counted: Dict[str, int] = {kind: int(n) for kind, n in (counted or {}).items() if n}
        self.shots: Dict[str, str] = dict(shots or {})
        self.app = app

    # ------------------------------------------------------------------ shape
    @classmethod
    def of_scene(cls, scope: Optional[Sequence[Any]] = None) -> "SceneCensus":
        """The open scene's census, counted by :attr:`HOST` (the nodes under *scope*'s
        where given)."""
        return cls.from_dict(cls.HOST.count(scope))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SceneCensus":
        """A census from :meth:`to_dict`'s mapping.

        Raises:
            ValueError: It states a version this class does not read.
        """
        version = data.get("version", cls.VERSION)
        if version != cls.VERSION:
            raise ValueError(f"a scene census of version {version}; this reads {cls.VERSION}")
        return cls(data.get("nodes"), data.get("counted"), data.get("shots"), data.get("app", ""))

    def to_dict(self) -> Dict[str, Any]:
        """The census as plain data (JSON's), sets sorted."""
        nodes = {}
        for path, entry in sorted(self.nodes.items()):
            nodes[path] = {key: sorted(value) if key in self.SETS else value for key, value in sorted(entry.items()) if value or key == "parent"}
        return {"version": self.VERSION, "app": self.app, "nodes": nodes, "counted": dict(sorted(self.counted.items())), "shots": dict(sorted(self.shots.items()))}

    # ------------------------------------------------------------ differences
    def differences(self, before: "SceneCensus", tolerance: Optional[float] = None) -> List[CensusDifference]:
        """How this census, taken after a trip, differs from *before*, ordered by
        :attr:`KINDS` then node.

        A node is matched by its path; one that moved is matched by its name and type
        (``reparented``), one renamed by its parent and type where one alone fits
        (``renamed``); a matched node is held field by field, a value within
        *tolerance* (:attr:`TOLERANCE`) the same.
        """
        tolerance = self.TOLERANCE if tolerance is None else tolerance
        out: List[CensusDifference] = []
        then, now = before.nodes, self.nodes
        lost = [path for path in then if path not in now]
        added = [path for path in now if path not in then]
        pairs = [(path, path) for path in then if path in now]
        for kind, key in (("reparented", self._named), ("renamed", self._placed)):
            matched = self._pair(lost, added, then, now, key)
            for old, new in matched:
                detail = f"{then[old].get('parent') or '(root)'} -> {now[new].get('parent') or '(root)'}" if kind == "reparented" else f"{old} -> {new}"
                out.append(CensusDifference(kind, new, detail))
            pairs += matched
            taken_old, taken_new = {o for o, _ in matched}, {n for _, n in matched}
            lost = [p for p in lost if p not in taken_old]
            added = [p for p in added if p not in taken_new]
        out += [CensusDifference("lost", path, then[path].get("type", "")) for path in lost]
        out += [CensusDifference("added", path, now[path].get("type", "")) for path in added]
        for old, new in pairs:
            out += self._entry_differences(new, then[old], now[new], tolerance)
        for kind in sorted(set(before.counted) | set(self.counted)):
            a, b = before.counted.get(kind, 0), self.counted.get(kind, 0)
            if a != b:
                out.append(CensusDifference("counted", kind, f"{a} -> {b}"))
        for name in sorted(set(before.shots) | set(self.shots)):
            a, b = before.shots.get(name), self.shots.get(name)
            if a != b:
                out.append(CensusDifference("shot", name, f"{a or '(none)'} -> {b or '(none)'}"))
        order = {kind: i for i, kind in enumerate(self.KINDS)}
        return sorted(out, key=lambda d: (order[d.kind], d.node, d.detail))

    @staticmethod
    def _named(path: str, entry: Mapping[str, Any]) -> Tuple[str, str]:
        return path.rsplit("|", 1)[-1], entry.get("type", "")

    @staticmethod
    def _placed(path: str, entry: Mapping[str, Any]) -> Tuple[str, str]:
        return entry.get("parent", ""), entry.get("type", "")

    @staticmethod
    def _pair(lost: Sequence[str], added: Sequence[str], then: Mapping, now: Mapping, key) -> List[Tuple[str, str]]:
        """The lost and added paths that *key* pairs one to one."""
        olds: Dict[Any, List[str]] = {}
        news: Dict[Any, List[str]] = {}
        for path in lost:
            olds.setdefault(key(path, then[path]), []).append(path)
        for path in added:
            news.setdefault(key(path, now[path]), []).append(path)
        return [(olds[k][0], news[k][0]) for k in olds if len(olds[k]) == 1 and len(news.get(k, ())) == 1]

    @classmethod
    def _entry_differences(cls, path: str, a: Mapping[str, Any], b: Mapping[str, Any], tolerance: float) -> List[CensusDifference]:
        out = []
        if a.get("type") != b.get("type"):
            out.append(CensusDifference("retyped", path, f"{a.get('type')} -> {b.get('type')}"))
        for field, kind in zip(cls.SETS, ("attribute", "link", "keyed", "driven")):
            then, now = set(a.get(field) or ()), set(b.get(field) or ())
            out += [CensusDifference(kind, path, f"-{v}") for v in sorted(then - now)]
            out += [CensusDifference(kind, path, f"+{v}") for v in sorted(now - then)]
        then, now = a.get("channels") or {}, b.get("channels") or {}
        for channel in sorted(set(then) | set(now)):
            turn = cls._same_turn(channel, then, now, tolerance) if channel in cls.TURNS else None
            if not (cls.same(then.get(channel), now.get(channel), tolerance) if turn is None else turn):
                out.append(CensusDifference("channel", path, f"{channel}: {cls._said(then.get(channel))} -> {cls._said(now.get(channel))}"))
        return out

    @classmethod
    def same(cls, a: Any, b: Any, tolerance: Optional[float] = None) -> bool:
        """Whether two values are one, numbers within *tolerance* (:attr:`TOLERANCE`)."""
        tolerance = cls.TOLERANCE if tolerance is None else tolerance
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
            return abs(a - b) <= tolerance
        if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            return len(a) == len(b) and all(cls.same(x, y, tolerance) for x, y in zip(a, b))
        return a == b

    @classmethod
    def _same_turn(cls, channel: str, then: Mapping[str, Any], now: Mapping[str, Any], tolerance: float) -> Optional[bool]:
        """Whether *channel* turns alike in both (each by its own order), within
        *tolerance* (an angle); ``None`` where either holds no turn."""
        a, b = cls._turn(channel, then), cls._turn(channel, now)
        if a is None or b is None:
            return None
        limit = tolerance * (math.pi / 180.0 if cls.DEGREES else 1.0)
        return all(abs(x - y) <= limit for row_a, row_b in zip(a, b) for x, y in zip(row_a, row_b))

    @classmethod
    def _turn(cls, channel: str, channels: Mapping[str, Any]) -> Optional[List[List[float]]]:
        """*channel*'s turn as a 3x3 matrix: its first axis turns first."""
        angles = channels.get(channel)
        if not isinstance(angles, (list, tuple)) or len(angles) != 3:
            return None
        order_channel = cls.TURNS[channel]
        order = channels.get(order_channel, 0) if order_channel else "xyz"
        if isinstance(order, int) and not isinstance(order, bool):
            order = cls.TURN_ORDERS[order] if 0 <= order < len(cls.TURN_ORDERS) else None
        if not isinstance(order, str) or sorted(order.lower()) != ["x", "y", "z"]:
            return None
        degrees = [float(v) if cls.DEGREES else math.degrees(float(v)) for v in angles]
        return Quaternion.to_matrix(Quaternion.from_euler(order.lower(), degrees))

    @classmethod
    def _said(cls, value: Any) -> str:
        if value is None:
            return "(none)"
        if isinstance(value, float):
            return f"{value:g}"
        if isinstance(value, (list, tuple)):
            return "(" + ", ".join(cls._said(v) for v in value) + ")"
        return str(value)

    # ----------------------------------------------------------------- report
    @classmethod
    def report(cls, differences: Iterable[CensusDifference]) -> str:
        """*differences* in words, a line each, by kind; ``"intact"`` where none."""
        lines = [f"{d.kind}: {d.node}" + (f" ({d.detail})" if d.detail else "") for d in differences]
        return "\n".join(lines) if lines else "intact"

    @classmethod
    def tally(cls, differences: Iterable[CensusDifference]) -> Dict[str, int]:
        """``{kind: how many}`` of *differences*."""
        out: Dict[str, int] = {}
        for d in differences:
            out[d.kind] = out.get(d.kind, 0) + 1
        return out

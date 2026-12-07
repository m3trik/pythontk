# !/usr/bin/python
# coding=utf-8
"""The hand-off manifest's ``lights`` section (:attr:`HandoffManifest.LIGHTS
<pythontk.HandoffManifest.LIGHTS>`), from manifest version 5.

One entry per light the sending host's read adapter states:

- ``path``: the light's node in the carrier, root to node, each name spelled
  as the route's exporter writes it (a list, so no separator is ever read
  into a name). Keyed by path, two lights sharing a leaf name under
  different parents stay apart.
- ``light``: its :class:`~pythontk.LightStatement`, in UsdLux's terms and
  meters. The receiving host's build adapter makes the node this light,
  whatever the importer made of it.
- ``hidden``: ``True`` only, for a light that contributes nothing (hidden,
  or at intensity 0): the caller decides (a bake skips it, a scene transfer
  carries it).
- ``aim``, ``right``, ``axis_up``: only on a route whose carrier loses the
  node's rotation (the FBX route: the exporter reconciles a light's axis,
  measured): the light's -Z and local X in the sender's world axes, each
  three finite numbers, and which of them is up, ``"Y"`` or ``"Z"``.
- ``samples``: only for an input the host animates, ``{key: [[time, value],
  ...]}`` in the statement's units; a writer converts each sample as it
  converts the key's value.

Both hosts' bridges write and read this section through this class alone, so
the entry is declared once. Placement is the carrier node's; a light's world
setting (a sky dome) is the ``world`` section's.
"""

import math
from typing import Any, Dict, Hashable, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from pythontk.core_utils.engines.lighting.light_statement import LightStatement

__all__ = ["LightTransfer", "LightMatch"]


class LightMatch(NamedTuple):
    """Each statement met with its arrived node (:meth:`LightTransfer.match`)."""

    #: ``(node, entry)`` in the section's order.
    pairs: List[Tuple[Any, Dict[str, Any]]]
    #: What met nothing, by name: a statement whose node did not arrive, a
    #: light node no statement names, a path two nodes arrived on, and a
    #: path two entries name.
    notices: List[str]


class LightTransfer(object):
    """The ``lights`` section's entries: written by the sending host, read by the receiving one."""

    PATH = "path"
    LIGHT = "light"
    HIDDEN = "hidden"
    AIM = "aim"
    RIGHT = "right"
    AXIS_UP = "axis_up"
    SAMPLES = "samples"
    #: The up axes an entry's ``axis_up`` names.
    AXES_UP = ("Y", "Z")

    @staticmethod
    def spelled(path: Iterable[str]) -> str:
        """*path* as one name for a notice: its names joined by ``|``."""
        return "|".join(str(name) for name in path)

    @classmethod
    def _placement_problems(cls, entry: Mapping[str, Any]) -> List[str]:
        """What is wrong with *entry*'s placement aids, each as a phrase: an
        ``aim`` or ``right`` that is not three finite numbers, an ``axis_up``
        that is not one of :attr:`AXES_UP`. Empty where each is absent or right."""
        problems = []
        for key in (cls.AIM, cls.RIGHT):
            if key not in entry:
                continue
            value = entry[key]
            if not (
                isinstance(value, (list, tuple))
                and len(value) == 3
                and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for v in value
                )
            ):
                problems.append(f"its {key} {value!r} is not three finite numbers")
        if cls.AXIS_UP in entry and entry[cls.AXIS_UP] not in cls.AXES_UP:
            problems.append(
                f"its {cls.AXIS_UP} {entry[cls.AXIS_UP]!r} is not "
                + " or ".join(repr(a) for a in cls.AXES_UP)
            )
        return problems

    @classmethod
    def entry(
        cls,
        path: Sequence[str],
        light: Mapping[str, Any],
        *,
        hidden: bool = False,
        aim: Optional[Sequence[float]] = None,
        right: Optional[Sequence[float]] = None,
        axis_up: Optional[str] = None,
        samples: Optional[Mapping[str, Sequence[Sequence[Any]]]] = None,
    ) -> Dict[str, Any]:
        """One light's entry.

        Parameters:
            path: The node's path in the carrier, root to node, as the route's exporter spells it.
            light: Its statement (:class:`~pythontk.LightStatement`).
            hidden: It contributes nothing.
            aim, right, axis_up: Where the carrier loses the node's rotation (module docstring).
            samples: An animated input's ``[time, value]`` pairs by key, in the statement's units.

        Raises:
            ValueError: The path is empty, the statement does not validate, or
                a placement aid is not what the reader reads
                (:meth:`_placement_problems`), each named by its path.
        """
        names = [str(name) for name in path]
        if not names:
            raise ValueError("A light's entry needs its node's path.")
        checked = LightStatement.validate(dict(light))
        if not checked.ok:
            raise ValueError(
                f"The light {cls.spelled(names)} is no light statement: " + "; ".join(checked.errors)
            )
        out: Dict[str, Any] = {cls.PATH: names, cls.LIGHT: dict(light)}
        if hidden:
            out[cls.HIDDEN] = True
        for key, value in ((cls.AIM, aim), (cls.RIGHT, right)):
            if value is not None:
                try:  # a host's vector type, or numbers of any width
                    out[key] = [float(v) for v in value]
                except (TypeError, ValueError):
                    out[key] = value  # named below
        if axis_up is not None:
            out[cls.AXIS_UP] = axis_up
        problems = cls._placement_problems(out)
        if problems:
            raise ValueError(f"The light {cls.spelled(names)}: " + "; ".join(problems) + ".")
        if samples:
            out[cls.SAMPLES] = {
                str(key): [
                    [float(time), list(value) if isinstance(value, (list, tuple)) else value]
                    for time, value in pairs
                ]
                for key, pairs in samples.items()
            }
        return out

    @classmethod
    def read(cls, source: Any) -> Tuple[List[Dict[str, Any]], List[str]]:
        """The entries of *source* (a manifest, or the section itself) that hold a
        path, a valid statement and placement aids the reader reads
        (:meth:`_placement_problems`), and a notice naming each one that does not.

        Returns:
            tuple: ``(entries, notices)``.
        """
        if source is None:
            return [], []
        section = source.get("lights") if isinstance(source, Mapping) else source
        entries: List[Dict[str, Any]] = []
        notices: List[str] = []
        for index, raw in enumerate(section or ()):
            if not isinstance(raw, Mapping):
                notices.append(f"Light entry {index} is not an object; it was not built.")
                continue
            path = raw.get(cls.PATH)
            if not isinstance(path, (list, tuple)) or not path:
                notices.append(f"Light entry {index} names no node; it was not built.")
                continue
            light = raw.get(cls.LIGHT)
            checked = LightStatement.validate(dict(light) if isinstance(light, Mapping) else light)
            if not checked.ok:
                notices.append(
                    f"The light {cls.spelled(path)} is no light statement ("
                    + "; ".join(checked.errors)
                    + "); it was not built."
                )
                continue
            problems = cls._placement_problems(raw)
            if problems:
                notices.append(
                    f"The light {cls.spelled(path)}: " + "; ".join(problems) + "; it was not built."
                )
                continue
            entries.append(dict(raw))
        return entries, notices

    @classmethod
    def distinct(
        cls, entries: Sequence[Mapping[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        """The entries whose path no other entry names, and a notice for each
        path several name: none of those is built or written (the node built
        twice otherwise, the second over the first). Every reader of the
        section uses it: :meth:`match`, and the USD light pass.

        Returns:
            tuple: ``(entries, notices)``, the entries in their order.
        """
        named: Dict[Tuple[str, ...], int] = {}
        for entry in entries:
            named[cls._key(entry)] = named.get(cls._key(entry), 0) + 1
        notices = [
            f"{count} light entries name {cls.spelled(path)}; "
            f"{'neither' if count == 2 else 'none'} was built."
            for path, count in named.items()
            if count > 1
        ]
        return [dict(e) for e in entries if named[cls._key(e)] == 1], notices

    @classmethod
    def _key(cls, entry: Mapping[str, Any]) -> Tuple[str, ...]:
        """*entry*'s path, as a key."""
        return tuple(str(name) for name in entry[cls.PATH])

    @classmethod
    def match(
        cls,
        entries: Sequence[Mapping[str, Any]],
        arrived: Mapping[Any, Sequence[str]],
        lights: Iterable[Hashable] = (),
    ) -> LightMatch:
        """Meet each entry with the node that arrived on its path.

        Parameters:
            entries: The section's entries (:meth:`read`).
            arrived: ``{node: path}``: each node that arrived, by its path as the
                receiving host reads it (spelled as the entries are: a host
                that renames a duplicate on import gives the name before it).
            lights: The arrived nodes the importer made lights: one no entry
                names is reported.

        Returns:
            LightMatch: the pairs, and a notice for each statement without its
            node, each light node without a statement, each path two nodes
            arrived on and each path two entries name (none of which is built,
            the node built twice otherwise, the second over the first).
        """
        by_path: Dict[Tuple[str, ...], List[Any]] = {}
        for node, path in arrived.items():
            by_path.setdefault(tuple(str(name) for name in path), []).append(node)
        once, notices = cls.distinct(entries)
        pairs: List[Tuple[Any, Dict[str, Any]]] = []
        met = set()
        kept = {cls._key(entry) for entry in once}
        for entry in entries:
            if cls._key(entry) not in kept:
                met.update(by_path.get(cls._key(entry), []))  # stated, though twice: not unstated
        for entry in once:
            path = cls._key(entry)
            nodes = by_path.get(path, [])
            if not nodes:
                notices.append(f"The light {cls.spelled(path)} did not arrive; it was not built.")
            elif len(nodes) > 1:
                notices.append(
                    f"{len(nodes)} nodes arrived as {cls.spelled(path)}; its light was built on neither."
                )
                met.update(nodes)
            else:
                pairs.append((nodes[0], dict(entry)))
                met.add(nodes[0])
        for node in lights:
            if node not in met:
                notices.append(f"The light {node} arrived with no statement; it was left as imported.")
        return LightMatch(pairs, notices)

# !/usr/bin/python
# coding=utf-8
"""What each record a builder makes changed of a file, so one can be taken back while others stay.

A rig is made record by record, and one that does not play as its source did is taken back.
The file is text held as nodes, so there is one kind of change: a node, and what it was before
(nothing, where it was made). The scene tells of each before it happens (``MaText.touch``), so
no builder says what it changed, or how that is undone, and none can forget to.
"""
import contextlib
import itertools
import re
from typing import TYPE_CHECKING, Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

if TYPE_CHECKING:
    from pythontk.file_utils.ma_file.ma_text import MaNode, MaText

#: A node as it was: what is stated of it, what it hangs under, the wires into it. ``None``: not there.
State = Optional[Dict[str, Any]]


class _Step:
    """One run of changes one record made of one node: as it *was* before them."""

    __slots__ = ("who", "node", "was", "at")

    def __init__(self, who: str, node: "MaNode", was: State, at: int):
        self.who, self.node, self.was, self.at = who, node, was, at


class MaHistory:
    """The changes made of a scene (``MaText.history``), each by who made it, the oldest first.

    Example:
        >>> with scene.history.of("rec_001"):
        ...     scene.put(node, "tx", 5.0)
        >>> scene.history.take_back("rec_001")  # what could not be put back
        []
    """

    #: What of a node is held whole, and what of it by its keys.
    WHOLE, KEYED = ("name", "type", "locked"), ("values", "added", "flags", "sizes", "bulk")
    #: What two statements that set one thing begin with alike (``MaText.put``).
    SETS = re.compile(r'\s*setAttr\b[^"]*"[^"]*"(?: -type "[^"]*")?')

    def __init__(self, scene: "MaText"):
        self.scene = scene
        self.clear()

    def clear(self) -> None:
        """Forget what was changed, and hear of nothing until :attr:`who` is said."""
        #: Who changes the scene now: a record's id, ``""`` for what no record takes with it,
        #: ``None`` where nobody is to ask.
        self.who: Optional[str] = None
        #: Every step, the oldest first: by who made it, and by the node it was made of.
        self._of: Dict[Optional[str], List[_Step]] = {}
        self._on: Dict[int, List[_Step]] = {}
        self._last: Dict[int, _Step] = {}  # the last step of each node, which goes on while one record does
        self._holds: Dict[Optional[str], Dict[str, int]] = {}  # {who: {a part made once that it reads: when}}
        self._holders: Dict[str, Set[Optional[str]]] = {}  # {such a part: who hold it}
        self._when = itertools.count()

    def close(self) -> None:
        """Nothing is to be taken back any more; what each :meth:`made` is still told."""
        self.who = None
        for held in (self._of, self._on):
            held.update({key: [step for step in steps if step.was is None] for key, steps in held.items()})
        self._last.clear()

    @contextlib.contextmanager
    def of(self, who: Optional[str]) -> Iterator[None]:
        """What is changed meanwhile is of *who*."""
        was, self.who = self.who, who
        try:
            yield
        finally:
            self.who = was

    def touch(self, node: "MaNode") -> None:
        """Hold *node* as it stands, which :attr:`who` is to change."""
        last = self._last.get(node.id)
        if last is None or last.who != self.who:
            self._last[node.id] = step = _Step(self.who, node, self._state(node), next(self._when))
            self._of.setdefault(self.who, []).append(step)
            self._on.setdefault(node.id, []).append(step)

    # ------------------------------------------------------------------ parts records share
    def hold(self, part: str) -> None:
        """Have :attr:`who` hold *part*, what was changed as :meth:`of` it: it stays while one
        that holds it does."""
        self._holds.setdefault(self.who, {}).setdefault(part, next(self._when))
        self._holders.setdefault(part, set()).add(self.who)

    def _let_go(self, who: Optional[str], part: str) -> None:
        del self._holds[who][part]
        self._holders[part].remove(who)

    def is_held(self, part: str) -> bool:
        return bool(self._holders.get(part))

    def _held(self, who: Optional[str]) -> List[str]:
        return list(self._holds.get(who, ()))

    def _all_of(self, who: str) -> List[_Step]:
        """The steps of *who*, and of the parts it holds."""
        whose, going = set(), [who]
        while going:
            whose.add(going[-1])
            going += [part for part in self._held(going.pop()) if part not in whose]
        return self._in_turn(whose)

    def _in_turn(self, whose: Iterable[Optional[str]]) -> List[_Step]:
        """The steps of each of *whose*, the oldest first."""
        return sorted((step for one in whose for step in self._of.get(one, ())), key=lambda step: step.at)

    def made(self, who: str) -> List["MaNode"]:
        """The nodes made for *who* that are in the scene, as it came to them: a part it holds
        where it took hold of it."""
        out, met, going = {}, set(), [(0, who)]
        while going:
            _at, one = going.pop()
            if isinstance(one, _Step):
                out.setdefault(one.node.id, one.node)
            elif one not in met:
                met.add(one)
                own = [(step.at, step) for step in self._of.get(one, ()) if step.was is None and step.node.id in self.scene.nodes]
                going += sorted(own + [(at, part) for part, at in self._holds.get(one, {}).items()], key=lambda said: -said[0])
        return list(out.values())

    def changed(self, who: str) -> Set[int]:
        """The ids of the nodes *who* made or changed, and the parts it holds did."""
        return {step.node.id for step in self._all_of(who)}

    # ------------------------------------------------------------------ taken back
    def mark(self) -> int:
        """Where the history stands, for :meth:`back`."""
        self._last.clear()
        return next(self._when)

    def back(self, mark: int) -> List[str]:
        """Take back all that was changed since *mark*. What could not be put back, by name."""
        for who, part in [(who, part) for who, parts in self._holds.items() for part, at in parts.items() if at > mark]:
            self._let_go(who, part)
        return self._undo([step for step in self._in_turn(self._of) if step.at > mark])

    def take_back(self, who: str) -> List[str]:
        """Take back what *who* changed, and each part none but it held; what others changed
        since stays. What could not be put back, by name."""
        whose, going = {who}, [who]
        while going:
            at = going.pop()
            parts = self._held(at)
            for part in parts:
                self._let_go(at, part)
            free = [part for part in parts if part not in whose and not self.is_held(part)]
            whose.update(free)
            going += free
        return self._undo(self._in_turn(whose))

    def freed(self, who: str) -> Set[int]:
        """The curves of keys *who* took out of a channel."""
        out: Set[int] = set()
        for run in [self._on[uid] for uid in {step.node.id for step in self._of.get(who, ())}]:
            for step, later in zip(run, [*run[1:], None]):
                if step.who == who and step.was is not None:
                    after = (later.was or {}).get("wires", {}) if later else self.scene.wires_into(step.node)
                    out.update(source[0] for place, (_wire, source, _target) in step.was["wires"].items() if place not in after)
        return {uid for uid in out if uid in self.scene.nodes and self.scene.nodes[uid].type.startswith("animCurve")}

    def _undo(self, steps: List[_Step]) -> List[str]:
        """Have each node be as it would with *steps* never taken."""
        nodes = {step.node.id: step.node for step in steps}
        stands = {uid: self._state(node) for uid, node in nodes.items()}
        for step in reversed(steps):
            uid, run = step.node.id, self._on[step.node.id]
            since = run[run.index(step) + 1 :]
            made = since[0].was if since else stands[uid]
            for later in since:
                later.was = self._without(step.was, made, later.was)
            stands[uid] = self._without(step.was, made, stands[uid])
            run.remove(step)
            self._of[step.who].remove(step)
        self._last.clear()
        with self.of(None):
            return self._put([(node, stands[uid]) for uid, node in nodes.items()])

    def _put(self, stands: List[Tuple["MaNode", State]]) -> List[str]:
        """Have each node be as it is given; the name of each that could not be, and why."""
        scene, missed, wires = self.scene, [], {}
        for node, state in stands:
            try:
                if state is None:
                    scene.drop(node.id)
                    continue
                scene.restore(node, state["parents"])
                if node.name != state["name"]:
                    scene.rename(node, state["name"])
                for part in self.WHOLE[1:]:
                    setattr(node, part, state[part])
                node.text = list(state["text"])
                for part in self.KEYED:
                    setattr(node, part, self._copied(state[part]))
                scene.cut([place for place in scene.wires_into(node) if place not in state["wires"]])
                wires.update(state["wires"])
            except Exception as error:  # noqa: BLE001 -- the rest is still to be put back
                missed.append(f"{node.name}: {type(error).__name__}: {error}")
        for wire in scene.rejoin(wires):
            node = scene.nodes.get(wire.target[-1])
            missed.append(f"{node.name if node else wire.target[-1]}.{wire.into}: what fed it is gone")
        return missed

    # ------------------------------------------------------------------ a node as it was
    @staticmethod
    def _copied(held: Dict[str, Any]) -> Dict[str, Any]:
        return {key: value.copy() if isinstance(value, (dict, list)) else value for key, value in held.items()}

    def _state(self, node: "MaNode") -> State:
        if self.scene.nodes.get(node.id) is not node:
            return None
        return {
            **{part: getattr(node, part) for part in self.WHOLE},
            "parents": tuple(node.parents),
            "text": list(node.text),
            **{part: self._copied(getattr(node, part)) for part in self.KEYED},
            "wires": self.scene.wires_into(node),
        }

    @classmethod
    def _without(cls, was: State, made: State, now: State) -> State:
        """What is *now* had the step from *was* to *made* never been taken: what was changed
        since stays as it is, the rest is as it was."""
        if was is None or now == made:
            return was
        if now is None or made is None:
            return now
        out = {}
        for part, held in now.items():
            if held == made[part]:
                out[part] = was[part]
            elif part == "text":
                out[part] = [piece for said in cls._since(*(cls._said(state[part]) for state in (was, made, now))).values() for piece in said]
            else:
                out[part] = cls._since(was[part], made[part], held) if isinstance(held, dict) else held
        return out

    @staticmethod
    def _since(was: Dict[Any, Any], made: Dict[Any, Any], now: Dict[Any, Any]) -> Dict[Any, Any]:
        own = {key for key in {*made, *now} if now.get(key) != made.get(key)}
        return {key: held[key] for key in {**was, **now} for held in ((now if key in own else was),) if key in held}

    @classmethod
    def _said(cls, text: Iterable[str]) -> Dict[str, List[str]]:
        """*text*, the pieces of each statement, by what it sets."""
        out: Dict[str, List[str]] = {}
        whole: List[str] = []
        for piece in text:
            whole.append(piece)
            if piece.rstrip().endswith(";"):
                sets = cls.SETS.match(whole[0])
                out.setdefault(sets.group() if sets else "".join(whole), []).extend(whole)
                whole = []
        if whole:  # the file's last statement may be left open
            out["".join(whole)] = whole
        return out

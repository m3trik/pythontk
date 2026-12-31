# !/usr/bin/python
# coding=utf-8
"""The numbers something plays, or sets, on the modeling steps of a mesh, or of a curve (:class:`MaPlayedSteps`)."""

import copy
import re
from functools import cached_property
from typing import Any, Callable, Dict, Iterator, List, Mapping, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from pythontk.core_utils.containment import Containment
from pythontk.file_utils.ma_file.ma_parts import MaParts
from pythontk.file_utils.ma_file.ma_scene import MaTextScene
from pythontk.file_utils.ma_file.ma_shapes import MaCurveShape, MaMesh
from pythontk.file_utils.ma_file.ma_still import MaStill
from pythontk.file_utils.ma_file.ma_text import MaNode, MaText

End = Tuple[MaNode, str]


class PlayedNumber(NamedTuple):
    """A number of a modeling step that goes in a straight line into where the points stand."""

    end: End
    rests: float  # what it is as the shape rests
    reach: float  # how much further it is with its shape whole
    moves: Any  # where that takes each point, a row of each
    ends: Optional[Tuple[float, float]] = None  # of one of a step nothing but a hand moves: from where to where it goes on so
    tried: Tuple[Any, ...] = ()  # what it was tried at, by itself


class _Tries:
    """The mesh, or the curve, *shape* as its history makes it with numbers of its steps as said, each time
    once; a curve as a mesh of no faces.

    What stands under each step one of *ends* is of is worked out once for all that agree on what is under it."""

    #: How near two numbers of it are the same, of its size: what rounding leaves.
    NEAR = 1e-9
    #: What of a mesh a step lays, as a sentence calls it; ``"points"`` is all of it.
    LAID = {"uv_sets": "UVs", "color_sets": "colors"}
    #: How many meshes are held of what stands under such a step.
    HELD = 4

    def __init__(self, text: MaText, values: Any, shape: MaNode, ends: Sequence[End]):
        self.text, self.values, self.shape, self.ends = text, values, shape, list(ends)
        self.now = {end: values.get(*end) for end in ends}
        self._held: Dict[Any, Tuple[Optional[Any], List[str]]] = {}
        self._under: Dict[Tuple[int, str], MaMesh] = {}
        self.rest = self._made(self.now)
        #: Where the points of the mesh rest, as they come to what bends it first, then after all of it.
        self.rows = self._stands(self.rest)
        self.near = self.NEAR * max(float(np.abs(self.rows).max(initial=0.0)), 1.0)

    @cached_property
    def _stages(self) -> List[Tuple[MaNode, List[End]]]:
        """``(what stands right under a step the numbers are of, the numbers of that and of what is under it)``,
        the nearest to what makes the mesh first, as far as nothing bends it by then; none of a curve, which
        is soon made whole."""
        played, under, out = {step.id for step, _plug in self.ends}, set(), []
        steps = [step for step, _into in reversed(MaMesh.steps(self.values, self.shape))] if self.shape.type == "mesh" else []
        for step, past in zip(steps, steps[1:]):
            under.add(step.id)
            if past.id in played and step.type != "mesh":
                if MaMesh.deformers(self.values, step):
                    break
                out.append((step, [end for end in self.ends if end[0].id in under]))
        return out

    def _given(self, numbers: Mapping[End, Any], stages: Sequence[Tuple[MaNode, List[End]]]) -> Optional[Tuple[MaNode, MaMesh]]:
        """The last of *stages* and the mesh that is at *numbers*, worked out from the one before it."""
        if not stages:
            return None
        step, ends = stages[-1]
        key = step.id, str([numbers[end] for end in ends])
        if key not in self._under:
            mesh = MaMesh.of(self.values, step, self._given(numbers, stages[:-1]))
            if len(self._under) >= self.HELD * len(self._stages):
                del self._under[next(iter(self._under))]
            self._under[key] = mesh or MaMesh()
        return step, self._under[key]

    def _made(self, numbers: Mapping[End, Any]) -> MaMesh:
        pose: Dict[int, Dict[str, Any]] = {}
        for (step, plug), value in numbers.items():
            pose.setdefault(step.id, {})[plug] = value
        for uid, held in pose.items():  # of three one wire gives, by the name of the three too
            step = self.text.nodes[uid]
            for whole in [plug for plug in step.sources if self.values.parts(step, plug)]:
                held[whole] = tuple(held.get(part, self.values.get(step, part)) for part in self.values.parts(step, whole))
        with self.values.standing(pose):
            if self.shape.type != "mesh":
                return MaCurveShape.stands(self.values, self.shape)
            return MaMesh.of(self.values, self.shape, self._given(numbers, self._stages)) or MaMesh()

    @staticmethod
    def _stands(mesh: MaMesh) -> Any:
        points = [mesh.points] if mesh.first is None or not mesh.deforms else [mesh.first, mesh.points]
        return np.array([point[:3] for held in points for point in held], "f8").reshape(-1, 3)

    def at(self, numbers: Mapping[End, Any]) -> Tuple[Optional[Any], List[str]]:
        """``(where the points stand with *numbers* as said and the others as now, what else tells the mesh
        from the one at rest)``; ``(None, ["points"])`` where that has other points, or faces, or another
        step of it is not worked out."""
        said = {**self.now, **numbers}
        key = str(list(said.values()))
        if said == self.now:
            return self.rows, []
        if key not in self._held:
            mesh = self._made(said)
            changes = self._changes(mesh)
            self._held[key] = (None if "points" in changes else self._stands(mesh)), changes
        return self._held[key]

    def _changes(self, mesh: MaMesh) -> List[str]:
        rest = self.rest
        if len(mesh.points) != len(rest.points) or mesh.behind != rest.behind or mesh.faces != rest.faces:
            return ["points"]
        out = [what for what, _kind, _set in set(mesh.unlaid) ^ set(rest.unlaid)]
        out += [] if [edge[2] for edge in mesh.edges] == [edge[2] for edge in rest.edges] else ["hard edges"]
        for held, word in self.LAID.items():
            ours, theirs = getattr(mesh, held), getattr(rest, held)
            same = [(name, loops) for name, _points, loops in ours] == [(name, loops) for name, _points, loops in theirs]
            rows = zip((points for _name, points, _loops in ours), (points for _name, points, _loops in theirs)) if same else ()
            if not same or not all(a is b or len(a) == len(b) and np.allclose(a, b, rtol=0.0, atol=self.NEAR) for a, b in rows):
                out.append(word)
        return list(dict.fromkeys(out))


class MaPlayedSteps:
    """What moves a mesh by a number of its history (the height of the plane it was made as, how far a
    step moves some of its points), as another app has it, which keeps no history: a blend shape.

    The mesh rests as its steps leave it at the numbers they have now, and a target a number takes it on
    from there, its weight how far that number has gone: by the curve that keys it, or by what drives it.
    That is Maya's own result wherever each point goes in a straight line with the number, and what
    several do together is the sum of what each does. Which those are is no list: how far each takes the
    mesh is worked out at one value of it, and the shapes so made are held against the history itself, all
    the numbers at once, over what the scene plays (:meth:`_kept`). So a law a step has in one stretch
    alone, a step that leaves its law, and a number that moves the mesh only beside another are one case.

    It is written into the text before anything else is read (:meth:`fold`), so whatever deforms the mesh,
    or rides it, and the way home have a blend shape like any other. The step itself is not kept beside
    it: neither file holds a record of the other's history, and a shape someone then changed there would
    have two owners.

    A number that does more (a count of faces, an angle the points turn by) holds still at what it is
    now, for the mesh does so there, and what rides that stays on it. :attr:`stood` tells of it. So does
    a number of a step a mesh goes on from which is another a person sees, whose own it is.

    So it is of a curve, whose own points are such numbers too, with a history or none: keyed one by one, or
    wired to where a control stands, as the line from a knee to its pole. What of one the other app has no
    shape for stands still, and is told of (:meth:`_lands`).

    Example:
        >>> steps = MaPlayedSteps(MaTextScene(text))
        >>> steps.fold()
        >>> steps.stood   # {12: {"points": ["polySphere1.subdivisionsAxis"]}}
    """

    #: The most numbers one mesh may have as shapes of it: each holds every point there.
    MOST = 300
    #: The most places a mesh is held against its history at, of all its numbers take it through; how near one
    #: of these another counts as held by it, of all each of them goes through, where a key is and between.
    PLACES, KEYED, BETWEEN = 12, 0.01, 0.26
    #: How far from where it stands a number a hand may move is followed at least: ten times this, as far as
    #: another app lets a shape's value go.
    HAND = 100.0
    #: The same of a point's own number, which goes straight wherever it is: a hundred meters, and no farther, for Maya's
    #: blend shape stays as it is until a value has moved by 1e-5: here a hundredth of a centimeter.
    FAR = 1000.0
    #: The shapes such numbers move, and what holds how far a hand moved each point: ``MaMesh.MOVES``, a curve's own too.
    TYPES = ("mesh", "nurbsCurve", "bezierCurve")
    MOVES = {**MaMesh.MOVES, **dict.fromkeys(TYPES[1:], ("controlPoints",))}
    #: What Maya's table calls the matrix of a modeling step.
    MATRIX = "t:Matrix"
    #: What of a step moves nothing: what a manipulator shows of it, what a set calls its part of the mesh.
    IDLE = ("manipMatrix", "groupId")

    def __init__(self, scene: MaTextScene, faults: Optional[Containment] = None):
        self.faults = faults or Containment(strict=True)
        self.scene, self.text, self.values = scene, scene.scene, scene.values
        #: ``{a mesh's id: {what of it stands still: the numbers that would move that}}``: ``"points"`` is all
        #: of it, ``"other moves"`` those beside what it goes on doing.
        self.stood: Dict[int, Dict[str, List[str]]] = {}
        #: ``{a mesh's id: {a number of its history a hand may move: from where to where the mesh goes with it}}``.
        self.follows: Dict[int, Dict[str, Tuple[float, float]]] = {}
        self._asked: Dict[int, Tuple[MaNode, List[End]]] = {}  # each mesh, and the numbers of its steps

    def fold(self) -> None:
        """Make each such number a target's weight, or hold it still."""
        plans, held, after, bare = [], {}, {}, []
        shapes = {node.id: node for node in self.text.nodes.values() if node.type in self.TYPES and node.parents and not self.values.get(node, "intermediateObject")}
        for shape in shapes.values():
            steps = MaMesh.steps(self.values, shape)
            own = next((at for at, (step, _fed) in enumerate(steps) if at and step.id in shapes), len(steps))
            after.update({shape.id: step.id for step, _fed in steps[own : own + 1]})
            ends = list(self._ends(steps[:own]))
            if ends:
                self._asked[shape.id] = shape, ends
                bare += [step for step, fed in steps[:own] if not fed and step.type in self.TYPES and step.type != "mesh" and any(end[0] is step for end in ends)]
        for shape, ends in self._asked.values():
            said = f"What plays the history of {shape.name} could not be worked out: it stands still"
            plan, still = self.faults.step(("played", shape.id), said, self._plan, shape, ends) or ({}, ends)
            plans.append((shape, plan))
            held.update({(end[0].id, end[1]): end for end in (*still, *(number.end for numbers in plan.values() for number in numbers))})
        stand = [(curve, MaCurveShape.of(self.values, curve)) for curve in bare]
        for shape, plan in plans:
            for place, numbers in plan.items():
                self._land(shape, place, numbers)
        for curve, stands in stand:  # one no history makes states where its points stand: it has no number beside that
            self._state(curve, stands)
            self.text.unwire([(curve, plug) for plug in curve.sources if plug.startswith(self.MOVES[curve.type])])
            held = {key: end for key, end in held.items() if key[0] != curve.id}
        if held or bare:
            MaStill(self.scene, self.faults).hold(held.values())
        for uid in after:
            at = uid
            while at in after and after[at] != uid:  # none comes back to itself
                at = after[at]
                for word, numbers in self.stood.get(at, {}).items():
                    self.stood.setdefault(uid, {}).setdefault(word, []).extend(numbers)

    # ------------------------------------------------------------------ what there is
    def _ends(self, steps: Sequence[Tuple[MaNode, str]]) -> Iterator[End]:
        """Each number of the modeling *steps* of a mesh (``MaMesh.steps``), or a curve, that something sets,
        and each matrix of one that something plays; of a shape among them, how far its points were moved,
        but the handles of a curve the other app puts itself (``MaCurveShape.follow``)."""
        for step, fed in steps:
            moved = tuple(f"{moves}[" for moves in self.MOVES[step.type]) if step.type in self.TYPES else ""
            follow = tuple(f"{moves}{at}]" for at in MaCurveShape.follow(self.values, step) for moves in moved) if moved and step.type != "mesh" else ()
            for plug in [plug for plug in step.sources if plug != fed and plug not in self.IDLE and plug.startswith(moved) and not plug.startswith(follow)]:
                for part in self.values.parts(step, plug) or (plug,):
                    kind, by = self._kind((step, part)), self.values.source(step, part)
                    if by is not None and (kind in self.values.NUMBERS or kind == self.MATRIX and self._moves(step, part, *by)):
                        yield step, part

    def _kind(self, end: End) -> str:
        return (self.text.row(end[0], MaText.leaf(end[1])) or ("", ""))[1]

    def _moves(self, step: MaNode, into: str, node: MaNode, plug: str) -> bool:
        """Whether what *node* gives as *plug* to *step* plays: where a shape stands, not what it is made
        of; and where the mesh itself stands, to a step that works in the world alone."""
        if into == "inputMatrix" and not self.values.get(step, "worldSpace") and self.values.source(step, "worldSpace") is None:
            return False
        placed = MaText.leaf(plug) in ("worldMatrix", "parentMatrix", "matrix", "worldInverseMatrix") and node.type == "mesh"
        return self.values.plays(self.text.nodes[node.parents[0]] if placed else node)

    @cached_property
    def _frames(self) -> List[float]:
        first, last = self.scene.span()
        return sorted({*np.arange(first, last + 1.0).tolist(), *(frame for keys in self._keys.values() for frame in keys)})

    @cached_property
    def _keys(self) -> Dict[End, List[float]]:
        """The frames something that plays each number, or matrix, is keyed at."""
        span = self.scene.span()
        return {end: self.values.stirs(self.values.source(*end)[0], *span)[1] for _shape, ends in self._asked.values() for end in ends}

    @cached_property
    def _walked(self) -> Dict[End, List[Any]]:
        """What each number, or matrix, that something plays but no curve of its own alone is at each frame."""
        out = {end: [] for _shape, ends in self._asked.values() for end in ends if self.values.keyed(*end) is None and self.values.plays(self.values.source(*end)[0])}
        was = self.values.frame
        for frame in self._frames if out else ():
            self.values.go(frame)
            for (step, plug), rows in out.items():
                rows.append(self.values.matrix(step, plug) if self._kind((step, plug)) == self.MATRIX else self.values.number(step, plug))
        self.values.go(was)
        return out

    def _course(self, end: End) -> Any:
        """What *end* is now, then at each frame, a row each: one row of one that nothing plays."""
        curve, now = self.values.keyed(*end), self.values.matrix(*end) if self._kind(end) == self.MATRIX else self.values.number(*end)
        rows = self.values.played(curve, self._frames) if curve is not None else self._walked.get(end, ())
        rows = np.array([now, *rows], "f8").reshape(len(rows) + 1, -1)
        return np.rint(rows) if self._kind(end) in self.values.COUNTED else rows

    # ------------------------------------------------------------------ how it goes
    def _plan(self, shape: MaNode, ends: Sequence[End]) -> Tuple[Dict[End, List[PlayedNumber]], List[End]]:
        """``({the plug that is to take on a shape of the mesh: the numbers of *ends* it stands for},
        the others that move anything of it)``, which is told of (:attr:`stood`)."""
        steps = [step for step, _fed in MaMesh.steps(self.values, shape)]
        tries, courses = _Tries(self.text, self.values, shape, ends), {end: self._course(end) for end in ends}
        places = {end: self._place(shape, tries.rest, end[0]) for end in ends}
        barred = {end for end in ends if not self._lands(shape, tries.rest, places[end][1])}
        apart = {end: self._of_a_point(end) for end in ends}
        whole = {end[0].id for end, at in apart.items() if at is None}  # the steps more than such a number sets
        numbers = {
            end: self._known(tries, end, courses[end], apart[end])
            for end in ends
            if end not in barred and end[0].id not in whole and (places[end][1] or all(step.type in self.TYPES for step in steps[: steps.index(end[0])]))
        }
        tried = {end: self._tried(tries, end, courses[end], places[end][1]) for end in ends if end not in numbers and end not in barred}
        stood = {"points": [*barred, *(end for end, number in tried.items() if number is None)]}
        going = sorted((end for end in tried if tried[end] is not None), key=lambda end: -float(np.abs(tried[end].moves).max(initial=0.0)))
        at = self._places({end: courses[end] for end in going}, {end: tried[end].ends for end in going if tried[end].ends})
        kept = self._kept(lambda of: all(self._straight(tries, [tried[end] for end in of], place) for place in at), going)
        stood["points"] += [end for end in going if end not in kept]
        for word in ("hard edges", *tries.LAID.values()):
            plain = [end for end in kept if not any(word in tries.at({end: value})[1] for value in tried[end].tried)]
            left = self._kept(lambda of: not any(word in tries.at({end: place[end] for end in of})[1] for place in at), plain)
            stood[word] = [end for end in kept if end not in left]
        numbers = {end: number for end, number in {**numbers, **{end: tried[end] for end in kept}}.items() if number.moves.any()}
        if len(numbers) > self.MOST:
            stood["points"], numbers = [*stood["points"], *numbers], {}
        plans: Dict[End, List[PlayedNumber]] = {}
        for end in (end for end in ends if end in numbers):
            plans.setdefault(places[end][0], []).append(numbers[end])
        if plans:
            stood = {"other moves" if word == "points" else word: held for word, held in stood.items()}
        moved = [end for end in ends if len(courses[end]) == 1 or self._kind(end) == self.MATRIX or self._reach(tries, end, courses[end])[1]]  # the others are keyed and still
        told = {word: [f"{end[0].name}.{end[1]}" for end in moved if end in held] for word, held in stood.items() if any(end in held for end in moved)}
        follows = {f"{end[0].name}.{end[1]}": number.ends for end, number in numbers.items() if number.ends}
        self.stood.update({shape.id: told} if told else {})
        self.follows.update({shape.id: follows} if follows else {})
        return plans, [end for end in ends if any(end in held for held in stood.values())]

    def _lands(self, shape: MaNode, rest: MaMesh, late: bool) -> bool:
        """Whether the other app can have such a shape of *shape* there: of a mesh, any; of a curve, where that is
        no strand of hair, and where nothing but other shapes bends it before (*late*)."""
        return shape.type == "mesh" or not self.values.get(shape, "aiRenderCurve") and not (late and any(step.type != "blendShape" for step in rest.deforms))

    @staticmethod
    def _place(shape: MaNode, rest: MaMesh, step: MaNode) -> Tuple[End, bool]:
        """``(the plug past the modeling *step* that what bends the mesh next takes that on, or its
        own; whether something bends it before the step)``."""
        way, late, past = list(reversed(rest.above)), False, bool(rest.above) and rest.above[-1][0] is step
        for _node, into, plug in way:
            if past and into in rest.deforms or into is shape:
                return (into, plug), late
            late, past = late or not past and into in rest.deforms, past or into is step
        return (shape, MaMesh.FED.get(shape.type, "inMesh")), late

    def _kept(self, goes: Callable[[Sequence[End]], bool], more: Sequence[End], sure: Sequence[End] = ()) -> List[End]:
        """Those of the numbers *more* that, with all of *sure*, still do as *goes* says: all, or what is left
        without each that breaks it beside those before it."""
        if goes([*sure, *more]):
            return [*sure, *more]
        if len(more) < 2:
            return list(sure)
        half = (len(more) + 1) // 2
        return self._kept(goes, more[half:], self._kept(goes, more[:half], sure))

    def _places(self, courses: Mapping[End, Any], ends: Mapping[End, Tuple[float, float]]) -> List[Dict[End, Any]]:
        """What the numbers of a mesh are together at some of the places the scene takes them through
        (*courses*, a row a frame), each key and between: each the farthest from those before it, until all
        are near one; of those a hand may move, at both of their *ends* too, beside what the others play."""
        if not courses:
            return []
        count, at, columns = max(map(len, courses.values())), 0, {}
        for end, rows in courses.items():
            columns[end] = slice(at, at + rows.shape[1])
            at += rows.shape[1]
        rows = np.hstack([rows if len(rows) == count else np.repeat(rows[:1], count, axis=0) for rows in courses.values()])
        far = [rows.copy() for _which in (0, 1)] if ends else []
        for which, held in enumerate(far):
            for end, reached in ends.items():
                held[:, columns[end]] = reached[which]
        rows = np.vstack([rows, *far])
        wide = np.ptp(rows, axis=0)
        shares = (rows - rows[0]) / np.where(wide > _Tries.NEAR * np.maximum(np.abs(rows).max(axis=0), 1.0), wide, np.inf)
        keys = {frame for end in courses for frame in self._keys[end]}
        close = np.array([self.KEYED if frame in keys else self.BETWEEN for frame in (None, *self._frames)][:count] * (len(rows) // count))
        left, out = np.abs(shares).max(axis=1, initial=0.0), []
        while len(out) < self.PLACES and (left > close).any():
            at = int((left / close).argmax())
            out.append({end: self._said(end, rows[at, column]) for end, column in columns.items()})
            left = np.minimum(left, np.abs(shares - shares[at]).max(axis=1))
        return out

    def _said(self, end: End, row: Any) -> Any:
        """What *end* holds where its course has *row*."""
        kind = self._kind(end)
        return row.tolist() if kind == self.MATRIX else int(row[0]) if kind in self.values.COUNTED else float(row[0])

    def _straight(self, tries: _Tries, numbers: Sequence[PlayedNumber], place: Mapping[End, Any]) -> bool:
        """Whether the shapes of *numbers*, each at what *place* says of it, are the mesh its history makes there."""
        rows, _changes = tries.at({number.end: place[number.end] for number in numbers})
        if rows is None:
            return False
        off = rows - tries.rows
        for number in numbers:
            if self._kind(number.end) != self.MATRIX:
                moves = number.moves * ((place[number.end] - number.rests) / number.reach)
                off = off - np.tile(moves, (len(rows) // max(len(moves), 1), 1))
        return float(np.abs(off).max(initial=0.0)) <= tries.NEAR * max(float(np.abs(rows).max(initial=0.0)), 1.0)

    def _of_a_point(self, end: End) -> Optional[Tuple[int, int]]:
        """``(the point, the axis)`` the number *end* takes that by, by itself; ``None`` of any other number."""
        step, plug = end
        moves = next((moves for moves in self.MOVES.get(step.type, ()) if plug.startswith(f"{moves}[")), "")
        at, _close, axis = plug[len(moves) + 1 :].partition("]") if moves else ("", "", "")
        return (int(at), self.values.parts(step, f"{moves}[{at}]").index(plug)) if at.isdigit() and axis else None

    def _known(self, tries: _Tries, end: End, course: Any, at: Tuple[int, int]) -> PlayedNumber:
        """The number *end* that takes the point, and along the axis, *at*, where nothing past its step works
        on that: how is known."""
        rows, goes = np.zeros((len(tries.rest.points), 3)), tries.rest.goes
        with_it = np.arange(len(rows)) if goes is None or end[0].type not in self.TYPES else goes  # of one that comes round
        if at[0] < len(rows) and with_it[at[0]] >= 0:
            rows[with_it == with_it[at[0]], at[1]] = self.values.number(end[0], "envelope", 1.0)
        now, away, reach = self._reach(tries, end, course)
        reach = reach if reach == away else max(reach, self.FAR)
        return PlayedNumber(end, now, reach, rows * reach)

    def _reach(self, tries: _Tries, end: End, course: Any) -> Tuple[float, float, float]:
        """``(what the number *end* is now, how far from there the scene takes it, how far on its shape is
        whole)``: where its own keys take it, on layers too; of one a hand moves, as it may what drives it, far more."""
        now = float(tries.now[end] or 0.0)
        away = float(course[np.abs(course - now).argmax()][0]) - now
        away = away if abs(away) > tries.NEAR * max(abs(now), 1.0) else 0.0
        if away and (self.values.keyed(*end) is not None or self.values.layers.of(*end)):
            return now, away, away
        return now, away, max(self.HAND, abs(now), abs(away), float(np.abs(tries.rows).max(initial=0.0)))

    def _tried(self, tries: _Tries, end: End, course: Any, late: bool) -> Optional[PlayedNumber]:
        """The number *end* by how far it takes each point a little on from now, the others as they are: far on
        it may be what it never is beside them. ``None`` where it makes another mesh there, or is a count, which
        no shape goes by. One of a step that works on a mesh as something has bent it moves it as a whole: how
        far depends on that."""
        kind, half = self._kind(end), len(tries.rows) - len(tries.rest.points)
        if kind == self.MATRIX:
            return PlayedNumber(end, 0.0, 1.0, np.zeros((len(tries.rest.points), 3)))
        now, away, reach = self._reach(tries, end, course)
        counted, close = kind in self.values.COUNTED, 0.01 * (abs(now) or 1.0)
        far = now + ((away or 1.0) if counted else 0.01 * away or close)
        rows = tries.at({end: self._said(end, [far])})[0]
        if rows is None:
            return None
        moves = (rows - tries.rows) * (reach / (far - now))
        still = float(np.abs(moves).max(initial=0.0)) <= tries.near
        moves = moves * (not still)
        if not still and (counted or late or half and float(np.abs(moves[:half] - moves[half:]).max()) > tries.near):
            return None
        number = PlayedNumber(end, now, reach, moves[half:], tried=(self._said(end, [far]),))
        if counted or len(course) > 1:
            return number._replace(ends=None if len(course) > 1 else (now, far))
        least, ends = min(MaMesh.least(*end), now), []
        for way in (-1.0, 1.0):
            whole = by = 10 * reach
            while by >= close and not self._straight(tries, [number], {end: max(now + way * by, least)}):
                by /= 10
            if by < close or still and by < whole:
                return None
            ends.append(max(now + way * by, least))
        return number._replace(ends=tuple(ends), tried=tuple(ends))

    # ------------------------------------------------------------------ as a blend shape
    def _land(self, shape: MaNode, place: End, numbers: Sequence[PlayedNumber]) -> None:
        """Put a blend shape of a target a number before *place*, each called by its number, a point's by whose it is too,
        with the namespace of that where two of them differ by it alone."""
        plugs = [MaText.leaf(number.end[1]) for number in numbers]
        owners = [number.end[0].name for number in numbers]
        owners = [name if len({held for held in owners if MaText.own_name(held) == MaText.own_name(name)}) > 1 else MaText.own_name(name) for name in owners]
        names = [plug if plugs.count(plug) == 1 and "[" not in number.end[1] else "_".join((owner, *re.findall(r"\w+", number.end[1]))) for plug, owner, number in zip(plugs, owners, numbers)]
        parts, rows, near = MaParts(self.text), [], _Tries.NEAR * max(float(np.abs(number.moves).max()) for number in numbers)
        for name, number in zip(names, numbers):
            at = np.flatnonzero(np.abs(number.moves).max(axis=1) > near)
            rows.append((name, at, number.moves[at] + 0.0, 0.0, None))
        blend, out = parts.targets(shape, self.values.source(*place) or self._stored(shape), "blendShape#", rows, rests=False)
        self.text.unwire([place])
        self.text.wire(blend, out, *place)
        for index, (name, number) in enumerate(zip(names, numbers)):
            curve = self.values.keyed(*number.end)
            if curve is None:
                if not self.values.layers.hand_on(number.end, (blend, f"weight[{index}]"), 1.0 / number.reach, -number.rests / number.reach):
                    self._drive(blend, f"weight[{index}]", number)
                continue
            share = self.values.key_curve(curve, self.values.fps).with_values_mapped(1.0 / number.reach, -number.rests / number.reach)
            played = self.text.make("animCurveTU", f"{blend.name}_{name}")
            parts.key(played, share)
            self.text.wire(played, "output", blend, f"weight[{index}]")

    def _drive(self, blend: MaNode, weight: str, number: PlayedNumber) -> None:
        """Have what sets *number* set the *weight* of *blend*: a share of it from where it rests."""
        source = self.values.source(*number.end)
        for node_type, by in (("multDoubleLinear", 1.0 / number.reach), ("addDoubleLinear", -number.rests / number.reach)):
            if by != (1.0 if node_type.startswith("mult") else 0.0):
                node = self.text.make(node_type, f"{node_type}#")
                self.values.store(node, "input2", by)
                self.text.wire(*source, node, "input1")
                source = node, "output"
        self.text.wire(*source, blend, weight)

    def _state(self, shape: MaNode, curve: MaCurveShape) -> None:
        """Have the curve *shape*, which no history makes, be *curve*."""
        by, held = self.values.scales(shape.units)["distance"], copy.copy(curve)
        held.points = [tuple(value / by for value in point) for point in curve.points]
        self.text.put(shape, "cc", *held.words(), kind="nurbsCurve")
        self.values.still.pop((shape.id, "curve"), None)

    def _stored(self, shape: MaNode) -> End:
        """What gives the mesh, or the curve, *shape*, which states its own points, before they are moved
        by hand: one beside it, as Maya itself keeps what it deforms."""
        held = self.text.make(shape.type, f"{shape.name}Orig", self.text.nodes[shape.parents[0]])
        if shape.type != "mesh":
            self._state(held, MaCurveShape.of(self.values, shape))
            self.text.say(held, 'setAttr ".io" yes')
            return held, MaParts.OWN[shape.type][0]
        (moved,) = MaMesh.MOVES["mesh"]
        says = re.compile(rf'\s*setAttr\b[^"]*"\.({moved}|{self.text.row(shape, moved)[0]})\b')
        held.text += [statement for statement in self.text.statements(shape.text) if not says.match(statement)]
        held.added.update(shape.added)
        for name in ("values", "bulk"):
            getattr(held, name).update({plug: value for plug, value in getattr(shape, name).items() if not plug.startswith(moved)})
        self.text.say(held, 'setAttr ".io" yes')
        return held, "outMesh"


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    pass

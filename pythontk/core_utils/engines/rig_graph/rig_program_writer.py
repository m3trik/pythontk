# !/usr/bin/python
# coding=utf-8
"""Program text written from math (:class:`RigProgramWriter`).

A solver that holds its math as code states it once as a ``program``
(:class:`~pythontk.core_utils.engines.rig_graph.rig_program.RigProgram`), which its own
reading runs and a builder builds. This writes that text: numbers, vectors and turns in the
program's own words, each value a new local. A turn is one ``Rot``; axes that are scaled or
sheared are three ``Vec`` rows as ``MaMatrix`` holds them (row *r* is where axis *r* turns
to, and a product applies its left turn first). Each method takes either, and a turn stays
one wherever nothing it meets is not.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Iterator, List, Optional, Sequence, Tuple, Union

from pythontk.math_utils._math_utils import MathUtils
from pythontk.math_utils.quaternion import Quaternion

Angle = Union[str, float]


class Turn:
    """A turn as a program holds it, by one of three: *turn*, a ``Rot`` expression (a local's
    name, or a call); *rows*, three ``Vec`` locals, of axes that may be scaled or sheared; or
    *numbers*, a constant's rows."""

    #: How far from square and whole a constant's rows may stand and be a turn.
    WHOLE = 1e-09

    def __init__(self, rows: Optional[Sequence[str]] = None, numbers: Optional[Sequence[Sequence[float]]] = None, turn: Optional[str] = None):
        self.rows = tuple(rows) if rows is not None else None
        self.numbers = [[float(v) for v in row] for row in numbers] if numbers is not None else None
        self.turn = turn if numbers is None else self._constant()

    def _constant(self) -> Optional[str]:
        """The constant's rows as a ``Rot``; ``None`` where they are no turn's."""
        x, y, z = m = self.numbers
        off = [sum(a * b for a, b in zip(m[r], m[c])) - (r == c) for r in range(3) for c in range(3)]
        side = sum(x[i] * (y[i - 2] * z[i - 1] - y[i - 1] * z[i - 2]) for i in range(3))
        if max(map(abs, off)) > self.WHOLE or side < 0.0:
            return None
        return "Rot({!r}, {!r}, {!r}, {!r})".format(*(round(v, 15) + 0.0 for v in Quaternion.from_matrix(list(zip(*m)))))

    @property
    def still(self) -> bool:
        """Whether it is the constant that turns nothing."""
        return self.numbers is not None and self.turn in ("Rot(0.0, 0.0, 0.0, 1.0)", "Rot(0.0, 0.0, 0.0, -1.0)")

    def row(self, r: int) -> str:
        """Row *r* as an expression, whole as a term of another."""
        if self.rows is not None:
            return self.rows[r]
        if self.numbers is not None:
            return "Vec({!r}, {!r}, {!r})".format(*self.numbers[r])
        return f"({RigProgramWriter.AXES[r]} * {self.turn})"

    def at(self, r: int, c: int) -> str:
        """The number at row *r*, column *c*, as an expression."""
        if self.numbers is not None:
            return repr(self.numbers[r][c])
        return f"{self.rows[r]}.{'xyz'[c]}" if self.rows is not None else f"dot({self.row(r)}, {RigProgramWriter.AXES[c]})"


class RigProgramWriter:
    """Writes a ``program``, line by line: each method states one value in the form's own
    words and returns the local that holds it.

    Example:
        >>> from pythontk import RigProgram
        >>> w = RigProgramWriter()
        >>> turn = w.rotation(["I[0]", 0.0, 0.0], 0)
        >>> w.out(0, w.euler(turn, 0)[0])
        >>> RigProgram.run(w.text(), {0: 0.5})[0]
        0.5
    """

    #: The rotate orders, by the number a rig graph gives each.
    ORDERS = ("xyz", "yzx", "zxy", "xzy", "yxz", "zyx")

    #: The axes, each a ``Vec``.
    AXES = ("Vec(1.0, 0.0, 0.0)", "Vec(0.0, 1.0, 0.0)", "Vec(0.0, 0.0, 1.0)")
    #: The letter a local of each kind is named by.
    KINDS = {"float": "f", "int": "n", "Vec": "v", "bool": "b", "Rot": "r"}

    def __init__(self, first: int = 0):
        """*first*: the number the first local is made after, so a program this extends
        keeps its own locals' names (:meth:`RigProgram.turned`)."""
        self.lines: List[str] = []
        self._head: List[str] = []
        self._made = int(first)
        self._depth = 0

    def text(self) -> str:
        """The program written so far."""
        return "\n".join([*self._head, *self.lines])

    # -- statements -----------------------------------------------------------------

    def say(self, line: str) -> None:
        self.lines.append("    " * self._depth + line)

    def let(self, kind: str, expr: str) -> str:
        """A new local of *kind* (one of :attr:`KINDS`) set to *expr*."""
        self._made += 1
        name = f"{self.KINDS[kind]}{self._made}"
        self.say(f"{name}: {kind} = {expr}")
        return name

    def set(self, name: str, expr: str) -> None:
        self.say(f"{name} = {expr}")

    def out(self, k: int, expr: str) -> None:
        """Output *k* set to *expr*."""
        self.say(f"O[{k}] = {expr}")

    @contextmanager
    def ahead(self) -> Iterator[None]:
        """The statements within run before all others, whatever holds where they are written:
        what a program reads or fixes once and uses in many places."""
        held = self.lines, self._depth
        self.lines, self._depth = self._head, 0
        yield
        self.lines, self._depth = held

    @contextmanager
    def when(self, test: str) -> Iterator[None]:
        """The statements within run where *test* holds."""
        self.say(f"if {test}:")
        self._depth += 1
        yield
        self._depth -= 1

    @contextmanager
    def otherwise(self) -> Iterator[None]:
        """The statements within run where the :meth:`when` just written did not."""
        self.say("else:")
        self._depth += 1
        yield
        self._depth -= 1

    @contextmanager
    def turns(self, count: int) -> Iterator[str]:
        """The statements within run *count* times; yields the counter."""
        i = self.let("int", "0")
        self.say(f"while {i} < {int(count)}:")
        self._depth += 1
        yield i
        self.set(i, f"{i} + 1")
        self._depth -= 1

    # -- turns ----------------------------------------------------------------------

    @staticmethod
    def constant(m: Sequence[float]) -> Turn:
        """The turn of a 16-number matrix (``MaMatrix``'s), a constant."""
        return Turn(numbers=[m[0:3], m[4:7], m[8:11]])

    def turn(self, rows: Sequence[str]) -> Turn:
        """Three ``Vec`` expressions as rows, each a new local."""
        return Turn([self.let("Vec", row) for row in rows])

    def held(self, m: Turn) -> Turn:
        """*m* as rows, each a local (to read its parts, or set them)."""
        return m if m.rows is not None else self.turn([m.row(r) for r in range(3)])

    def copy(self, m: Turn) -> Turn:
        """*m* in a local of its own, to :meth:`put` others into."""
        return Turn(turn=self.let("Rot", m.turn)) if m.turn is not None else self.turn([m.row(r) for r in range(3)])

    def put(self, into: Turn, m: Turn) -> None:
        """Set *into* (a :meth:`copy`) to *m*."""
        if into.rows is None:
            self.set(into.turn, self._whole(m))
        else:
            for r in range(3):
                self.set(into.rows[r], m.row(r))

    def _said(self, expr: str) -> Turn:
        return Turn(turn=self.let("Rot", expr))

    def _whole(self, m: Turn) -> str:
        """*m* as a ``Rot`` expression, read off its rows where it is held by them."""
        return m.turn if m.turn is not None else "quat({}, {})".format(*self.quaternion(m))

    @staticmethod
    def _sum(terms: Sequence[Tuple[float, str]], zero: str = "Vec(0.0, 0.0, 0.0)") -> str:
        said = []
        for factor, expr in terms:
            if factor == 0.0:
                continue
            said.append(expr if factor == 1.0 else f"-{expr}" if factor == -1.0 else f"{factor!r} * {expr}")
        return " + ".join(said) if said else zero

    def mul(self, a: Turn, b: Turn) -> Turn:
        """*a* then *b* (``MaMatrix.mul``)."""
        if a.numbers is not None and b.numbers is not None:
            return Turn(numbers=MathUtils.matrix_product(a.numbers, b.numbers))
        if a.still or b.still:
            return b if a.still else a
        if a.turn is not None and b.turn is not None:
            return self._said(f"{a.turn} * {b.turn}")
        if b.turn is not None:
            return self.turn([f"{a.row(r)} * {b.turn}" for r in range(3)])
        if a.numbers is not None:
            return self.turn([self._sum([(a.numbers[r][k], b.row(k)) for k in range(3)]) for r in range(3)])
        rows = self.held(a).rows
        return self.turn([" + ".join(f"{rows[r]}.{'xyz'[k]} * {b.row(k)}" for k in range(3)) for r in range(3)])

    def apply(self, v: str, m: Turn) -> str:
        """The ``Vec`` local *v* turned by *m* (``MaMatrix.vector``), an expression whole
        as a term of another."""
        if m.turn is not None:
            return v if m.still else f"({v} * {m.turn})"
        if m.numbers is not None:
            parts = [self._sum([(m.numbers[k][c], f"{v}.{'xyz'[k]}") for k in range(3)], "0.0") for c in range(3)]
            return f"Vec({parts[0]}, {parts[1]}, {parts[2]})"
        return f"({v}.x * {m.rows[0]} + {v}.y * {m.rows[1]} + {v}.z * {m.rows[2]})"

    def transposed(self, m: Turn) -> Turn:
        """*m*'s transpose: its inverse, a turn's."""
        if m.numbers is not None:
            return Turn(numbers=[[m.numbers[r][c] for r in range(3)] for c in range(3)])
        if m.turn is not None:
            return Turn(turn=f"inverse({m.turn})")
        return self.turn([f"Vec({m.rows[0]}.{a}, {m.rows[1]}.{a}, {m.rows[2]}.{a})" for a in "xyz"])

    def rotation(self, angles: Sequence[Angle], order: int = 0) -> Turn:
        """The turn of Euler *angles* (radians: an expression, or a number) in rotate
        *order* (:attr:`ORDERS`; ``MaMatrix.rotation``)."""
        if not int(order) and any(isinstance(angle, str) for angle in angles):
            return self._said("euler(Vec({}, {}, {}))".format(*(angle if isinstance(angle, str) else repr(float(angle)) for angle in angles)))
        made = self.constant([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        for axis in self.ORDERS[int(order)]:
            i = "xyz".index(axis)
            if isinstance(angles[i], str):
                one = self.about(self.AXES[i], angles[i])
            else:
                turn = Quaternion.to_matrix(Quaternion.from_axis_angle(i, math.degrees(angles[i])))
                one = Turn(numbers=list(zip(*turn)))
            made = self.mul(made, one)
        return made

    def euler(self, m: Turn, order: int = 0, gimbal: float = 1e-05) -> Tuple[str, str, str]:
        """``(x, y, z)``, each an expression: the angles of *m* in rotate *order*
        (:attr:`ORDERS`), as ``MaMatrix.euler`` gives them (split as locked where the middle
        angle's cosine is *gimbal* or less). Another order's are those of the turn seen with
        its axes in that order, the other way round where that is no turn of the axes."""
        said = self.ORDERS[int(order)]
        if said == "xyz":
            rows, sign = [m.row(r) for r in range(3)], ""
        else:
            held = self.held(m).rows
            rows = ["Vec({})".format(", ".join(f"{held['xyz'.index(a)]}.{b}" for b in said)) for a in said]
            sign = "" if said in ("yzx", "zxy") else "-"
        found = self.let("Vec", f"angles({', '.join(rows)}, {float(gimbal)!r})")
        return tuple(f"({sign}{found}.{'xyz'[said.index(axis)]})" if sign else f"{found}.{'xyz'[said.index(axis)]}" for axis in "xyz")

    # -- quaternions ------------------------------------------------------------------

    def quaternion(self, m: Turn) -> Tuple[str, str]:
        """``(its x y z as a Vec, its w)`` locals: *m* as the one of its two quaternions
        ``MaMatrix.quaternion`` gives."""
        if m.turn is not None:
            q = self.let("Rot", m.turn)
            most = f"{q}.x if abs({q}.x) >= abs({q}.y) and abs({q}.x) >= abs({q}.z) else ({q}.y if abs({q}.y) >= abs({q}.z) else {q}.z)"
            side = self.let("float", f"-1.0 if ({q}.w if abs({q}.w) > 0.5 else ({most})) < 0.0 else 1.0")
            return self.let("Vec", f"Vec({q}.x, {q}.y, {q}.z) * {side}"), self.let("float", f"{q}.w * {side}")
        at = m.at
        q = [self.let("float", "0.0") for _ in range(4)]
        s = self.let("float", "0.0")
        trace = self.let("float", f"{at(0, 0)} + {at(1, 1)} + {at(2, 2)}")
        with self.when(f"{trace} > 0.0"):
            self.set(s, f"sqrt({trace} + 1.0) * 2.0")
            for a, (r, c) in enumerate(((1, 2), (2, 0), (0, 1))):
                self.set(q[a], f"({at(r, c)} - {at(c, r)}) / {s}")
            self.set(q[3], f"{s} / 4.0")

        def largest(i: int) -> None:
            j, k = (i + 1) % 3, (i + 2) % 3
            self.set(s, f"sqrt(max({at(i, i)} - {at(j, j)} - {at(k, k)} + 1.0, 0.0)) * 2.0")
            with self.when(f"{s} == 0.0"):
                self.set(s, "1e-12")
            self.set(q[i], f"{s} / 4.0")
            self.set(q[j], f"({at(i, j)} + {at(j, i)}) / {s}")
            self.set(q[k], f"({at(i, k)} + {at(k, i)}) / {s}")
            self.set(q[3], f"({at(j, k)} - {at(k, j)}) / {s}")

        with self.otherwise():
            with self.when(f"{at(0, 0)} >= {at(1, 1)} and {at(0, 0)} >= {at(2, 2)}"):
                largest(0)
            with self.otherwise():
                with self.when(f"{at(1, 1)} >= {at(2, 2)}"):
                    largest(1)
                with self.otherwise():
                    largest(2)
        return self.let("Vec", f"Vec({q[0]}, {q[1]}, {q[2]})"), q[3]

    def from_quaternion(self, v: str, w: str) -> Turn:
        """The turn of quaternion (*v*, *w*), made whole first (``MaMatrix.from_quaternion``)."""
        return self._said(f"quat({v}, {w})")

    def about(self, axis: str, angle: str) -> Turn:
        """A turn of *angle* about the ``Vec`` *axis*."""
        return self._said(f"about({axis}, {angle})")

    def between(self, a: str, b: str) -> Turn:
        """The least turn that takes direction *a* to *b*, about X where they oppose
        (``MaMatrix.between``)."""
        return self._said(f"between({a}, {b})")

    def slerp(self, a: Turn, b: Turn, t: str) -> Turn:
        """Between turns *a* and *b* by *t*, the short way (``MaMatrix.slerp``)."""
        return self._said(f"slerp({self._whole(a)}, {self._whole(b)}, {t})")

    def blend(self, turns: Sequence[Tuple[str, Turn]]) -> Turn:
        """Turns averaged by weight, the short way around (``MaMatrix.blend``): each
        ``(weight, turn)``."""
        if len(turns) == 1:
            return turns[0][1]
        if len(turns) == 2:
            (p, a), (q, b) = turns
            return self._said(f"blend({self._whole(a)}, {self._whole(b)}, {p}, {q})")
        held = [(weight, self.let("Rot", self._whole(m))) for weight, m in turns]
        first = held[0][1]
        held[1:] = [(self.let("float", f"({weight}) if alike({first}, {q}) >= 0.0 else -({weight})"), q) for weight, q in held[1:]]
        parts = " + ".join(f"Vec({q}.x, {q}.y, {q}.z) * ({weight})" for weight, q in held), " + ".join(f"{q}.w * ({weight})" for weight, q in held)
        return self._said(f"quat({parts[0]}, {parts[1]})")

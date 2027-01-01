# !/usr/bin/python
# coding=utf-8
"""A rig graph's ``program``: logic with statements, carried as data.

Some logic has no field of its own in the other app's file: a loop that stops early,
vectors, branches. It travels as this form and each app builds it its own way, so the
converted file stands alone. The form is a body of statements in Python's syntax with a
MEL expression's meaning, checked by its syntax tree and never run in a host:
:meth:`RigProgram.run` is the reference the builders are measured against, so one text
gives the same numbers in the run, as MEL and as a node tree. ``MathUtils.eval_expression``
(a calculator: no locals, no statements) and the restricted-eval libraries (Python's own
``/``, ``%`` and unbounded ints, and a dependency) were weighed: neither types a value as
MEL does.

The grammar:

- ``name: T = value`` declares a local, ``T`` one of :data:`RigProgram.TYPES`. It is read
  after its declaration, in its block and the blocks inside it, and keeps one type
  wherever it is declared again; ``name = value`` sets one declared there. A value set
  converts to the local's type: an ``int`` truncates toward zero, a number set to a
  ``Vec`` fills all three, anything set to a ``bool`` is its truth.
- ``I[k]`` reads input *k*, a ``float``; ``O[k] = value`` sets output *k* to a number and
  is never read; ``frame`` and ``time`` read the scene's clock, each a ``float``.
- ``if``/``elif``/``else``, ``while`` (with no ``else``), ``break`` and ``continue`` in a
  loop, ``return``, ``pass``.
- Numbers, the operators ``+ - * / % ^`` and ``-``/``not``, comparisons, ``and``/``or``,
  ``a if c else b``, ``v.x``, ``v.y`` and ``v.z`` of a local ``Vec`` (and ``r.w`` of a local
  ``Rot``), and the calls of :data:`RigProgram.CALLS`, each told by its parentheses: a local
  may take a word's name.
- ``lookup(k, x, ...)`` reads table *k* of those the program is given (a measured curve,
  carried beside its text: :meth:`RigProgram.lookup`, its points or its series) at one
  number per axis, a ``float``; *k* is a whole number written out.

Every value's type is the text's, never the run's (:meth:`RigProgram.kind`), as MEL's is:

- An ``int`` is 32 bits and wraps; a ``bool`` in arithmetic is an ``int``.
- ``+ - * / %`` of two ints give an int: ``/`` truncated toward zero, ``%`` the
  remainder with the sign of what it divides. With a float they give a float, ``%`` as
  ``fmod``.
- On a ``Vec``: ``+``, ``-`` and ``*`` with a number act on each part (a number added
  fills all three), ``/`` divides it by a number, ``*`` of two is their dot product and
  ``^`` (a ``Vec`` on either side) the cross product; two compare by ``==`` and ``!=``
  only. ``^`` of two numbers has no value.
- A ``Rot`` is a turn: ``v * r`` is the ``Vec`` *v* turned by it, ``a * b`` the turn *a* then
  *b*, and nothing else is computed of one but by the words that take it. It is held as its
  quaternion, always whole, whose parts ``r.x`` to ``r.w`` read; a turn has two, one the
  other's negative, and which of them a value holds is not told, so what a program makes of
  the parts is the same for both.
- ``a if c else b`` is of its sides' one type: a ``Rot`` where both are, a ``Vec`` where
  either is, an ``int`` of an ``int`` and a ``bool``, else a ``float``. Comparisons,
  ``not``, ``and`` and ``or`` give a ``bool``, as C's give 1 or 0.

A call is a word of one of two kinds. :data:`RigProgram.PRIMITIVES` are the words the
form cannot state (a sine, a power, a floor), each taking and giving what
:data:`RigProgram.SIGNATURES` says; :data:`RigProgram.DEFINED` states every other word
once, in the form itself, over the rest, and takes what its definition takes. The run
computes a defined word from its definition, and a builder with no construct of its own
for a word builds its definition, so a word has one meaning wherever it is built.
"""

import ast
import copy
import functools
import math
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Set, Tuple


class Vec(tuple):
    """A three-number vector: ``*`` of two is their dot product, ``^`` their cross product."""

    __slots__ = ()

    def __new__(cls, x=0.0, y=0.0, z=0.0):
        return tuple.__new__(cls, (float(x), float(y), float(z)))

    def __getnewargs__(self):
        return tuple(self)

    x, y, z = (property(lambda self, i=i: self[i]) for i in range(3))

    def __add__(self, other):
        return Vec(*(a + b for a, b in zip(self, Vec.of(other))))

    __radd__ = __add__

    def __sub__(self, other):
        return Vec(*(a - b for a, b in zip(self, Vec.of(other))))

    def __rsub__(self, other):
        return Vec.of(other) - self

    def __neg__(self):
        return Vec(-self[0], -self[1], -self[2])

    def __mul__(self, other):
        if isinstance(other, Rot):
            return other.turned(self)
        if isinstance(other, tuple):
            return sum(a * b for a, b in zip(self, other))
        return Vec(*(a * other for a in self))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return Vec(*(a / other for a in self))

    def __xor__(self, other):
        (a, b, c), (x, y, z) = self, Vec.of(other)
        return Vec(b * z - c * y, c * x - a * z, a * y - b * x)

    def __rxor__(self, other):
        return Vec.of(other) ^ self

    def __bool__(self):
        return any(self)

    def __lt__(self, other):
        raise TypeError("vectors have no order")

    __le__ = __gt__ = __ge__ = __lt__

    @staticmethod
    def of(value):
        """*value* as a vector: a number fills all three."""
        return value if isinstance(value, Vec) else Vec(value, value, value)


class Rot(tuple):
    """A turn, as its quaternion ``(x, y, z, w)`` made whole (of no length: no turn):
    ``v * r`` turns the vector *v*, ``a * b`` is the turn *a* then *b*."""

    __slots__ = ()

    def __new__(cls, x=0.0, y=0.0, z=0.0, w=1.0):
        size = math.sqrt(x * x + y * y + z * z + w * w)
        return tuple.__new__(cls, (x / size, y / size, z / size, w / size) if size else (0.0, 0.0, 0.0, 1.0))

    def __getnewargs__(self):
        return tuple(self)

    x, y, z, w = (property(lambda self, i=i: self[i]) for i in range(4))

    def __mul__(self, then):
        (x, y, z, w), (a, b, c, d) = self, then
        return Rot(d * x + a * w + b * z - c * y, d * y + b * w + c * x - a * z, d * z + c * w + a * y - b * x, d * w - a * x - b * y - c * z)

    def turned(self, v: Vec) -> Vec:
        """*v* turned by it."""
        (x, y, z, w), (a, b, c) = self, v
        p, q, r = 2.0 * (y * c - z * b), 2.0 * (z * a - x * c), 2.0 * (x * b - y * a)
        return Vec(a + w * p + y * r - z * q, b + w * q + z * p - x * r, c + w * r + x * q - y * p)


class _RigProgramInternal:
    """The one pass that reads a text: what keeps it from being a program, each value's
    type, the ports it uses, and the Python it runs as."""

    #: What a run may do before a loop that never ends is no run at all.
    TURNS = 1_000_000
    #: The texts kept read: each holds its reasons, its ports and its compiled run.
    _KEPT = 512
    _NUMBERS = ("int", "float", "bool")
    _SIGNS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%", ast.BitXor: "^"}
    _COMPARE = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}

    @staticmethod
    def _int(value: int) -> int:
        """*value* as a 32-bit int, wrapped as MEL's and a node tree's are."""
        return (int(value) + 0x80000000) % 0x100000000 - 0x80000000

    @classmethod
    def _as_int(cls, value: Any) -> int:
        return cls._int(int(value))

    @classmethod
    def _idiv(cls, a: int, b: int) -> int:
        whole = abs(a) // abs(b)
        return cls._int(whole if (a < 0) == (b < 0) else -whole)

    @staticmethod
    def _imod(a: int, b: int) -> int:
        rest = abs(a) % abs(b)
        return -rest if a < 0 else rest

    @staticmethod
    def _common(a: str, b: str) -> Optional[str]:
        """The one type ``x if c else y`` of an *a* and a *b* is; ``None`` where they have none."""
        if a == b:
            return a
        if "Rot" in (a, b):
            return None
        return "Vec" if "Vec" in (a, b) else "int" if {a, b} <= {"int", "bool"} else "float"

    @staticmethod
    def _binary(op: type, a: str, b: str) -> Optional[str]:
        """The type *op* of an *a* and a *b* gives; ``None`` where it has no value."""
        if "Rot" in (a, b):
            return a if op is ast.Mult and b == "Rot" and a in ("Vec", "Rot") else None
        if op is ast.BitXor:
            return "Vec" if "Vec" in (a, b) else None
        if "Vec" in (a, b):
            if op in (ast.Add, ast.Sub):
                return "Vec"
            if op is ast.Mult:
                return "float" if a == b else "Vec"
            return "Vec" if op is ast.Div and b != "Vec" else None
        return "float" if "float" in (a, b) else "int"

    class _Reading:
        """One text read: ``reasons`` (``(a value's fault, why)``: a fault is of types or
        scope, else a word or shape the form has not), its ``kind``, the ``inputs`` and
        ``outputs`` it uses, and ``function``, what it runs as."""

        def __init__(self):
            self.reasons: List[Tuple[bool, str]] = []
            self.kind: Optional[str] = None
            self.inputs: Set[int] = set()
            self.outputs: Set[int] = set()
            #: ``{table: how many axes it is read at}``.
            self.tables: Dict[int, int] = {}
            self.function: Optional[Callable] = None

    class _Reader:
        """The pass: each statement and expression checked against the form's words, typed,
        and spelled as the Python the run executes. Each local is spelled ``v_<name>``, so
        none can reach the run's own names."""

        def __init__(self, owner: type, given: Mapping[str, str], bound: bool):
            self.owner, self.bound, self.loops = owner, bound, 0
            self.reading = _RigProgramInternal._Reading()
            self.scopes: List[Dict[str, str]] = [dict(given)]
            self.types: Dict[str, str] = dict(given)
            self.words: Dict[Tuple[str, Tuple[str, ...]], Tuple[Optional[str], Optional[str], str]] = {}
            self.functions: List[ast.stmt] = []

        # -- reasons --------------------------------------------------------------------

        def no(self, why: str) -> Tuple[ast.expr, None]:
            """A word or shape the form has not."""
            self.reading.reasons.append((False, why))
            return ast.Constant(0.0), None

        def fault(self, why: str) -> Tuple[ast.expr, None]:
            """A value of no type, or a name read or set where it is not declared."""
            self.reading.reasons.append((True, why))
            return ast.Constant(0.0), None

        # -- statements -----------------------------------------------------------------

        def block(self, body: Sequence[ast.stmt]) -> List[ast.stmt]:
            self.scopes.append({})
            try:
                out = [part for node in body for part in self.statement(node)]
            finally:
                self.scopes.pop()
            return out or [ast.Pass()]

        def statement(self, node: ast.stmt) -> List[ast.stmt]:
            if isinstance(node, ast.AnnAssign):
                return self.declare(node)
            if isinstance(node, ast.Assign):
                return self.set(node)
            if isinstance(node, ast.If):
                test = self.truth(node.test)[0]
                return [ast.If(test, self.block(node.body), self.block(node.orelse) if node.orelse else [])]
            if isinstance(node, ast.While):
                if node.orelse:
                    self.no("a loop has no else")
                test = self.truth(node.test)[0]
                self.loops += 1
                body = self.block(node.body)
                self.loops -= 1
                return [ast.While(self.call("_turn", test), body, [])]
            if isinstance(node, (ast.Break, ast.Continue)):
                if not self.loops:
                    self.no(f"{type(node).__name__.lower()} is outside a loop")
                return [type(node)()]
            if isinstance(node, ast.Return) and node.value is None:
                return [ast.Return(None)]
            if isinstance(node, ast.Pass):
                return [ast.Pass()]
            self.no(f"{type(node).__name__} is no statement of a program")
            return []

        def declare(self, node: ast.AnnAssign) -> List[ast.stmt]:
            kind = node.annotation.id if isinstance(node.annotation, ast.Name) else None
            if not isinstance(node.target, ast.Name) or kind not in self.owner.TYPES or node.value is None:
                self.no(f"a local is declared as one of {', '.join(self.owner.TYPES)}, with its value")
                return []
            name = node.target.id
            value = self.converted(node.value, kind, f"the {kind} {name!r}")
            if name in ("I", "O", *self.owner.CLOCK):
                self.no(f"a local cannot take the name {name!r}")
            elif self.types.get(name, kind) != kind:
                self.fault(f"{name!r} is declared a {self.types[name]}, then a {kind}")
            else:
                self.types[name] = self.scopes[-1][name] = kind
            return [ast.Assign([ast.Name(f"v_{name}", ast.Store())], value)]

        def set(self, node: ast.Assign) -> List[ast.stmt]:
            target = node.targets[0] if len(node.targets) == 1 else None
            if isinstance(target, ast.Subscript) and self.port(target) == "O":
                k = target.slice.value
                value = self.converted(node.value, "float", f"O[{k}]")
                self.reading.outputs.add(k)
                return [ast.Assign([ast.Subscript(ast.Name("O", ast.Load()), ast.Constant(k), ast.Store())], value)]
            if not isinstance(target, ast.Name):
                self.no("a statement sets one local, or one output O[k]")
                return []
            kind = self.visible(target.id)
            if kind is None:
                self.expr(node.value)
                self.fault(self.unseen(target.id, "set"))
                return []
            return [ast.Assign([ast.Name(f"v_{target.id}", ast.Store())], self.converted(node.value, kind, f"the {kind} {target.id!r}"))]

        def converted(self, node: ast.expr, kind: str, what: str) -> ast.expr:
            """*node* as a value set to *what*, of *kind*."""
            value, given = self.expr(node)
            if given == "Vec" and kind in ("float", "int") or given and "Rot" in (given, kind) and given != kind:
                self.fault(f"a {given} is set to {what}")
            return self.call(f"_as_{kind}", value)

        # -- names ----------------------------------------------------------------------

        def visible(self, name: str) -> Optional[str]:
            """The type of the local *name* where the reading is; ``None`` where it is none."""
            for scope in reversed(self.scopes):
                if name in scope:
                    return scope[name]
            return None

        def unseen(self, name: str, how: str) -> str:
            if name in ("I", "O", *self.owner.CLOCK, *self.owner.CALLS, *self.owner.TYPES):
                return f"{name!r} is no local to be {how}"
            if name in self.types:
                return f"{name!r} is {how} where it is not declared"
            return f"{name!r} is never declared"

        @staticmethod
        def port(node: ast.Subscript) -> Optional[str]:
            """``"I"`` or ``"O"`` where *node* is ``I[k]`` or ``O[k]``, k a whole number."""
            index, of = node.slice, getattr(node.value, "id", None)
            if of in ("I", "O") and isinstance(index, ast.Constant) and type(index.value) is int and index.value >= 0:
                return of
            return None

        # -- expressions ----------------------------------------------------------------

        @staticmethod
        def call(name: str, *values: ast.expr) -> ast.expr:
            return ast.Call(ast.Name(name, ast.Load()), list(values), [])

        def cast(self, value: ast.expr, given: str, kind: str) -> ast.expr:
            return value if given == kind else self.call(f"_as_{kind}", value)

        def expr(self, node: ast.expr) -> Tuple[ast.expr, Optional[str]]:
            """*node* spelled as the run's Python, and its type; ``None`` where it has none
            (its reason given)."""
            read = getattr(self, f"read_{type(node).__name__}", None)
            if read is None:
                return self.no(f"{type(node).__name__} is not allowed in a program")
            return read(node)

        def truth(self, node: ast.expr) -> Tuple[ast.expr, Optional[str]]:
            """:meth:`expr` of *node* read as true or false, which a turn is neither."""
            value, kind = self.expr(node)
            return self.fault("a Rot is neither true nor false") if kind == "Rot" else (value, kind)

        def read_Constant(self, node: ast.Constant) -> Tuple[ast.expr, Optional[str]]:
            if type(node.value) in (int, float):
                return ast.Constant(node.value), type(node.value).__name__
            return self.no(f"only numbers are written, not {node.value!r:.40}")

        def read_Name(self, node: ast.Name) -> Tuple[ast.expr, Optional[str]]:
            kind = self.visible(node.id)
            if kind is not None:
                return ast.Name(f"v_{node.id}", ast.Load()), kind
            if self.bound and node.id in self.owner.CLOCK:
                return ast.Name(node.id, ast.Load()), "float"
            return self.fault(self.unseen(node.id, "read"))

        def read_Subscript(self, node: ast.Subscript) -> Tuple[ast.expr, Optional[str]]:
            port = self.port(node)
            if port is None:
                return self.no("only I[k] and O[k] are read or set, k a whole number")
            if port == "O":
                return self.no("an output O[k] is set, never read")
            k = node.slice.value
            if not self.bound:
                return self.fault(f"I[{k}] is not given")
            self.reading.inputs.add(k)
            return self.call("_as_float", ast.Subscript(ast.Name("I", ast.Load()), ast.Constant(k), ast.Load())), "float"

        def read_Attribute(self, node: ast.Attribute) -> Tuple[ast.expr, Optional[str]]:
            if node.attr not in ("x", "y", "z", "w") or not isinstance(node.value, ast.Name):
                return self.no("only a local vector's x, y and z are read, and a local turn's w")
            value, kind = self.expr(node.value)
            if kind is None:
                return value, None
            if kind != "Rot" and (kind != "Vec" or node.attr == "w"):
                return self.fault(f"{node.value.id!r} is a {kind}, which has no .{node.attr}")
            return ast.Attribute(value, node.attr, ast.Load()), "float"

        def read_UnaryOp(self, node: ast.UnaryOp) -> Tuple[ast.expr, Optional[str]]:
            if not isinstance(node.op, (ast.Not, ast.USub, ast.UAdd)):
                return self.no(f"{type(node.op).__name__} is not allowed in a program")
            value, kind = self.truth(node.operand) if isinstance(node.op, ast.Not) else self.expr(node.operand)
            if kind is None:
                return value, None
            if isinstance(node.op, ast.Not):
                return ast.UnaryOp(ast.Not(), value), "bool"
            if kind == "Rot":
                return self.fault("a Rot has no sign")
            said = ast.UnaryOp(ast.USub(), value) if isinstance(node.op, ast.USub) else value
            return (said, kind) if kind in ("float", "Vec") else (self.call("_int", said), "int")

        def read_BinOp(self, node: ast.BinOp) -> Tuple[ast.expr, Optional[str]]:
            op = type(node.op)
            if op not in _RigProgramInternal._SIGNS:
                return self.no(f"{op.__name__} is not allowed in a program")
            (left, a), (right, b) = self.expr(node.left), self.expr(node.right)
            if a is None or b is None:
                return left, None
            kind = _RigProgramInternal._binary(op, a, b)
            if kind is None:
                return self.fault(f"{a} {_RigProgramInternal._SIGNS[op]} {b} has no value")
            if kind in ("Vec", "Rot") or "Vec" in (a, b) or kind == "float" and op is not ast.Mod:
                return ast.BinOp(left, op(), right), kind
            if kind == "float":
                return self.call("_fmod", left, right), kind
            if op in (ast.Div, ast.Mod):
                return self.call("_idiv" if op is ast.Div else "_imod", left, right), kind
            return self.call("_int", ast.BinOp(left, op(), right)), kind

        def read_BoolOp(self, node: ast.BoolOp) -> Tuple[ast.expr, Optional[str]]:
            values = [self.truth(part) for part in node.values]
            if any(kind is None for _value, kind in values):
                return values[0][0], None
            return self.call("_as_bool", ast.BoolOp(type(node.op)(), [value for value, _kind in values])), "bool"

        def read_Compare(self, node: ast.Compare) -> Tuple[ast.expr, Optional[str]]:
            ops = [type(op) for op in node.ops]
            unknown = [op for op in ops if op not in _RigProgramInternal._COMPARE]
            if unknown:
                return self.no(f"{unknown[0].__name__} is not allowed in a program")
            sides = [self.expr(part) for part in (node.left, *node.comparators)]
            kinds = [kind for _value, kind in sides]
            if None in kinds:
                return sides[0][0], None
            for op, a, b in zip(ops, kinds, kinds[1:]):
                if "Rot" in (a, b) or "Vec" in (a, b) and (a != b or op not in (ast.Eq, ast.NotEq)):
                    return self.fault(f"{a} {_RigProgramInternal._COMPARE[op]} {b} has no value")
            return ast.Compare(sides[0][0], [op() for op in ops], [value for value, _kind in sides[1:]]), "bool"

        def read_IfExp(self, node: ast.IfExp) -> Tuple[ast.expr, Optional[str]]:
            (test, t), (body, a), (orelse, b) = self.truth(node.test), self.expr(node.body), self.expr(node.orelse)
            if None in (t, a, b):
                return test, None
            kind = _RigProgramInternal._common(a, b)
            if kind is None:
                return self.fault(f"a choice of a {a} and a {b} has no type")
            return ast.IfExp(test, self.cast(body, a, kind), self.cast(orelse, b, kind)), kind

        def read_Call(self, node: ast.Call) -> Tuple[ast.expr, Optional[str]]:
            word = node.func.id if isinstance(node.func, ast.Name) else None
            if word == self.owner.LOOKUP and not node.keywords:
                return self.lookup(node)
            if word not in self.owner.CALLS or node.keywords:
                return self.no(f"a call to {word or 'a computed callee'} is not allowed")
            args = [self.expr(arg) for arg in node.args]
            kinds = tuple(kind for _value, kind in args)
            if None in kinds:
                return ast.Constant(0.0), None
            values = [value for value, _kind in args]
            if word in self.owner.DEFINED:
                return self.defined(word, values, kinds)
            gives, forms = self.owner.SIGNATURES.get(word, (None, ()))
            form = next((form for form in forms if len(form) == len(kinds)), None)
            if form is None:
                counts = " or ".join(str(len(form)) for form in forms) or "no"
                return self.fault(f"{word} takes {counts} values, not {len(kinds)}")
            for want, kind in zip(form, kinds):
                if kind != want and not (want == "number" and kind in _RigProgramInternal._NUMBERS):
                    return self.fault(f"{word} takes no {kind}")
            kind = ("float" if "float" in kinds else "int") if gives == "number" else gives
            said = self.call(f"f_{word}", *values)
            return (self.call("_int", said), kind) if kind == "int" else (said, kind)

        def lookup(self, node: ast.Call) -> Tuple[ast.expr, Optional[str]]:
            """``lookup(k, x, ...)``: table *k*, a whole number written out, at one number
            per axis; read in a program alone, which is given its tables."""
            word = self.owner.LOOKUP
            if not self.bound:
                return self.no(f"{word} reads a table a program is given, not one in an expression")
            held, axes = (node.args[0] if node.args else None), node.args[1:]
            if not (isinstance(held, ast.Constant) and type(held.value) is int and held.value >= 0) or not axes:
                return self.fault(f"{word} takes a table's number written out, then a number per axis")
            args = [self.expr(arg) for arg in axes]
            if any(kind is None for _value, kind in args):
                return ast.Constant(0.0), None
            if any(kind not in _RigProgramInternal._NUMBERS for _value, kind in args):
                return self.fault(f"{word} reads a table at numbers")
            if self.reading.tables.setdefault(held.value, len(axes)) != len(axes):
                return self.fault(f"table {held.value} is read at {self.reading.tables[held.value]} axes and at {len(axes)}")
            return self.call("_lookup", ast.Name("_tables", ast.Load()), ast.Constant(held.value), *(value for value, _kind in args)), "float"

        def defined(self, word: str, values: List[ast.expr], kinds: Tuple[str, ...]) -> Tuple[ast.expr, Optional[str]]:
            """A call to the defined *word*: its definition read once for each types it
            takes, as a function of its own."""
            params, expression = self.owner.DEFINED[word]
            if len(params) != len(kinds):
                return self.fault(f"{word} takes {len(params)} values, not {len(kinds)}")
            key = (word, kinds)
            if key not in self.words:
                self.words[key] = (None, None, f"{word} is defined over itself")
                self.words[key] = self.instance(word, params, expression, kinds)
            name, kind, why = self.words[key]
            if kind is None:
                return self.fault(f"{word}({', '.join(kinds)}) has no value: {why}")
            return self.call(name, *values), kind

        def instance(self, word: str, params: Sequence[str], expression: str, kinds: Tuple[str, ...]) -> Tuple[Optional[str], Optional[str], str]:
            held = (self.scopes, self.types, self.bound, self.reading.reasons)
            self.scopes, self.types, self.bound, self.reading.reasons = [dict(zip(params, kinds))], dict(zip(params, kinds)), False, []
            try:
                value, kind = self.expr(ast.parse(expression, mode="eval").body)
                reasons = self.reading.reasons
            finally:
                self.scopes, self.types, self.bound, self.reading.reasons = held
            if reasons:
                return None, None, reasons[0][1]
            name = f"f_{word}__{'_'.join(kinds)}"
            self.functions.append(self.function(name, [f"v_{param}" for param in params], [ast.Return(value)]))
            return name, kind, ""

        @staticmethod
        def function(name: str, arguments: Sequence[str], body: List[ast.stmt]) -> ast.FunctionDef:
            signature = ast.arguments(posonlyargs=[], args=[ast.arg(argument) for argument in arguments], kwonlyargs=[], kw_defaults=[], defaults=[])
            return ast.FunctionDef(name, signature, body, [], None)

    @classmethod
    def _read(cls, text: str, given: Tuple[Tuple[str, str], ...] = (), mode: str = "program") -> "_RigProgramInternal._Reading":
        """*text* read as a program, or (*mode* ``value`` or ``kind``) as one expression
        over the locals *given*: once for each text and vocabulary."""
        vocabulary = (tuple(cls.PRIMITIVES.items()), tuple(cls.DEFINED.items()), tuple(cls.SIGNATURES.items()), cls.CALLS, cls.TYPES, cls.CLOCK)
        if not isinstance(text, str):
            text = None
        return _RigProgramInternal._reading(cls, text, given, mode, vocabulary)

    @staticmethod
    @functools.lru_cache(maxsize=_KEPT)
    def _reading(owner: type, text: Optional[str], given: Tuple[Tuple[str, str], ...], mode: str, _vocabulary: tuple) -> "_RigProgramInternal._Reading":
        reader = _RigProgramInternal._Reader(owner, dict(given), bound=mode != "value")
        reading = reader.reading
        if text is None:
            reader.no("a program is text")
            return reading
        try:
            tree = ast.parse(text, mode="exec" if mode == "program" else "eval")
        except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
            reader.no(f"it does not parse ({getattr(error, 'msg', None) or error})")
            return reading
        try:
            if mode == "program":
                main = reader.function("run", ["I", "O", "frame", "time", "_turn", "_tables"], reader.block(tree.body))
            else:
                value, reading.kind = reader.expr(tree.body)
                main = reader.function("value", [f"v_{name}" for name, _kind in given], [ast.Return(value)])
            if reading.reasons or mode == "kind":
                return reading
            module = ast.fix_missing_locations(ast.Module([*reader.functions, main], []))
            space: Dict[str, Any] = {"__builtins__": {}, "_fmod": math.fmod, "_as_float": float, "_as_Vec": Vec.of, "_as_Rot": lambda turn: turn, "_as_bool": bool}
            space.update({"_int": owner._int, "_idiv": owner._idiv, "_imod": owner._imod, "_as_int": owner._as_int})
            space["_lookup"] = lambda tables, k, *at: owner.lookup(tables[k], *at)
            space.update({f"f_{word}": call for word, call in owner.PRIMITIVES.items()})
            exec(compile(module, "<program>", "exec"), space)  # noqa: S102 - built only of the form's checked words
            reading.function = space[main.name]
        except RecursionError:
            reader.no("it nests too deep to read")
        return reading


#: The three angles of a turn, in degrees, whose sum is less once each is wrapped.
_ANGLES = (
    "a: float = I[0]\nb: float = I[1]\nc: float = I[2]\n"
    "if abs(b) > 90.0:\n    a = a - 180.0\n    b = 180.0 - b\n    c = c - 180.0\n"
    "if abs(a) + abs(b) + abs(c) > 270.0:\n    a = a - 180.0 if a > 0.0 else a + 180.0\n"
    "    b = 180.0 - b if b > 0.0 else -180.0 - b\n    c = c - 180.0 if c > 0.0 else c + 180.0\n"
)
_GIVEN = "O[0] = a\nO[1] = b\nO[2] = c\n"


class RigProgram(_RigProgramInternal):
    """The ``program`` form's grammar, its check, its types and its reference run."""

    #: The types a local is declared as.
    TYPES = ("float", "int", "Vec", "bool", "Rot")
    #: The vector a program computes with, and the turn.
    Vec, Rot = Vec, Rot
    #: The words the form cannot state, each the function the run calls.
    PRIMITIVES: Dict[str, Callable] = {
        "abs": abs, "floor": lambda v: float(math.floor(v)), "ceil": lambda v: float(math.ceil(v)),
        "sqrt": math.sqrt, "exp": math.exp, "log": math.log, "log10": math.log10, "logbase": lambda a, b: math.log(a, b), "pow": math.pow,
        "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan, "atan2": math.atan2,
        "float": float, "int": int, "Vec": lambda *v: Vec(*v) if len(v) == 3 else Vec.of(*v), "Rot": Rot,
    }  # fmt: skip
    #: What each primitive takes and gives: ``{word: (what it gives, its forms)}``, a form
    #: the types it takes in order. A ``number`` taken is an ``int``, a ``float`` or a
    #: ``bool``; a ``number`` given is an ``int`` where none taken is a ``float``.
    SIGNATURES: Dict[str, Tuple[str, Tuple[Tuple[str, ...], ...]]] = {
        **dict.fromkeys(("floor", "ceil", "sqrt", "exp", "log", "log10", "sin", "cos", "tan", "asin", "acos", "atan", "float"), ("float", (("number",),))),
        **dict.fromkeys(("logbase", "pow", "atan2"), ("float", (("number", "number"),))),
        "abs": ("number", (("number",),)),
        "int": ("int", (("number",),)),
        "Vec": ("Vec", (("number",), ("number", "number", "number"))),
        "Rot": ("Rot", (("number", "number", "number", "number"),)),
    }  # fmt: skip
    #: Every other word, stated once in the form over the rest: ``{word: (its
    #: parameters, the expression it is)}``. A word MEL computes in floats takes its
    #: numbers as floats. Of turns: how ``alike`` two are (1 or -1: the same), the one of a
    #: quaternion's x y z and w (``quat``), ``about`` an axis, by the angles x, then y, then z
    #: (``euler``), the least ``between`` two directions (about X where they oppose), two
    #: weighed (``blend``) or one gone to the other (``slerp``) the short way; and the
    #: ``angles`` that ``euler`` turns to the axes *x*, *y* and *z* by (z none where the cosine
    #: of y is *lock* or less).
    DEFINED: Dict[str, Tuple[Tuple[str, ...], str]] = {
        "min": (("a", "b"), "b if b < a else a"),
        "max": (("a", "b"), "b if a < b else a"),
        "clamp": (("v", "low", "high"), "min(max(float(v), low), high)"),
        "sign": (("a",), "1.0 if a > 0 else (-1.0 if a < 0 else 0.0)"),
        "fmod": (("a", "b"), "float(a) % b"),
        "trunc": (("a",), "a - fmod(a, 1.0)"),
        "hypot": (("a", "b"), "sqrt(float(a) * a + float(b) * b)"),
        "radians": (("a",), "a * 0.017453292519943295"),
        "degrees": (("a",), "a * 57.29577951308232"),
        "linstep": (("a", "b", "v"), "clamp((float(v) - a) / (float(b) - a if float(b) - a != 0 else 1.0), 0.0, 1.0)"),
        "smoothstep": (("a", "b", "v"), "linstep(a, b, v) * linstep(a, b, v) * (3.0 - 2.0 * linstep(a, b, v))"),
        "mag": (("v",), "sqrt(v * v)"),
        "dot": (("a", "b"), "a * b"),
        "cross": (("a", "b"), "a ^ b"),
        "unit": (("v",), "v / (mag(v) if mag(v) != 0 else 1.0)"),
        "angle": (("a", "b"), "acos(clamp(a * b / (mag(a) * mag(b) if mag(a) * mag(b) != 0 else 1.0), -1.0, 1.0))"),
        "rot": (("v", "axis", "turn"), "v * cos(turn) + (unit(axis) ^ v) * sin(turn) + unit(axis) * (unit(axis) * v * (1.0 - cos(turn)))"),
        "alike": (("a", "b"), "Vec(a.x, a.y, a.z) * Vec(b.x, b.y, b.z) + a.w * b.w"),
        "quat": (("v", "w"), "Rot(v.x, v.y, v.z, w)"),
        "inverse": (("r",), "Rot(-r.x, -r.y, -r.z, r.w)"),
        "about": (("axis", "turn"), "quat(unit(axis) * sin(0.5 * turn), cos(0.5 * turn))"),
        "euler": (("v",), "about(Vec(1.0, 0.0, 0.0), v.x) * about(Vec(0.0, 1.0, 0.0), v.y) * about(Vec(0.0, 0.0, 1.0), v.z)"),
        "between": (("a", "b"), "quat(a ^ b, sqrt(a * a * (b * b)) + a * b) if sqrt(a * a * (b * b)) + a * b > 1e-09 * (mag(a) * mag(b) if mag(a) * mag(b) != 0 else 1.0) else Rot(1.0, 0.0, 0.0, 0.0)"),
        "blend": (("a", "b", "p", "q"), "quat(Vec(a.x, a.y, a.z) * p + Vec(b.x, b.y, b.z) * (q if alike(a, b) >= 0 else -q), a.w * p + b.w * (q if alike(a, b) >= 0 else -q))"),
        "slerp": (("a", "b", "t"), "blend(a, b, sin((1.0 - t) * acos(min(abs(alike(a, b)), 1.0))), sin(t * acos(min(abs(alike(a, b)), 1.0)))) if abs(alike(a, b)) < 1 else blend(a, b, 1.0 - t, t)"),
        "angles": (("x", "y", "z", "lock"), "Vec(atan2(y.z, z.z) if hypot(x.x, x.y) > lock else atan2(-z.y, y.y), atan2(-x.z, hypot(x.x, x.y)), atan2(x.y, x.x) if hypot(x.x, x.y) > lock else 0.0)"),
    }  # fmt: skip
    #: A primitive stated over the others, for a builder whose host has no like of it
    #: (MEL has no logarithm to a base, a node graph may have none of one operand):
    #: ``{word: (its parameters, the expression it equals)}``, equal to a float's last
    #: places where the primitive itself is exact.
    RESTATED: Dict[str, Tuple[Tuple[str, ...], str]] = {
        "log": (("a",), "logbase(a, 2.718281828459045)"),
        "log10": (("a",), "logbase(a, 10.0)"),
        "logbase": (("a", "b"), "log(a) / log(b)"),
    }
    #: What a program may call: every word, primitive or defined.
    CALLS: Tuple[str, ...] = (*PRIMITIVES, *DEFINED)
    #: The clock a program may read.
    CLOCK = ("frame", "time")
    #: The word that reads a table the program is given.
    LOOKUP = "lookup"
    #: A turn has two spellings as angles and two as a quaternion, and hosts pick by two rules.
    #: ``{(a place's part, its pick): each number by it}``, of those told by the first
    #: (``RigExpr.TURN_PICKED``), which no pick says. The angles are in the turn's order, in
    #: degrees: ``wrapped``, whose sum is less once each is wrapped to a half turn either way;
    #: ``near``, those, each then the whole turns on that stand it nearest the node's own angle
    #: (``I[3]`` to ``I[5]``), which a half turn off is left. A quaternion ``wrapped`` is the one
    #: of no negative w. Measured: 3000 turns wrapped, 1800 near.
    PICKS: Dict[Tuple[str, str], str] = {
        ("r", "wrapped"): _ANGLES + _GIVEN,
        ("r", "near"): _ANGLES + "".join(
            f"if abs({v} - I[{k}]) > 180.001:\n    {v} = {v} - floor(({v} - I[{k}]) / 360.0 + 0.5) * 360.0\n" for v, k in (("a", 3), ("b", 4), ("c", 5))
        ) + _GIVEN,
        ("q", "wrapped"): "s: float = -1.0 if I[3] < 0.0 else 1.0\nO[0] = s * I[0]\nO[1] = s * I[1]\nO[2] = s * I[2]\nO[3] = s * I[3]\n",
    }  # fmt: skip

    @classmethod
    def validate(cls, text: str, tables: Optional[Sequence[Mapping[str, Any]]] = None) -> List[str]:
        """What keeps *text* from being a program; empty where it is one. Given the
        *tables* it is carried with, each it reads is one of them, of as many axes."""
        reading = cls._read(text)
        reasons = [why for _fault, why in reading.reasons]
        for k, axes in sorted(reading.tables.items()) if tables is not None and not reasons else ():
            if k >= len(tables):
                reasons.append(f"table {k} is read and {len(tables)} are given")
            elif cls.table_axes(tables[k]) != axes:
                reasons.append(f"table {k} has {cls.table_axes(tables[k])} axes and is read at {axes}")
        return reasons

    @staticmethod
    def table_axes(table: Mapping[str, Any]) -> int:
        """How many axes *table* is read at: a table of points' ``axes``, a series'
        ``domain``."""
        return len(table.get("domain") or table.get("axes") or ())

    @classmethod
    def lookup(cls, table: Mapping[str, Any], *at: float) -> float:
        """*table*'s value at *at*, one number per axis, each axis held at its ends.

        A table is a measured curve in one of two forms:

        - Points, ``{"axes": [[point, ...], ...], "values": [...]}``: its values nested
          by its axes in order (the first outermost), a point where an axis was
          measured; read straight between its points on every axis at once.
        - A series, ``{"domain": [[low, high], ...], "terms": [...]}``: the sum of each
          term times the Chebyshev polynomial of its degree on every axis, each axis
          taken from its domain onto -1..1; its terms nested by its axes as a table's
          values are, each axis's list by degree. A smooth curve measured at Chebyshev
          points holds in few terms what points hold in many.

        Example:
            >>> RigProgram.lookup({"axes": [[0.0, 2.0]], "values": [1.0, 5.0]}, 0.5)
            2.0
            >>> RigProgram.lookup({"domain": [[0.0, 2.0]], "terms": [1.0, 2.0]}, 1.5)
            2.0
        """
        if len(at) != cls.table_axes(table):
            raise ValueError(f"a table of {cls.table_axes(table)} axes is read at {len(at)}")
        if "terms" in table:
            return cls._series(table["terms"], [cls._chebyshev(len(cls._terms_along(table["terms"], k)), cls._unit(table["domain"][k], x)) for k, x in enumerate(at)])
        axes = table["axes"]
        places = []
        for points, x in zip(axes, at):
            x = min(max(float(x), points[0]), points[-1])
            i = next((k for k in range(len(points) - 1) if x <= points[k + 1]), max(0, len(points) - 2))
            span = points[i + 1] - points[i] if len(points) > 1 else 0.0
            places.append((i, (x - points[i]) / span if span else 0.0))
        total = 0.0
        for corner in range(1 << len(places)):
            weight, held = 1.0, table["values"]
            for axis, (i, share) in enumerate(places):
                up = (corner >> axis) & 1
                if up and not share:
                    weight = 0.0
                    break
                weight *= share if up else 1.0 - share
                held = held[i + up]
            if weight:
                total += weight * float(held)
        return total

    @classmethod
    def sliced(cls, table: Mapping[str, Any], at: Mapping[int, float]) -> Dict[str, Any]:
        """*table* with each axis *at* names (``{axis: value}``) held at its value: the
        table of the axes left, equal to :meth:`lookup` of the whole wherever those hold.
        A program reads a measured curve along what moves, the rest held where the scene
        holds it.

        Raises:
            ValueError: *at* names no axis of *table*, or every axis.

        Example:
            >>> RigProgram.sliced({"axes": [[0.0, 1.0], [0.0, 2.0]], "values": [[0.0, 2.0], [1.0, 3.0]]}, {0: 0.5})
            {'axes': [[0.0, 2.0]], 'values': [0.5, 2.5]}
        """
        count = cls.table_axes(table)
        if any(not 0 <= axis < count for axis in at) or len(at) >= count:
            raise ValueError(f"a table of {count} axes holds {sorted(at)}")
        if "terms" in table:
            terms = table["terms"]
            for axis in sorted(at, reverse=True):
                weights = cls._chebyshev(len(cls._terms_along(terms, axis)), cls._unit(table["domain"][axis], at[axis]))
                terms = cls._contract(terms, axis, [(k, weight) for k, weight in enumerate(weights)])
            return {"domain": [list(d) for k, d in enumerate(table["domain"]) if k not in at], "terms": terms}
        values = table["values"]
        for axis in sorted(at, reverse=True):
            points = table["axes"][axis]
            x = min(max(float(at[axis]), points[0]), points[-1])
            i = next((k for k in range(len(points) - 1) if x <= points[k + 1]), max(0, len(points) - 2))
            span = points[i + 1] - points[i] if len(points) > 1 else 0.0
            share = (x - points[i]) / span if span else 0.0
            values = cls._contract(values, axis, [(i, 1.0 - share), *([(i + 1, share)] if share else [])])
        return {"axes": [list(p) for k, p in enumerate(table["axes"]) if k not in at], "values": values}

    @classmethod
    def _contract(cls, nested: Any, axis: int, weights: Sequence[Tuple[int, float]]) -> Any:
        """*nested* (lists by axis) with *axis* summed away by *weights* (``(index,
        weight)``)."""
        if axis == 0:
            total: Any = None
            for index, weight in weights:
                part = cls._scaled(nested[index], weight)
                total = part if total is None else cls._added(total, part)
            return total
        return [cls._contract(inner, axis - 1, weights) for inner in nested]

    @classmethod
    def _scaled(cls, nested: Any, weight: float) -> Any:
        return [cls._scaled(v, weight) for v in nested] if isinstance(nested, list) else float(nested) * weight

    @classmethod
    def _added(cls, a: Any, b: Any) -> Any:
        return [cls._added(x, y) for x, y in zip(a, b)] if isinstance(a, list) else a + b

    @staticmethod
    def _terms_along(terms: Any, axis: int) -> Any:
        """The list of *terms* along *axis*: its first at every axis before it."""
        for _ in range(axis):
            terms = terms[0]
        return terms

    @staticmethod
    def _unit(domain: Sequence[float], x: float) -> float:
        """*x* taken from *domain* onto -1..1, held at its ends."""
        low, high = float(domain[0]), float(domain[1])
        return min(max((2.0 * float(x) - low - high) / (high - low), -1.0), 1.0) if high != low else 0.0

    @staticmethod
    def _chebyshev(count: int, u: float) -> List[float]:
        """The first *count* Chebyshev polynomials at *u*."""
        out = [1.0, u][:count]
        while len(out) < count:
            out.append(2.0 * u * out[-1] - out[-2])
        return out

    @classmethod
    def _series(cls, terms: Any, polys: Sequence[Sequence[float]]) -> float:
        if not polys:
            return float(terms)
        return sum(weight * cls._series(inner, polys[1:]) for weight, inner in zip(polys[0], terms))

    @classmethod
    def inputs(cls, text: str) -> List[int]:
        """The inputs a valid program *text* reads, ``I[k]``, in order."""
        return sorted(cls._read(text).inputs)

    @classmethod
    def outputs(cls, text: str) -> List[int]:
        """The outputs a valid program *text* sets, ``O[k]``, in order."""
        return sorted(cls._read(text).outputs)

    @classmethod
    def in_units(cls, text: str, reads: Mapping[str, Tuple[float, float]]) -> str:
        """*text*, each input that *reads* names (``{"I0": (scale, offset)}``) read back out of
        another file's units: ``(what is wired in - offset) / scale``, one with the number
        *text* multiplies it by and the one it adds. What whole numbers alone come to is worked
        out as the program does (``7 / 2`` is 3) before a factor is taken into it.

        Example:
            >>> RigProgram.in_units("O[0] = I[0] * 100.0 + I[1]", {"I0": (100.0, 0.0), "I1": (100.0, 0.0)})
            'O[0] = I[0] + I[1] / 100.0'
        """
        from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr

        class Named(ast.NodeTransformer):
            def visit_Subscript(self, part: ast.Subscript) -> ast.AST:
                return ast.Name(f"I{part.slice.value}", ast.Load()) if getattr(part.value, "id", "") == "I" else part

        whole = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b, ast.Div: cls._idiv, ast.Mod: cls._imod}

        def counted(node: ast.AST) -> Optional[int]:
            """The whole number *node* comes to, where it is of whole numbers alone."""
            if isinstance(node, ast.Constant):
                return node.value if type(node.value) is int else None
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                held = counted(node.operand)
                return held if held is None or isinstance(node.op, ast.UAdd) else cls._int(-held)
            if not isinstance(node, ast.BinOp) or type(node.op) not in whole:
                return None
            a, b = counted(node.left), counted(node.right)
            if a is None or b is None or b == 0 and isinstance(node.op, (ast.Div, ast.Mod)):
                return None
            return cls._int(whole[type(node.op)](a, b))

        class Whole(ast.NodeTransformer):
            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                number = counted(node)
                return self.generic_visit(node) if number is None else ast.parse(str(number), mode="eval").body

        class Units(ast.NodeTransformer):
            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                try:  # one input times a number and one added
                    role, by, more = RigExpr.affine(ast.unparse(Named().visit(copy.deepcopy(node)))) or ("", 0.0, 0.0)
                except (ValueError, TypeError):  # words no expression has: a vector's, a turn's
                    role = ""
                if reads.get(role, (1.0, 0.0)) == (1.0, 0.0):
                    return self.generic_visit(node)
                scale, offset = reads[role]
                return ast.parse(RigExpr.reduce(f"{role} * {by / scale!r} + {more - offset * by / scale!r}").replace(role, f"I[{role[1:]}]"), mode="eval").body

            def visit_Subscript(self, part: ast.Subscript) -> ast.AST:
                scale, offset = reads.get(f"I{part.slice.value}", (1.0, 0.0)) if part.value.id == "I" else (1.0, 0.0)
                less = ast.BinOp(part, ast.Sub(), ast.Constant(float(offset))) if offset else part
                return ast.BinOp(less, ast.Div(), ast.Constant(float(scale))) if scale != 1.0 else less

        return ast.unparse(Units().visit(Whole().visit(ast.parse(text))))

    @classmethod
    def turned(cls, text: str, turns: Sequence[Tuple[Sequence[int], int, Sequence[float]]]) -> str:
        """*text*, each turn it writes whole restated through a fixed turn: each of *turns*
        ``(outputs, order, after)`` names the outputs ``(x, y, z)`` that hold the angles, in
        degrees, of one turn in rotate *order* (``RigProgramWriter.ORDERS``), and *after* a
        constant turn (a 16-number ``MaMatrix``); those outputs then hold the angles, in
        degrees and the same order, of that turn then *after*, wherever the program ends
        (its last line, or a ``return`` before it). A builder drives a joint whose bone rests
        turned from its zero (its bind) so, from where it rests.

        Example:
            >>> turned = RigProgram.turned("O[0] = I[0]\\nO[1] = 0.0\\nO[2] = 0.0", [((0, 1, 2), 0, [1.0, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1])])
            >>> round(RigProgram.run(turned, {0: 30.0})[0], 6)
            120.0
        """
        from pythontk.core_utils.engines.rig_graph.rig_program_writer import RigProgramWriter

        if not turns:
            return text
        import re

        text = ast.unparse(ast.parse(text))  # each statement on a line of its own
        names = set(re.findall(r"[A-Za-z_]\w*", text))
        held: Dict[int, str] = {}
        for outputs, _order, _after in turns:
            for k in outputs:
                name = f"kept{int(k)}"
                while name in names:
                    name += "_"
                held[int(k)] = name
                names.add(name)
        made = [int(n[1:]) for n in names if re.fullmatch(rf"[{''.join(RigProgramWriter.KINDS.values())}]\d+", n)]
        w = RigProgramWriter(first=max(made, default=0))
        for outputs, order, after in turns:
            turn = w.rotation([f"radians({held[int(k)]})" for k in outputs], int(order))
            angles = w.euler(w.mul(turn, w.constant(after)), int(order))
            for k, angle in zip(outputs, angles):
                w.out(int(k), f"degrees({angle})")
        lines = [f"{name}: float = 0.0" for name in held.values()]
        setting = re.compile(r"^(\s*)O\[(\d+)\](\s*=)")
        for line in text.split("\n"):
            found = setting.match(line)
            if found and int(found.group(2)) in held:
                line = f"{found.group(1)}{held[int(found.group(2))]}{found.group(3)}{line[found.end():]}"
            elif line.strip() == "return":
                indent = line[: line.index("return")]
                lines += [indent + turned for turned in w.lines]
            lines.append(line)
        return "\n".join(lines + w.lines)

    @classmethod
    def kind(cls, expression: str, kinds: Optional[Mapping[str, str]] = None) -> Optional[str]:
        """The type of one *expression* of the form whose locals are of *kinds*
        (``{name: type}``, each one of :data:`TYPES`); ``I[k]``, ``frame`` and ``time``
        are floats. ``None`` where it has no value on those types.

        Raises:
            ValueError: *expression* is none of the form, or a type is none of :data:`TYPES`.

        Example:
            >>> RigProgram.kind("a / 2 + min(a, 1.5)", {"a": "int"})
            'float'
        """
        given = tuple(sorted((kinds or {}).items()))
        unknown = [kind for _name, kind in given if kind not in cls.TYPES]
        if unknown:
            raise ValueError(f"{unknown[0]!r} is no type of the form")
        reading = cls._read(expression, given, "kind")
        cls._refuse(reading)
        return reading.kind

    @classmethod
    def value(cls, expression: str, values: Mapping[str, Any]) -> Any:
        """The reference value of one *expression* of the form over the locals *values*
        (``{name: number, Vec or bool}``, each of its value's type); ``None`` where it has
        no value on them (a local or the clock not given, a type it does not take) or fails.

        Raises:
            ValueError: *expression* is none of the form.
        """
        names = sorted(values)
        given = tuple((name, cls._type_of(values[name])) for name in names)
        if any(kind is None for _name, kind in given):
            return None
        reading = cls._read(expression, given, "value")
        cls._refuse(reading)
        if reading.function is None:
            return None
        try:
            return reading.function(*(values[name] for name in names))
        except (ArithmeticError, ValueError, TypeError):
            return None

    @classmethod
    def spelled_out(cls, text: str, words: Collection[str], tables: Sequence[Mapping[str, Any]] = ()) -> str:
        """*text* in numbers, vectors and the *words* of a host that has no turn and no table
        (MEL): each ``Rot`` its quaternion's parts, each defined word not among *words* its
        definition, each read of the *tables* its :meth:`lookup_expression`. *text* itself
        where it holds none of these.

        Example:
            >>> plain = RigProgram.spelled_out("r: Rot = about(Vec(0, 0, 1), I[0])\\nv: Vec = Vec(1, 0, 0) * r\\nO[0] = v.y", ["unit"])
            >>> "Rot" in plain, round(RigProgram.run(plain, {0: 0.5})[0], 6)
            (False, 0.479426)
        """
        from pythontk.core_utils.engines.rig_graph._rig_program_spelling import _RigProgramSpelling

        return _RigProgramSpelling(cls, words, tables).spelled(text)

    @classmethod
    def lookup_expression(cls, table: Mapping[str, Any], at: Sequence[str]) -> str:
        """:meth:`lookup` of *table* at the names *at*, one per axis, as an expression of
        this form's own words, for a builder that holds no table: each value weighted by
        how near its point lies on every axis (``linstep`` ramps between the points), a
        value of none left out. Equal to :meth:`lookup` everywhere.

        Example:
            >>> RigProgram.lookup_expression({"axes": [[0.0, 2.0]], "values": [1.0, 5.0]}, ["x"])
            '1.0 * (1.0 - linstep(0.0, 2.0, x)) + 5.0 * linstep(0.0, 2.0, x)'
        """
        if len(at) != cls.table_axes(table):
            raise ValueError(f"a table of {cls.table_axes(table)} axes is read at {len(at)}")
        if "terms" in table:
            return cls._series_expression(table, at)
        axes = table["axes"]

        def weights(points: Sequence[float], name: str) -> List[str]:
            ramps = [f"linstep({float(a)!r}, {float(b)!r}, {name})" for a, b in zip(points, points[1:])]
            if not ramps:
                return ["1.0"]
            inner = [f"({low} - {high})" for low, high in zip(ramps, ramps[1:])]
            return [f"(1.0 - {ramps[0]})", *inner, ramps[-1]]

        return cls._weighed(table["values"], [weights(points, name) for points, name in zip(axes, at)]) or "0.0"

    @classmethod
    def _weighed(cls, values: Any, weights: Sequence[Sequence[str]]) -> Optional[str]:
        """The sum of *values*, nested by axis, each times its weight on every axis, as an
        expression: three at once one dot product, and the sum taken in pairs, so a large
        table is few parts and shallow. ``None`` where every value is zero."""
        if len(weights) == 1:
            said = [repr(float(value)) if float(value) else None for value in values]
        else:
            rows = (cls._weighed(inner, weights[1:]) for inner in values)
            said = [None if row is None else f"({row})" for row in rows]
        terms: List[str] = []
        for k in range(0, len(said), 3):
            some = list(zip(said[k : k + 3], weights[0][k : k + 3]))
            held = [(value, weight) for value, weight in some if value is not None]
            if len(some) == 3 and len(held) > 1:
                terms.append(f"dot(Vec({', '.join(value or '0.0' for value, _ in some)}), Vec({', '.join(weight for _, weight in some)}))")
            else:
                terms += [value if weight == "1.0" else f"{value} * {weight}" for value, weight in held]
        while len(terms) > 2:
            pairs = [f"({a} + {b})" for a, b in zip(terms[::2], terms[1::2])]
            terms = pairs + terms[2 * len(pairs) :]
        return " + ".join(terms) or None

    @classmethod
    def _series_expression(cls, table: Mapping[str, Any], at: Sequence[str]) -> str:
        """A series (:meth:`lookup`) at the names *at* as an expression of the form's own
        words: each Chebyshev polynomial past the first two as ``cos(n * acos(u))``, which
        a builder that shares a value it states twice builds once."""

        def unit(domain: Sequence[float], name: str) -> str:
            low, high = float(domain[0]), float(domain[1])
            return f"clamp((2.0 * {name} - {low + high!r}) / {high - low!r}, -1.0, 1.0)"

        def poly(n: int, u: str) -> str:
            return "1.0" if n == 0 else u if n == 1 else f"cos({float(n)!r} * acos({u}))"

        polys = [[poly(n, unit(domain, name)) for n in range(len(cls._terms_along(table["terms"], axis)))] for axis, (domain, name) in enumerate(zip(table["domain"], at))]
        return cls._weighed(table["terms"], polys) or "0.0"

    @classmethod
    def run(
        cls,
        text: str,
        inputs: Mapping[int, float],
        frame: float = 0.0,
        time: float = 0.0,
        turns: Optional[int] = None,
        tables: Sequence[Mapping[str, Any]] = (),
    ) -> Optional[Dict[int, float]]:
        """``{output: value}`` of *text* on *inputs* and the *tables* it is carried with;
        ``None`` where it fails on them, or where its loops turn more than *turns* times in
        all (default :attr:`TURNS`).

        Raises:
            ValueError: *text* is no program (the first of :meth:`validate`'s reasons).
        """
        reading = cls._read(text)
        if reading.reasons:
            raise ValueError(reading.reasons[0][1])
        most, done = cls.TURNS if turns is None else turns, [0]

        def turn(goes_on: Any) -> Any:
            done[0] += 1
            if done[0] > most:
                raise ValueError("a loop without end")
            return goes_on

        out: Dict[int, float] = {}
        try:
            reading.function(inputs, out, float(frame), float(time), turn, tables)
        except (ArithmeticError, ValueError, TypeError, KeyError, IndexError):
            return None
        return out

    @staticmethod
    def _type_of(value: Any) -> Optional[str]:
        """The form's type of *value*; ``None`` for none."""
        if isinstance(value, bool):
            return "bool"
        if isinstance(value, (Vec, Rot)):
            return type(value).__name__
        return "int" if isinstance(value, int) else "float" if isinstance(value, float) else None

    @staticmethod
    def _refuse(reading: "_RigProgramInternal._Reading") -> None:
        """Raise the first of *reading*'s reasons that is a word or shape the form has not."""
        words = [why for fault, why in reading.reasons if not fault]
        if words:
            raise ValueError(words[0])

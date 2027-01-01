# !/usr/bin/python
# coding=utf-8
"""A rig graph's ``expr`` as a value: read from a host's language, its units folded in and
out, and reduced to the simplest form it computes (:class:`RigExpr`).

A host states a channel's math in its own units (one in meters and radians, another in
its scene's unit and degrees), so a builder in another host reads each variable and writes the
result through a factor and an offset. Folded in naively, the factors pile up: a driver
a builder wrote as ``(a / 0.01) * 0.01`` comes back as itself only once the two
cancel. :meth:`RigExpr.reduce` folds every constant factor and offset into the one
expression it computes, so a round trip returns the math it started with. A
computer-algebra library (``sympy``) was weighed: a dependency, and its canonical form
orders terms its own way, so a second trip would not write the text it read.

What each word computes is stated once (``rig_model.EXPR_MEANS``, and the signs here):
:meth:`RigExpr.value` runs it, numbers fold by it, and a host's driver is written and
read against it (:meth:`RigExpr.to_python`, :meth:`RigExpr.from_python`), so a word
means the same in every host or is refused.
"""

import ast
import copy
import functools
import hashlib
import itertools
import math
import operator
import re
from typing import Any, Callable, ClassVar, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_model import EXPR_MEANS, RigGraph, RigRefusal

#: ``(core, scale, offset)``: a value ``core * scale + offset``; no core is the constant offset.
_Term = Tuple[Optional[ast.AST], float, float]


class _RigExprInternal:
    """The fold: each part of an expression as ``core * scale + offset``."""

    #: A host's call that is a constant factor in the graph's grammar.
    FACTORS = {"radians": math.pi / 180.0, "degrees": 180.0 / math.pi}
    #: What a host's expression calls that gives a number whatever it is given
    #: (:meth:`RigExpr.parted`): not a root, a power or a remainder.
    _SURE = frozenset(("abs", "min", "max", "clamp", "floor", "ceil", "trunc", "round", "sin", "cos", "tan", "atan", "atan2", "lerp", *FACTORS))
    #: A host's name that is a number, and a call that is one of the grammar's words or a few.
    NUMBERS = {"pi": math.pi, "tau": math.tau, "e": math.e}
    SPOKEN = {
        "fabs": (("x",), "abs(x)"),
        "int": (("x",), "trunc(x)"),
        "log10": (("x",), "log(x) / 2.302585092994046"),
        "hypot": (("x", "y"), "sqrt(x ** 2 + y ** 2)"),
    }
    #: A folded number this near one of fewer digits is that one: ``0.01 / 0.01 * 100 * 0.01``
    #: is 1, while a factor such as ``pi / 180`` keeps every digit.
    DIGITS, NEAR = 10, 1e-12
    #: Two offsets that leave less than this share of the larger undo each other, and two
    #: factors that come this near to one: a host that holds a number in single precision gives
    #: it back no nearer than that (a joint's rest, put into a driver on its way in and taken
    #: out on its way home).
    UNDONE = 5e-7
    #: What each sign computes: a remainder takes its dividend's sign, a floored quotient
    #: is the floor of the quotient (``rig_model.EXPR_MEANS`` states the rest).
    SIGNS: Dict[type, Callable[[float, float], float]] = {
        ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Mod: math.fmod, ast.FloorDiv: lambda a, b: float(math.floor(a / b)), ast.Pow: math.pow,
    }  # fmt: skip
    COMPARES: Dict[type, Callable[[float, float], bool]] = {
        ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    }  # fmt: skip

    @classmethod
    def _value(cls, node: ast.AST, values: Mapping[str, float]) -> float:
        """What *node* computes on *values* (:meth:`_run`)."""
        return cls._run(node)(values)

    @classmethod
    def _run(cls, node: ast.AST) -> Callable[[Mapping[str, float]], float]:
        """*node* as a function of its variables' values, each word as the grammar means it;
        a choice computes the side it picks alone.

        Raises, when it is run:
            ArithmeticError, ValueError: It has no real value there (a quotient by nothing,
                a root of a negative), or says what the grammar does not.
        """
        run = cls._run
        if isinstance(node, ast.Constant):
            number = float(node.value)
            return lambda _values: number
        if isinstance(node, ast.Name):
            name = node.id
            return lambda values: float(values[name])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd, ast.Not)):
            held = run(node.operand)
            if isinstance(node.op, ast.Not):
                return lambda values: float(not held(values))
            return (lambda values: -held(values)) if isinstance(node.op, ast.USub) else held
        if isinstance(node, ast.BoolOp):
            sides, joined = [run(side) for side in node.values], all if isinstance(node.op, ast.And) else any
            return lambda values: float(joined(side(values) for side in sides))
        if isinstance(node, ast.BinOp) and type(node.op) in cls.SIGNS:
            sign, left, right = cls.SIGNS[type(node.op)], run(node.left), run(node.right)
            return lambda values: float(sign(left(values), right(values)))
        if isinstance(node, ast.Compare):
            sides, tests = [run(side) for side in (node.left, *node.comparators)], [cls.COMPARES[type(op)] for op in node.ops]

            def compared(values: Mapping[str, float]) -> float:
                held = [side(values) for side in sides]
                return float(all(test(a, b) for test, a, b in zip(tests, held, held[1:])))

            return compared
        word = getattr(getattr(node, "func", None), "id", None)
        if word == "select" and len(node.args) == 3:
            test, one, other = map(run, node.args)
            return lambda values: one(values) if test(values) else other(values)
        if word == "keyed" and len(node.args) == 2 and isinstance(node.args[0], ast.Name):
            curve, at = node.args[0].id, run(node.args[1])
            return lambda values: float(EXPR_MEANS[word](values[curve], at(values)))
        if word in EXPR_MEANS:
            means, args = EXPR_MEANS[word], [run(arg) for arg in node.args]
            return lambda values: float(means(*(arg(values) for arg in args)))

        def unsaid(_values: Mapping[str, float]) -> float:
            raise ValueError(f"{type(node).__name__} is no word of an expression")

        return unsaid

    @classmethod
    def _number(cls, node: ast.AST) -> Optional[float]:
        """The number *node* is, however it is written (``-1.0``, ``2 * 3``); ``None`` for more."""
        core, _scale, offset = cls._fold(node)
        return offset if core is None else None

    @classmethod
    def _clean(cls, value: float) -> float:
        rounded = float(f"{value:.{cls.DIGITS}g}")
        held = rounded if abs(rounded - value) <= cls.NEAR * abs(value) else value
        return 0.0 if held == 0.0 else held

    @classmethod
    def _plus(cls, a: float, b: float) -> float:
        """Offset *a* and *b*, none where one undoes the other (:attr:`UNDONE`)."""
        total = a + b
        return 0.0 if abs(total) < cls.UNDONE * max(abs(a), abs(b)) else total

    @classmethod
    def _whole(cls, factor: float, was: float) -> float:
        """What factor *was* came to by another, 1 where the two undo each other (:attr:`UNDONE`)."""
        return math.copysign(1.0, factor) if abs(was) != 1.0 and abs(abs(factor) - 1.0) < cls.UNDONE else factor

    @staticmethod
    def _same(a: ast.AST, b: ast.AST) -> bool:
        return ast.dump(a) == ast.dump(b)

    #: What each part of the expression being folded says and comes to (:meth:`_fold`): ``({its number: (it, its
    #: word)}, {a word: its fold})``; None between two.
    _FOLDED: ClassVar[Optional[Tuple[Dict[int, Tuple[Any, str]], Dict[str, _Term]]]] = None

    @classmethod
    def _fold(cls, node: ast.AST) -> _Term:
        """*node* as a value ``core * scale + offset``, each thing it says folded once however often it does:
        a turn told in one expression says the size of its axes at every place it needs it."""
        held = _RigExprInternal._FOLDED
        if held is None:
            _RigExprInternal._FOLDED = {}, {}
            try:
                return cls._fold(node)
            finally:
                _RigExprInternal._FOLDED = None
        word = cls._word(node)
        if word not in held[1]:
            held[1][word] = cls._folded(node)
        return held[1][word]

    @classmethod
    def _word(cls, node: Any) -> str:
        """What *node* says, in one word: that of any other that says the same."""
        if not isinstance(node, ast.AST):
            return repr(node) if not isinstance(node, list) else "".join(("[", *map(cls._word, node), "]"))
        words, down = _RigExprInternal._FOLDED[0], [node]
        while isinstance(down[-1], ast.BinOp) and id(down[-1]) not in words:  # a sum of any length hangs down its left side
            down.append(down[-1].left)
        for part in reversed(down):
            if id(part) not in words:
                said = "|".join((type(part).__name__, *(cls._word(getattr(part, name, None)) for name in part._fields)))
                words[id(part)] = part, hashlib.md5(said.encode("utf-8")).hexdigest() if len(said) > 40 else said
        return words[id(node)][1]

    @classmethod
    def _folded(cls, node: ast.AST) -> _Term:
        """:meth:`_fold` of *node*, worked out."""
        if isinstance(node, ast.Expression):
            return cls._fold(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return None, 0.0, float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            core, scale, offset = cls._fold(node.operand)
            way = -1.0 if isinstance(node.op, ast.USub) else 1.0
            return core, way * scale, way * offset
        if cls._is_sum(node):
            return cls._fold_sum(node)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Mult, ast.Div)):
            return cls._fold_binary(node)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "select" and len(node.args) == 3:
            test = cls._emit(cls._fold(node.args[0]))
            if isinstance(test, ast.Constant):  # a settled test: the value it picks
                return cls._fold(node.args[1] if test.value else node.args[2])
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in cls.FACTORS and len(node.args) == 1:
            core, scale, offset = cls._fold(node.args[0])
            factor = cls.FACTORS[node.func.id]
            return core, scale * factor, offset * factor
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "sqrt" and len(node.args) == 1:
            squares, size = cls._sized(node.args[0])
            if size != 1.0:
                return cls._rebuilt(ast.Call(func=node.func, args=[squares], keywords=[])), size, 0.0
        rebuilt = cls._rebuilt(node)
        if isinstance(rebuilt, ast.Constant):
            return None, 0.0, float(rebuilt.value)
        return rebuilt, 1.0, 0.0

    @classmethod
    def _sized(cls, squares: ast.AST) -> Tuple[ast.AST, float]:
        """A sum of *squares* without the size each is taken at, and that size: ``(a * 2) ** 2 +
        (b * 2) ** 2`` is ``a ** 2 + b ** 2`` at 2 (how far apart two points are, in another
        unit); as it is, at 1, where they share none."""
        first, spine = cls._spine(squares)
        bases = [cls._fold(part.left) for part in (first, *(part for way, part in spine if way > 0.0)) if isinstance(part, ast.BinOp) and isinstance(part.op, ast.Pow) and cls._number(part.right) == 2.0]
        size = abs(cls._clean(bases[0][1])) if len(bases) == len(spine) + 1 else 1.0
        if size in (0.0, 1.0) or any(core is None or abs(cls._clean(scale)) != size for core, scale, _offset in bases):
            return squares, 1.0
        taken = [ast.BinOp(cls._emit((core, scale / size, offset / size)), ast.Pow(), ast.Constant(2.0)) for core, scale, offset in bases]
        return functools.reduce(lambda a, b: ast.BinOp(a, ast.Add(), b), taken), size

    @staticmethod
    def _is_sum(node: ast.AST) -> bool:
        return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub))

    @staticmethod
    def _spine(node: ast.AST) -> Tuple[ast.AST, List[Tuple[float, ast.AST]]]:
        """A sum ``t0 + t1 - t2 ...`` as its first term and each next one with its sign,
        read down its left side without nesting."""
        spine: List[Tuple[float, ast.AST]] = []
        while _RigExprInternal._is_sum(node):
            spine.append((1.0 if isinstance(node.op, ast.Add) else -1.0, node.right))
            node = node.left
        return node, spine[::-1]

    @classmethod
    def _fold_sum(cls, node: ast.BinOp) -> _Term:
        """A sum folded as its chain of additions folds, one addition after another, its
        terms held by their words: a term taken twice is taken once, by the two factors; a
        term whose factor comes to nothing leaves (and comes back last); and the sum so
        far is read again as written (:meth:`_reread`) before each next term, each term
        once for each change to it."""
        first, spine = cls._spine(node)
        term = cls._fold(first)
        held, more = cls._parts(term)
        offset = term[2]
        kept: Dict[str, List[Any]] = {}
        unread: Dict[str, None] = {}
        for at, (way, part) in enumerate(spine):
            checked: List[str] = []
            if at and len(kept) > 1:
                plus, kept, checked = cls._reread(kept, unread)
                more, unread = more + plus, {}
            right = cls._fold(part)
            given, plus = cls._parts(right)
            offset = cls._plus(offset + more, way * (right[2] + plus))
            merged: List[str] = []
            for core, size in held + [(core, way * size) for core, size in given]:
                key = cls._word(core)
                if key in kept:
                    kept[key][1] += size
                else:
                    kept[key] = [core, size]
                merged.append(key)
            held, more = [], 0.0
            for key in checked + merged:
                if key in kept and cls._clean(kept[key][1]) == 0.0:
                    del kept[key]
            unread.update((key, None) for key in merged if key in kept)
        terms = [(core, size) for core, size in kept.values()]
        if not terms:
            return None, 0.0, offset
        if len(terms) == 1:
            return terms[0][0], terms[0][1], offset
        shared = cls._clean(terms[0][1])  # the factor every term takes, taken once (the first's sign with it)
        if abs(shared) != 1.0 and all(abs(cls._clean(size)) == abs(shared) for _core, size in terms):
            return cls._summed([(core, size / shared) for core, size in terms]), shared, offset
        return cls._summed(terms), 1.0, offset

    @classmethod
    def _reread(cls, kept: Dict[str, List[Any]], unread: Mapping[str, None]) -> Tuple[float, Dict[str, List[Any]], List[str]]:
        """*kept* as the sum written of it reads again: each of the terms *unread* folded
        from how it is written (a zero factor in it then leaves; a sign it takes goes into
        a sum it holds). The number the terms come to besides, the terms, and those read."""
        plus, read, moved = 0.0, [], False
        for key in [key for key in unread if key in kept]:
            again, size, offset = cls._fold(cls._emit((kept[key][0], kept[key][1], 0.0)))
            plus += offset
            if again is None:
                kept[key][1] = 0.0
            else:
                kept[key] = [again, size]
                moved = moved or cls._word(again) != key
            read.append(key)
        if not moved:
            return plus, kept, read
        merged: Dict[str, List[Any]] = {}  # a term read again as another: merged again, in order
        for core, size in kept.values():
            key = cls._word(core)
            if key in merged:
                merged[key][1] += size
            else:
                merged[key] = [core, size]
        return plus, merged, list(merged)

    @classmethod
    def _fold_binary(cls, node: ast.BinOp) -> _Term:
        left, right = cls._fold(node.left), cls._fold(node.right)
        (lc, ls, lo), (rc, rs, ro) = left, right
        if isinstance(node.op, ast.Mult):
            if rc is None:
                return lc, cls._whole(ls * ro, ls), lo * ro
            if lc is None:
                return rc, cls._whole(rs * lo, rs), ro * lo
        elif rc is None and ro != 0.0:  # a division by a constant is a factor
            return lc, cls._whole(ls / ro, ls), lo / ro
        return ast.BinOp(cls._emit(left), node.op, cls._emit(right)), 1.0, 0.0

    @classmethod
    def _rebuilt(cls, node: ast.AST) -> ast.AST:
        """*node* with each part reduced; one of constants alone is its value, where it has one."""
        if isinstance(node, ast.Call):
            call = ast.Call(func=node.func, args=[cls._emit(cls._fold(arg)) for arg in node.args], keywords=[])
            if call.args and all(isinstance(arg, ast.Constant) for arg in call.args):
                try:
                    return ast.Constant(float(cls._value(call, {})))
                except (ArithmeticError, ValueError, KeyError, TypeError):  # no real value, or a word of the target's: as written
                    pass
            return call
        if isinstance(node, ast.Compare):
            left, rest = cls._emit(cls._fold(node.left)), [cls._emit(cls._fold(part)) for part in node.comparators]
            if isinstance(left, ast.Constant) and all(isinstance(part, ast.Constant) for part in rest):
                return ast.Constant(cls._value(ast.Compare(left, node.ops, rest), {}))
            return ast.Compare(left, node.ops, rest)
        if isinstance(node, ast.BoolOp):
            sides = [cls._emit(cls._fold(side)) for side in node.values]
            joined = ast.BoolOp(node.op, sides)
            return ast.Constant(cls._value(joined, {})) if all(isinstance(side, ast.Constant) for side in sides) else joined
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            held = cls._emit(cls._fold(node.operand))
            return ast.Constant(float(not held.value)) if isinstance(held, ast.Constant) else ast.UnaryOp(ast.Not(), held)
        if isinstance(node, ast.BinOp):
            left, right = cls._emit(cls._fold(node.left)), cls._emit(cls._fold(node.right))
            if isinstance(left, ast.Constant) and isinstance(right, ast.Constant):
                try:
                    return ast.Constant(cls._value(ast.BinOp(left, node.op, right), {}))
                except (ArithmeticError, ValueError):  # no real value: as written
                    pass
            if isinstance(node.op, ast.FloorDiv):  # one way to write it: the floor of the quotient
                quotient = cls._emit(cls._fold(ast.BinOp(node.left, ast.Div(), node.right)))
                return ast.Call(func=ast.Name("floor", ast.Load()), args=[quotient], keywords=[])
            if isinstance(node.op, ast.Pow) and isinstance(left, ast.Constant) and left.value < 0.0:
                left = ast.UnaryOp(ast.USub(), ast.Constant(-left.value))  # ``-2.0 ** a`` reads as ``-(2.0 ** a)``
            return ast.BinOp(left, node.op, right)
        return node

    @staticmethod
    def _holds(node: ast.AST) -> bool:
        """Whether *node* is 1 or 0 by what it is: a comparison, or one or more of them joined."""
        return isinstance(node, (ast.Compare, ast.BoolOp)) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)

    @classmethod
    def _joined(cls, node: ast.BoolOp) -> ast.BoolOp:
        """*node*, an ``and`` or an ``or``, with each number in it as whether it is not 0: 1 or 0
        in every language, where a Python gives one of its sides."""
        sides = [side if cls._holds(side) else ast.Compare(side, [ast.NotEq()], [ast.Constant(0.0)]) for side in node.values]
        return ast.BoolOp(node.op, sides)

    @classmethod
    def _parts(cls, term: _Term) -> Tuple[List[Tuple[ast.AST, float]], float]:
        """A folded value's terms, each with its factor, and the number a sum among them
        holds besides its offset: a sum's each, else its one, none for a number."""
        core, scale, _offset = term
        if core is None or scale == 0.0:
            return [], 0.0
        if not cls._is_sum(core):
            return [(core, scale)], 0.0
        terms = cls._terms(core)
        return [(part, size * scale) for part, size in terms if part is not None], sum(size * scale for part, size in terms if part is None)

    @classmethod
    def _terms(cls, core: ast.AST) -> List[Tuple[ast.AST, float]]:
        """*core*, a sum, as its terms, each with the factor it is taken by."""
        first, spine = cls._spine(core)
        part, size, offset = cls._fold(first)
        terms = [(part, size)] + ([(None, offset)] if offset else [])
        for way, right in spine:
            terms += [(part, way * size) for part, size in cls._terms(right)]
        return terms

    @classmethod
    def _summed(cls, terms: List[Tuple[ast.AST, float]]) -> ast.AST:
        out = cls._emit((terms[0][0], terms[0][1], 0.0))
        for part, size in terms[1:]:
            op = ast.Add() if size > 0.0 else ast.Sub()
            out = ast.BinOp(out, op, cls._emit((part, abs(size), 0.0)))
        return out

    @classmethod
    def _spread(cls, core: ast.AST, scale: float) -> Optional[ast.AST]:
        """*core* (a sum) times *scale* as a sum of the terms each times it, where that takes
        fewer factors: the form a second reading leaves as it is."""
        terms = cls._terms(core)
        if len(terms) < 2 or any(part is None for part, _size in terms):  # a number in it: as it is
            return None
        factors = lambda sizes: sum(abs(cls._clean(size)) != 1.0 for size in sizes)  # noqa: E731
        if factors([size * scale for _part, size in terms]) >= factors([size for _part, size in terms]) + 1:
            return None
        return cls._summed([(part, size * scale) for part, size in terms])

    @classmethod
    def _emit(cls, term: _Term) -> ast.AST:
        core, scale, offset = term
        scale, offset = cls._clean(scale), cls._clean(offset)
        if core is None or scale == 0.0:
            return ast.Constant(offset)
        if abs(scale) != 1.0 and cls._is_sum(core):
            spread = cls._spread(core, scale)
            if spread is not None:
                core, scale = spread, 1.0
        size = abs(scale)
        out = core if size == 1.0 else ast.BinOp(core, ast.Mult(), ast.Constant(size))
        if offset and scale < 0.0 and offset > 0.0:  # ``1 - a``: what a reverse computes
            return ast.BinOp(ast.Constant(offset), ast.Sub(), out)
        if scale < 0.0:
            out = ast.UnaryOp(ast.USub(), out) if size == 1.0 else ast.BinOp(core, ast.Mult(), ast.Constant(scale))
        if offset:
            out = ast.BinOp(out, ast.Add() if offset > 0 else ast.Sub(), ast.Constant(abs(offset)))
        return out


class RigExpr(_RigExprInternal):
    """A rig graph's restricted expression (``RigGraph.validate_expression``) as a value.

    Example:
        >>> RigExpr.reduce("radians(spin * -2.5) * 57.29577951308232")
        'spin * -2.5'
        >>> RigExpr.affine("(a * 0.01) / 0.01 + 3")
        ('a', 1.0, 3.0)
    """

    #: A turn has two spellings in one order, the outer angles a half turn on and the middle
    #: one mirrored, and a host gives the one whose angles sum to less: one counts the twin
    #: as it comes (each outer angle plus a half turn), another wrapped to a half turn either
    #: way. Each angle by the first rule, of any turn told by the second: ``i``, ``j``, ``k`` in
    #: radians, in the turn's order. A twin's outer angle of none was counted from the half turn
    #: back, and a half turn itself is told forward or back by ``HALF``, ``pi`` or ``-pi``
    #: (:meth:`turn_picked`): both through the noise of a host's singles, which grows as the
    #: middle angle nears a quarter turn, up to 4e-7 over its cosine: 1e-5 over that counts as
    #: none, and over .01 where it is less.
    _EITHER: ClassVar[Tuple[str, ...]] = (
        "(i if (i+HALF)*HALF*max(cos(j),.01)>3e-5 else i+2*HALF) if abs(j)<1.570797 else i if TWIN else i+HALF if i*HALF*min(cos(j),-.01)>-3e-5 else i-HALF",
        "j if abs(j)<1.570797 else (j if j>0 else j+2*pi) if TWIN else (pi if j>0 else -pi)-j",
        "(k if (k+HALF)*HALF*max(cos(j),.01)>3e-5 else k+2*HALF) if abs(j)<1.570797 else k if TWIN else k+HALF if k*HALF*min(cos(j),-.01)>-3e-5 else k-HALF",
    )
    _PICKED: ClassVar[Tuple[str, ...]] = tuple(text.replace("TWIN", "min(i,k)*min(cos(j),-.01)<1e-5 and i+k<1.57079+max(pi-j,0)*(j>0)") for text in _EITHER)
    #: Those words, each half turn told forward.
    TURN_PICKED: ClassVar[Tuple[str, ...]] = tuple(words.replace("HALF", "pi") for words in _PICKED)
    #: The spelling of the same turn whose middle angle is a quarter turn at most (``MaMatrix.euler``):
    #: those words with no twin (:meth:`turn_within`).
    _WITHIN: ClassVar[Tuple[str, ...]] = tuple(re.sub(r"(?<=1.570797 else ).* if TWIN else ", "", text) for text in _EITHER)
    #: The spelling of the same turn whose angles stand nearest ``l``, ``m`` and ``n``, by the
    #: least sum of how far each does, each to the turn round nearest its own
    #: (``MaMatrix.nearest``, to the first power). One a half turn off stands ahead of it, and of
    #: two sets alike far it is the one whose middle angle is a quarter turn at most: both to a
    #: hair, ``1e-5``, for a host that counts in singles; and where the middle one is a quarter
    #: turn, and the last none, the other is not asked. An angle that host counts the other
    #: way stands behind: that hair turned round.
    TURN_NEAREST: ClassVar[Tuple[str, ...]] = tuple(
        f"{near}+fmod({text}-{near}+1001*pi-1e-5,2*pi)-pi+1e-5".replace("TWIN", "2*(acos(cos(i-l))+acos(cos(k-n)))+acos(cos(j-m))+acos(cos(j+m))>3*pi+cos(j)*1e-4 and abs(cos(j))>2e-6")
        for near, text in (("l", "i+(pi if TWIN else 0)"), ("m", "(pi-j if TWIN else j)"), ("n", "k+(pi if TWIN else 0)"))
    )
    #: The parts of a place from the numbers of its matrix, ``a`` to ``i`` by rows, as a graph's
    #: ``place`` tells them (``MaMatrix.upright``): the turn as XYZ angles in radians (``rx``), the size
    #: (``sx``) and the shear (``hx``). The x axis keeps its way and the y axis its side of it,
    #: each on what is left of the ones before it, and a mirrored one has its z size negative.
    #: Of a place that leans by an uneven size, a host's own parts are others.
    SPLIT: ClassVar[Dict[str, str]] = {
        name: functools.reduce(lambda text, part: text.replace(*part), (
            ("AREA", "sqrt(LONG * (d * d + e * e + f * f) - ONE * ONE)"),
            ("BULK", "(a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g))"),
            ("LONG", "(a * a + b * b + c * c)"), ("ONE", "(a * d + b * e + c * f)"), ("TWO", "(a * g + b * h + c * i)"),
        ), said)
        for name, said in (
            ("rx", "atan2((f * LONG - c * ONE) / sqrt(LONG), a * e - b * d)"), ("ry", "atan2(-c, sqrt(a * a + b * b))"), ("rz", "atan2(b, a)"),
            ("sx", "sqrt(LONG)"), ("sy", "AREA / sqrt(LONG)"), ("sz", "BULK / AREA"),
            ("hx", "ONE / AREA"), ("hy", "TWO * AREA / (sqrt(LONG) * BULK)"), ("hz", "((d * g + e * h + f * i) - ONE * TWO / LONG) * sqrt(LONG) / BULK"),
        )
    }  # fmt: skip

    @classmethod
    def half_turn(cls, order: str, halves: Optional[Mapping[str, float]] = None, axis: str = "") -> int:
        """Which way an outer half turn about *axis* of a turn in *order* (``"zxy"``) is told, 1
        forward or -1 back, as *halves* says by that axis (a record's ``half_turns``), for a host
        that counts in singles cannot tell: the source goes by the last digit of its doubles.
        Unsaid, as it tells one made of angles of none: forward in ``xyz``, ``yzx`` and ``zxy``,
        back in the others."""
        return int((halves or {}).get(axis) or (1 if order in ("xyz", "yzx", "zxy") else -1))

    @classmethod
    def turn_picked(cls, order: str, halves: Optional[Mapping[str, float]] = None) -> Tuple[str, ...]:
        """:attr:`TURN_PICKED` of a turn in *order*, its half turns told as *halves* says
        (:meth:`half_turn`).

        Example:
            >>> RigExpr.turn_picked("xyz", {"z": -1})[2][:40]
            '(k if (k+-pi)*-pi*max(cos(j),.01)>3e-5 e'
        """
        return cls._halved(cls._PICKED, order, halves)

    @classmethod
    def turn_within(cls, order: str, halves: Optional[Mapping[str, float]] = None) -> Tuple[str, ...]:
        """Each angle of a turn in *order*, told as :attr:`TURN_PICKED` has it, by the set whose middle one
        is a quarter turn at most, its half turns told as *halves* says (:meth:`half_turn`).

        Example:
            >>> RigExpr.turn_within("xyz")[1]
            'j if abs(j)<1.570797 else (pi if j>0 else -pi)-j'
        """
        return cls._halved(cls._WITHIN, order, halves)

    @classmethod
    def _halved(cls, spelled: Sequence[str], order: str, halves: Optional[Mapping[str, float]]) -> Tuple[str, ...]:
        """The three words *spelled*, each ``HALF`` as :meth:`half_turn` tells it by its axis."""
        return tuple(words.replace("HALF", "pi" if cls.half_turn(order, halves, axis) > 0 else "-pi") for axis, words in zip(order, spelled))

    @classmethod
    def reduce(cls, expr: str) -> str:
        """*expr* with every constant factor and offset folded: what it computes, simplest."""
        return cls._spelled(cls._emit(cls._fold(ast.parse(expr, mode="eval"))))

    @classmethod
    def _spelled(cls, node: ast.AST) -> str:
        """*node* as ``ast.unparse`` writes it, a sum's terms written one after another
        rather than nested, so a sum of any length is written."""

        def own(part: Any) -> Any:
            """*part* with a node for each place one is held at (:meth:`_fold`): ``unparse`` tells by the node where brackets go."""
            if isinstance(part, ast.expr):
                return type(part)(**{name: own(held) for name, held in ast.iter_fields(part)})
            return list(map(own, part)) if isinstance(part, list) else part

        first, spine = cls._spine(node)
        if not spine:
            return ast.unparse(own(node))
        hole = ast.Name("_", ast.Load())
        text = ast.unparse(ast.BinOp(own(first), ast.Add(), hole))[: -len(" + _")]
        for way, part in spine:
            text += ast.unparse(ast.BinOp(hole, ast.Add() if way > 0 else ast.Sub(), own(part)))[len("_") :]
        return text

    @staticmethod
    def mean_size(x: str, y: str, z: str) -> str:
        """The one size that makes of a thing what its three do, as an expression over *x*, *y* and *z*: the
        cube root of the volume they give a cube of one, below nothing where they mirror it.

        Example:
            >>> [round(RigExpr.value(RigExpr.mean_size("a", "b", "c"), {"a": a, "b": 1.0, "c": 8.0}), 6) for a in (1.0, -1.0, 0.0)]
            [2.0, -2.0, 0.0]
        """
        whole = f"{x} * {y} * {z}"
        return RigExpr.reduce(f"select({whole} < 0.0, -1.0, 1.0) * abs({whole}) ** (1.0 / 3.0)")

    @classmethod
    def mean_sizes(cls, expr: str) -> List[Tuple[str, str, str]]:
        """The three names of each :meth:`mean_size` that *expr* works out.

        Example:
            >>> RigExpr.mean_sizes(RigExpr.mean_size("a", "b", "c") + " * 2.0 + d")
            [('a', 'b', 'c')]
        """
        said = ast.unparse(ast.parse(expr, mode="eval"))
        found = dict.fromkeys(re.findall(r"abs\((\w+) \* (\w+) \* (\w+)\)", said))
        return [names for names in found if cls.swapped(said, cls.mean_size(*names), "mean") != said]

    @staticmethod
    def swapped(text: str, form: str, name: str) -> str:
        """*text*, each part of it that says *form* said *name*; *text* itself where none does,
        and where it is no expression.

        Example:
            >>> RigExpr.swapped("2 * min(a, b) + a", "min(a, b)", "a"), RigExpr.swapped("a+b", "c", "a")
            ('2 * a + a', 'a+b')
        """
        said, found = ast.dump(ast.parse(form, mode="eval").body), []

        class Swap(ast.NodeTransformer):
            def visit(self, node: ast.AST) -> ast.AST:
                if isinstance(node, ast.expr) and ast.dump(node) == said:
                    found.append(node)
                    return ast.Name(id=name, ctx=ast.Load())
                return self.generic_visit(node)

        try:
            out = Swap().visit(ast.parse(text, mode="eval"))
        except SyntaxError:
            return text
        return ast.unparse(out) if found else text

    @classmethod
    def affine(cls, expr: str) -> Optional[Tuple[str, float, float]]:
        """``(variable, scale, offset)`` where *expr* is ``variable * scale + offset``, a
        constant's ``("", 0.0, value)``; ``None`` for anything else."""
        core, scale, offset = cls._fold(ast.parse(expr, mode="eval"))
        scale, offset = cls._clean(scale), cls._clean(offset)
        if core is None or scale == 0.0:
            return "", 0.0, offset
        return (core.id, scale, offset) if isinstance(core, ast.Name) else None

    @classmethod
    def linear(cls, expr: str) -> Optional[Tuple[Dict[str, float], float]]:
        """``({variable: factor}, offset)`` where *expr* is a sum of its variables, each times
        a constant, plus a constant; ``None`` for anything else.

        Example:
            >>> RigExpr.linear("2 * (a + (b - a) * 0.25) + 1")
            ({'a': 1.5, 'b': 0.5}, 1.0)
        """
        term = cls._fold(ast.parse(expr, mode="eval"))
        parts, more = cls._parts(term)
        factors: Dict[str, float] = {}
        for core, size in parts:
            if not isinstance(core, ast.Name):
                return None
            factors[core.id] = factors.get(core.id, 0.0) + size
        kept = {name: cls._clean(size) for name, size in factors.items()}
        return {name: size for name, size in kept.items() if size != 0.0}, cls._clean(term[2] + more)

    @classmethod
    def through(cls, expr: str, reads: Mapping[str, Tuple[float, float]], gives: Tuple[float, float] = (1.0, 0.0), near: float = 0.0) -> str:
        """*expr* read in other units: each variable ``v`` it reads stands for
        ``(v - offset) / scale`` of *reads*' ``{v: (scale, offset)}`` (what the new units hold
        for the old value), and its value is written ``value * scale + offset`` of *gives*;
        then reduced (:meth:`reduce`). Three sizes in one unit give the one they make in it too
        (:meth:`mean_size`), told there once. An offset of *gives* that the one *expr* has undoes to within
        *near* leaves none: what a host's precision keeps of a place told far from where it counts from.

        Example:
            >>> RigExpr.through("a * 2", {"a": (100.0, 0.0)}, (100.0, 0.0))
            'a * 2.0'
            >>> RigExpr.through("a - 17.35368", {}, (1.0, 17.35365), 1e-4)
            'a'
        """
        reads, means = dict(reads), {}
        for names in cls.mean_sizes(expr):
            ways = {tuple(map(float, reads.get(name, (1.0, 0.0)))) for name in names}
            if len(ways) == 1 and min(ways)[0] > 0.0 and not min(ways)[1]:
                held = "_".join(("mean", *names))
                means[held] = cls.mean_size(*names)
                expr, reads[held] = cls.swapped(expr, means[held], held), min(ways)

        class Read(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                if node.id not in reads:
                    return node
                scale, offset = map(float, reads[node.id])  # a host's own number type prints as a call
                held = ast.BinOp(node, ast.Sub(), ast.Constant(offset)) if offset else node
                return ast.BinOp(held, ast.Div(), ast.Constant(scale)) if scale != 1.0 else held

        tree = Read().visit(ast.parse(expr, mode="eval"))
        scale, offset = map(float, gives)
        body = ast.BinOp(ast.BinOp(tree.body, ast.Mult(), ast.Constant(scale)), ast.Add(), ast.Constant(offset))
        core, scale, left = cls._fold(ast.parse(ast.unparse(body), mode="eval"))
        text = cls._spelled(cls._emit((core, scale, 0.0 if offset and core is not None and abs(left) < near else left)))
        return cls.inlined(text, {held: f"({mean})" for held, mean in means.items()}) if means else text

    @classmethod
    def in_unit(cls, op: str, params: Mapping[str, Any], gives: Tuple[float, float]) -> Dict[str, Any]:
        """The *params* of a ``channel`` record of *op* (a ``linear``, a ``curve`` or an
        ``expr``) whose value is told in another unit: ``value * scale + offset`` of *gives*.
        A key's slopes turn with its values, their angles over the driver as they were told.

        Example:
            >>> RigExpr.in_unit("linear", {"scale": 2.0, "offset": 1.0}, (0.5, 0.0))
            {'scale': 1.0, 'offset': 0.5}
        """
        scale, offset = map(float, gives)
        said = dict(params)
        if (scale, offset) == (1.0, 0.0):
            return said
        if op == "linear":
            said.update(scale=float(said.get("scale", 1.0)) * scale, offset=float(said.get("offset", 0.0)) * scale + offset)
        elif op == "curve":
            turned = lambda angle: math.degrees(math.atan(math.tan(math.radians(angle)) * scale))  # noqa: E731
            said["points"] = [[x, y * scale + offset, *map(turned, slopes)] for x, y, *slopes in said.get("points") or ()]
        elif op == "expr":
            said["expr"] = cls.through(str(said["expr"]), {}, (scale, offset))
        else:
            raise ValueError(f"channel/{op} is told in no other unit")
        return said

    @classmethod
    def over_unit(cls, params: Mapping[str, Any], reads: Tuple[float, float]) -> Dict[str, Any]:
        """The *params* of a ``curve`` whose driver is told in another unit: ``driver * scale +
        offset`` of *reads*. Each key's slopes turn against that, and a driver that runs the
        other way there has its keys, and what the curve does past them, in its own order.

        Example:
            >>> RigExpr.over_unit({"points": [[0.0, 0.0], [2.0, 1.0]], "post": "linear"}, (-1.0, 0.0))
            {'points': [[-2.0, 1.0], [0.0, 0.0]], 'pre': 'linear'}
        """
        scale, offset = map(float, reads)
        said = params.copy()
        if (scale, offset) == (1.0, 0.0):
            return said
        turned = lambda angle: math.degrees(math.atan(math.tan(math.radians(angle)) / scale))  # noqa: E731
        points = [[x * scale + offset, y, *map(turned, slopes)] for x, y, *slopes in said.get("points") or ()]
        if scale < 0.0:
            points = [[x, y, *reversed(slopes)] for x, y, *slopes in reversed(points)]
            past = {"pre": said.pop("post", None), "post": said.pop("pre", None)}
            said.update((side, end) for side, end in past.items() if end is not None)
        said["points"] = points
        return said

    #: What each word of the grammar computes (``rig_model.EXPR_MEANS``).
    MEANS: Mapping[str, Callable[..., float]] = EXPR_MEANS
    #: A word a host's language may lack, stated once over the others: ``{word: (its
    #: parameters, the expression it is)}``, what a builder with no like of it writes
    #: (:meth:`restated`).
    RESTATED: Dict[str, Tuple[Tuple[str, ...], str]] = {
        "lerp": (("a", "b", "t"), "a + (b - a) * t"),
        "remap": (("x", "low", "high", "a", "b"), "select(low == high, a, lerp(a, b, clamp((x - low) / (high - low), 0.0, 1.0)))"),
        "round": (("x",), "trunc(select(x < 0.0, x - 0.5, x + 0.5))"),
    }

    @staticmethod
    def _call(word: str, *args: ast.AST) -> ast.Call:
        return ast.Call(func=ast.Name(word, ast.Load()), args=list(args), keywords=[])

    @staticmethod
    def _calls(node: ast.AST, word: str, count: int) -> bool:
        return isinstance(node, ast.Call) and getattr(node.func, "id", None) == word and len(node.args) == count and not node.keywords

    @classmethod
    def value(cls, expr: str, values: Optional[Mapping[str, float]] = None) -> float:
        """What *expr* computes on *values* (``{variable: number}``): each word as the
        grammar means it (``rig_model.EXPR_MEANS``), a remainder of its dividend's sign.

        Raises:
            ArithmeticError, ValueError: It has no real value there.

        Example:
            >>> RigExpr.value("remap(a, 1.0, 5.0, 10.0, 20.0) + a % 4.0", {"a": -7.0})
            7.0
        """
        return cls._ran(expr)(values or {})

    @classmethod
    @functools.lru_cache(maxsize=4096)
    def _ran(cls, expr: str) -> Callable[[Mapping[str, float]], float]:
        return cls._run(ast.parse(expr, mode="eval").body)

    @classmethod
    def settled(cls, expr: str) -> str:
        """*expr* with each ``select`` whose test reads no variable as the side it picks.

        Example:
            >>> RigExpr.settled("select(2 == 0, 0, a / 2)")
            'a / 2'
        """

        class Settled(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                if cls._calls(node, "select", 3) and not any(isinstance(part, ast.Name) and part.id not in EXPR_MEANS for part in ast.walk(node.args[0])):
                    return self.visit(node.args[1] if cls._value(node.args[0], {}) else node.args[2])
                return self.generic_visit(node)

        return ast.unparse(Settled().visit(ast.parse(expr, mode="eval")))

    @classmethod
    def restated(cls, expr: str, lacking: Iterable[str]) -> str:
        """*expr* with each call of a word in *lacking* written as what it is
        (:attr:`RESTATED`), for a builder whose language has no like of it; a choice that is
        by, what it is given being numbers, as the side it picks.

        Example:
            >>> RigExpr.restated("lerp(a, 2.0, t)", ("lerp",))
            'a + (2.0 - a) * t'
        """
        gone = set(lacking) & set(cls.RESTATED)

        class Restated(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                self.generic_visit(node)
                word = getattr(node.func, "id", None)
                if word not in gone or len(node.args) != len(cls.RESTATED[word][0]):
                    return node
                params, said = cls.RESTATED[word]
                said = cls.settled(cls.inlined(said, dict(zip(params, map(ast.unparse, node.args)))))
                return self.visit(ast.parse(said, mode="eval").body)  # what it states may be restated too

        return ast.unparse(Restated().visit(ast.parse(expr, mode="eval"))) if gone else expr

    @classmethod
    def _bounded(cls, low: ast.AST, high: ast.AST) -> bool:
        """Whether *low* and *high* are two numbers no way round but one: the limits every
        host's ``clamp`` takes alike."""
        lo, hi = cls._number(low), cls._number(high)
        return lo is not None and hi is not None and lo <= hi

    @classmethod
    def clamped(cls, expr: str) -> Optional[Tuple[str, float, float]]:
        """``(what it holds, the low limit, the high one)`` of an *expr* that is, last of all, a
        ``clamp`` by two numbers; ``None`` of any other.

        Example:
            >>> RigExpr.clamped("clamp(a * 2.0, 0.0, 1.0)")
            ('a * 2.0', 0.0, 1.0)
        """
        node = ast.parse(expr, mode="eval").body
        if not cls._calls(node, "clamp", 3) or not cls._bounded(*node.args[1:]):
            return None
        held, low, high = node.args
        return ast.unparse(held), float(cls._number(low)), float(cls._number(high))

    @classmethod
    def held(cls, expr: str, low: float, high: float) -> str:
        """*expr* held from *low* to *high*, either of which may be infinite; itself where it is, last
        of all, within them.

        Example:
            >>> RigExpr.held("a * 2.0", 0.0, 1.0), RigExpr.held("a", 0.0, math.inf), RigExpr.held("clamp(a, 0.0, 1.0)", 0, 1)
            ('clamp(a * 2.0, 0.0, 1.0)', 'max(a, 0.0)', 'clamp(a, 0.0, 1.0)')
        """
        low, high, said = float(low), float(high), cls.clamped(expr)
        if said is not None and low <= said[1] and said[2] <= high:
            return expr
        if math.isinf(low) or math.isinf(high):
            return expr if low == -high else f"min({expr}, {high!r})" if math.isinf(low) else f"max({expr}, {low!r})"
        return f"clamp({expr}, {low!r}, {high!r})"

    @classmethod
    def _limits(cls, node: ast.AST) -> Optional[Tuple[ast.AST, ast.AST, ast.AST]]:
        """``(x, low, high)`` where *node* holds *x* between limits that may cross as a
        driver's ``clamp`` does, the low one first: ``low if x < low else min(x, high)``."""
        test, one, other = node.args if cls._calls(node, "select", 3) else (None, None, None)
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Lt) and cls._calls(other, "min", 2)):
            return None
        x, low, high = test.left, test.comparators[0], other.args[1]
        return (x, low, high) if cls._same(low, one) and cls._same(x, other.args[0]) and not cls._bounded(low, high) else None

    @classmethod
    def _within(cls, x: ast.AST, low: ast.AST, high: ast.AST) -> ast.AST:
        """Where *x* stands from *low* to *high*, as a driver writes it:
        ``(x - low) / (high - low)``, two numbers' difference as its number; *x* alone from
        nothing to one, unless it is itself a sum or a quotient (:meth:`_ranged` reads each)."""
        lo, hi = cls._number(low), cls._number(high)
        if lo is None or hi is None:
            return ast.BinOp(ast.BinOp(x, ast.Sub(), low), ast.Div(), ast.BinOp(high, ast.Sub(), copy.deepcopy(low)))
        if lo == 0.0 and hi == 1.0 and not (isinstance(x, ast.BinOp) and isinstance(x.op, (ast.Add, ast.Sub, ast.Div))):
            return x
        moved = ast.BinOp(x, ast.Add(), ast.Constant(-lo)) if lo < 0.0 else ast.BinOp(x, ast.Sub(), ast.Constant(lo))
        return ast.BinOp(moved, ast.Div(), ast.Constant(cls._clean(hi - lo)))

    @classmethod
    def _ranged(cls, share: ast.AST) -> Tuple[ast.AST, ast.AST, ast.AST]:
        """``(x, low, high)`` of where a driver says *x* stands in a range (:meth:`_within`)."""
        if isinstance(share, ast.BinOp) and isinstance(share.op, ast.Div) and isinstance(share.left, ast.BinOp):
            moved, low, width = share.left, share.left.right, cls._number(share.right)
            lo = cls._number(low)
            if isinstance(moved.op, ast.Add) and lo is not None:
                moved, lo = ast.BinOp(moved.left, ast.Sub(), ast.Constant(-lo)), -lo
            if isinstance(moved.op, ast.Sub):
                if lo is not None and width is not None:
                    return moved.left, ast.Constant(lo), ast.Constant(cls._clean(lo + width))
                if isinstance(share.right, ast.BinOp) and isinstance(share.right.op, ast.Sub) and cls._same(share.right.right, low):
                    return moved.left, low, share.right.left
        return share, ast.Constant(0.0), ast.Constant(1.0)

    @classmethod
    def to_python(cls, expr: str, wrap: Optional[Mapping[str, str]] = None) -> str:
        """*expr* as a host's driver says it, in the words a driver runs without a script
        (:meth:`from_python` reads each back): ``select(c, x, y)`` as ``x if c else y``,
        ``**`` as ``pow``, ``%`` as ``fmod``, ``//`` as the floor of the quotient, and
        ``remap`` as a ``lerp`` by the clamp of one number, which is how a range is told
        from a lerp by a clamp from nothing to one (a ``clamp`` of three); one whose ends move
        as its low end's value where they meet, for it would divide by nothing. A ``clamp`` whose
        limits may cross is ``min(max(x, low), high)``, as the driver's own takes the low one
        there (:meth:`_limits`). Each variable *wrap* names is read through its template
        (``{"a": "degrees({})"}``).

        Example:
            >>> RigExpr.to_python("remap(a, 1.0, 5.0, 10.0, 20.0) % b")
            'fmod(lerp(10.0, 20.0, clamp((a - 1.0) / 4.0)), b)'
        """
        wrap = wrap or {}

        class Said(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                template = wrap.get(node.id)
                return node if template is None else ast.parse(template.format(node.id), mode="eval").body

            def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
                self.generic_visit(node)
                return cls._joined(node)

            def visit_Call(self, node: ast.Call) -> ast.AST:
                limits = cls._limits(node)
                if limits is not None:
                    return cls._call("clamp", *map(self.visit, limits))
                node.args = [self.visit(arg) for arg in node.args]
                if cls._calls(node, "select", 3):
                    return ast.IfExp(test=node.args[0], body=node.args[1], orelse=node.args[2])
                if cls._calls(node, "clamp", 3) and not cls._bounded(*node.args[1:]):
                    return cls._call("min", cls._call("max", *node.args[:2]), node.args[2])
                if cls._calls(node, "remap", 5):
                    x, low, high, a, b = node.args
                    ends = cls._number(low), cls._number(high)
                    if None not in ends and ends[0] == ends[1]:  # of no width: its low end's
                        return a
                    ranged = cls._call("lerp", a, b, cls._call("clamp", cls._within(x, low, high)))
                    if None not in ends:
                        return ranged
                    return ast.IfExp(ast.Compare(copy.deepcopy(low), [ast.Eq()], [copy.deepcopy(high)]), copy.deepcopy(a), ranged)
                return node

            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                self.generic_visit(node)
                word = {ast.Pow: "pow", ast.Mod: "fmod"}.get(type(node.op))
                if word:
                    return cls._call(word, node.left, node.right)
                if isinstance(node.op, ast.FloorDiv):
                    return cls._call("floor", ast.BinOp(node.left, ast.Div(), node.right))
                return node

        return ast.unparse(ast.fix_missing_locations(Said().visit(ast.parse(expr, mode="eval"))))

    @classmethod
    def from_python(cls, text: str, variables: Iterable[str] = ()) -> Optional[str]:
        """A Python expression (a host's driver) in the graph's grammar, the other way of
        :meth:`to_python`: ``x if c else y`` as ``select(c, x, y)``, ``radians``/``degrees``
        as their factors, ``pow`` as ``**``, ``fmod`` as ``%``, a ``clamp`` whose limits may
        cross as the choice it makes there (:meth:`_limits`), a ``lerp`` by the clamp of
        one number as the ``remap`` it is. Python's own ``%`` takes its divisor's sign and
        is read as what it computes (``a - b * floor(a / b)``), its ``//`` as the floor of
        the quotient, its ``and`` and ``or`` of numbers, past a test, as the side they
        give, and its operators of whole numbers' bits as their arithmetic (:meth:`_bits`).
        ``None`` where it says what the grammar cannot
        (``RigGraph.validate_expression``)."""
        variables = list(variables)

        class Spoken(ast.NodeTransformer):
            def visit_IfExp(self, node: ast.IfExp) -> ast.AST:
                test, one, other = self.tested(node.test), self.visit(node.body), self.visit(node.orelse)
                if cls._calls(other, "remap", 5) and isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
                    if cls._same(test.left, other.args[1]) and cls._same(test.comparators[0], other.args[2]) and cls._same(one, other.args[3]):
                        return other  # a range whose ends may meet, as it is said there
                return cls._call("select", test, one, other)

            def tested(self, node: ast.AST) -> ast.AST:
                """*node* where only whether it holds is asked."""
                if isinstance(node, ast.BoolOp):
                    return ast.BoolOp(node.op, [self.tested(side) for side in node.values])
                if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                    return ast.UnaryOp(node.op, self.tested(node.operand))
                return self.visit(node)

            def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
                if isinstance(node.op, ast.Invert):
                    return ast.BinOp(ast.UnaryOp(ast.USub(), self.visit(node.operand)), ast.Sub(), ast.Constant(1.0))
                return self.tested(node) if isinstance(node.op, ast.Not) else self.generic_visit(node)

            def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
                self.generic_visit(node)
                if all(map(cls._holds, node.values)):
                    return node
                *sides, out = node.values
                for side in reversed(sides):
                    given = (out, copy.deepcopy(side)) if isinstance(node.op, ast.And) else (copy.deepcopy(side), out)
                    out = cls._call("select", side, *given)
                return out

            def visit_Name(self, node: ast.Name) -> ast.AST:
                return ast.Constant(cls.NUMBERS[node.id]) if node.id in cls.NUMBERS and node.id not in variables else node

            def visit_Constant(self, node: ast.Constant) -> ast.AST:
                return ast.Constant(float(node.value)) if isinstance(node.value, bool) else node

            def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
                self.generic_visit(node)
                if isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                    floored = cls._call("floor", ast.BinOp(node.left, ast.Div(), node.right))
                    if isinstance(node.op, ast.FloorDiv):
                        return floored
                    return ast.BinOp(copy.deepcopy(node.left), ast.Sub(), ast.BinOp(copy.deepcopy(node.right), ast.Mult(), floored))
                return cls._bits(node) or node

            def visit_Call(self, node: ast.Call) -> ast.AST:
                if cls._calls(node, "lerp", 3) and cls._calls(node.args[2], "clamp", 1):  # a range, before its clamp is read alone
                    node = cls._call("remap", *cls._ranged(node.args[2].args[0]), node.args[0], node.args[1])
                node.args = [self.visit(arg) for arg in node.args]
                name = getattr(node.func, "id", None)
                if name in cls.SPOKEN and len(node.args) == len(cls.SPOKEN[name][0]):
                    params, said = cls.SPOKEN[name]
                    return ast.parse(cls.inlined(said, dict(zip(params, map(ast.unparse, node.args)))), mode="eval").body
                if name in ("min", "max") and node.args and len(node.args) != 2:
                    return functools.reduce(lambda a, b: cls._call(name, a, b), node.args)
                if name == "round" and len(node.args) == 2 and (digits := cls._number(node.args[1])) is not None and digits == int(digits) and 10.0 ** int(digits):
                    size = ast.Constant(10.0 ** int(digits))
                    return ast.BinOp(cls._call("round", ast.BinOp(node.args[0], ast.Mult(), size)), ast.Div(), copy.deepcopy(size))
                if name == "log" and len(node.args) == 2:
                    return ast.BinOp(cls._call("log", node.args[0]), ast.Div(), cls._call("log", node.args[1]))
                if name in RigExpr.FACTORS and len(node.args) == 1:
                    return ast.BinOp(node.args[0], ast.Mult(), ast.Constant(RigExpr.FACTORS[name]))
                if name == "pow" and len(node.args) == 2:
                    return ast.BinOp(node.args[0], ast.Pow(), node.args[1])
                if name == "fmod" and len(node.args) == 2:
                    return ast.BinOp(node.args[0], ast.Mod(), node.args[1])
                if cls._calls(node, "clamp", 1):
                    return cls._call("clamp", node.args[0], ast.Constant(0.0), ast.Constant(1.0))
                if cls._calls(node, "clamp", 3) and not cls._bounded(*node.args[1:]):
                    x, low, high = node.args
                    return cls._call("select", ast.Compare(x, [ast.Lt()], [low]), copy.deepcopy(low), cls._call("min", copy.deepcopy(x), high))
                if cls._calls(node, "min", 2) and cls._calls(node.args[0], "max", 2) and not cls._bounded(node.args[0].args[1], node.args[1]):
                    return cls._call("clamp", *node.args[0].args, node.args[1])
                return node

        try:  # text nested past what Python reads, with a NUL or a power past any number, says nothing
            expr = ast.unparse(ast.fix_missing_locations(Spoken().visit(ast.parse(text.strip(), mode="eval"))))
            return None if RigGraph.validate_expression(expr, variables) else cls.reduce(expr)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return None

    @classmethod
    def _bits(cls, node: ast.BinOp) -> Optional[ast.AST]:
        """What an operator of whole numbers' bits works out, as sums and floors: a shift is a
        product by a power of two, and the bits a constant mask keeps are, for each run of
        them, the number floored at the run's low end less the number floored at its high
        end (a negative mask's last run has none). ``None`` for another operator, and for a
        mask that is no constant: as many terms as the numbers have bits."""
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            power = ast.BinOp(ast.Constant(2.0), ast.Pow(), node.right)
            shifted = ast.BinOp(node.left, ast.Mult() if isinstance(node.op, ast.LShift) else ast.Div(), power)
            return shifted if isinstance(node.op, ast.LShift) else cls._call("floor", shifted)
        if not isinstance(node.op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            return None
        numbers = [(cls._number(side), other) for side, other in ((node.right, node.left), (node.left, node.right))]
        value, whole = next((n for n in numbers if n[0] is not None), (None, None))
        if value is None or value != int(value):
            return None
        mask, kept = int(value), ast.Constant(0.0)
        for bit in range(mask.bit_length() + 1):
            on, was = mask >> bit & 1, mask << 1 >> bit & 1
            if on != was:
                step = ast.Constant(float(2**bit))
                floored = cls._call("floor", ast.BinOp(whole, ast.Div(), step)) if bit else whole
                kept = ast.BinOp(kept, ast.Add() if on else ast.Sub(), ast.BinOp(copy.deepcopy(step), ast.Mult(), copy.deepcopy(floored)))
        if isinstance(node.op, ast.BitAnd):
            return kept
        times = ast.Constant(1.0 if isinstance(node.op, ast.BitOr) else 2.0)
        return ast.BinOp(ast.BinOp(whole, ast.Add(), ast.Constant(value)), ast.Sub(), ast.BinOp(times, ast.Mult(), kept))

    @staticmethod
    def inlined(expr: str, values: Mapping[str, str]) -> str:
        """*expr* with each variable *values* names read as the expression it gives for it
        (a name alone renames it); what it calls keeps its name."""

        class Put(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.AST:
                return ast.parse(values[node.id], mode="eval").body if node.id in values else node

            def visit_Call(self, node: ast.Call) -> ast.AST:
                node.args = [self.visit(arg) for arg in node.args]
                return node

        return ast.unparse(Put().visit(ast.parse(expr, mode="eval")))

    @classmethod
    def parted(cls, text: str, limit: int) -> Tuple[str, Dict[str, str]]:
        """*text* (a host's expression, :meth:`to_python`) in pieces of at most *limit*
        characters: ``(text, {name: piece})``, each piece over the variables and the pieces
        before it. :meth:`inlined` takes each back, the last first. A piece is the longest
        number *text* works out that fits, wherever it is worked out. What only one side of
        a condition works out may fail on the other, so it is taken only where it cannot, or
        where *text* works the same out whatever the condition is.

        Raises:
            RigRefusal: No piece of it fits.

        Example:
            >>> RigExpr.parted("sin(a + b) * cos(a + b)", 16)
            ('part1 * part2', {'part1': 'sin(a + b)', 'part2': 'cos(a + b)'})
        """
        tree, parts, taken = ast.parse(text, mode="eval"), {}, set(cls.names(text))

        def fails(node: ast.AST) -> bool:  # may, by what its variables hold
            if isinstance(node, ast.BinOp):
                return isinstance(node.op, (ast.Div, ast.Mod, ast.FloorDiv, ast.Pow)) and not getattr(node.right, "value", None)
            return isinstance(node, ast.Call) and getattr(node.func, "id", "") not in cls._SURE

        def pieces(node: ast.AST, guarded: bool) -> Iterable[Tuple[ast.AST, bool]]:  # and whether one side alone works it out
            if isinstance(node, (ast.BinOp, ast.Call, ast.IfExp)) or (
                isinstance(node, ast.UnaryOp) and not isinstance(node.op, ast.Not) and not isinstance(node.operand, (ast.Name, ast.Constant))
            ):
                yield node, guarded
            if isinstance(node, ast.IfExp):
                yield from pieces(node.test, guarded)
                yield from pieces(node.body, True)
                yield from pieces(node.orelse, True)
                return
            for child in node.args if isinstance(node, ast.Call) else ast.iter_child_nodes(node):
                yield from pieces(child, guarded or isinstance(node, ast.BoolOp))

        def count(node: ast.AST) -> int:  # how many numbers it works out: no more than its letters
            sizes[id(node)] = isinstance(node, ast.expr) + sum(map(count, ast.iter_child_nodes(node)))
            return sizes[id(node)]

        class Whole(ast.NodeTransformer):  # each piece as what it stands for
            def visit_Name(self, node: ast.Name) -> ast.AST:
                return self.visit(ast.parse(parts[node.id], mode="eval").body) if node.id in parts else node

        text = ast.unparse(tree)
        always = {ast.dump(node) for node, guarded in pieces(tree.body, False) if not guarded and fails(node)} if len(text) > limit else set()
        while len(text) > limit:
            name = f"part{len(parts) + 1}"
            while name in taken:
                name += "_"
            sizes: Dict[int, int] = {}
            count(tree)
            small = [(node, guarded) for node, guarded in pieces(tree.body, False) if sizes[id(node)] <= limit]
            fits = [(said, node, guarded) for node, guarded in small if len(name) < len(said := ast.unparse(node)) <= limit]
            piece, size = next(
                (
                    (said, sizes[id(node)])
                    for said, node, guarded in sorted(fits, key=lambda fit: -len(fit[0]))
                    if not guarded or all(ast.dump(Whole().visit(copy.deepcopy(n))) in always for n in ast.walk(node) if fails(n))
                ),
                ("", 0),
            )
            if not piece:
                raise RigRefusal(f"an expression of {len(text)} characters no part of which fits {limit}")

            class Named(ast.NodeTransformer):
                def visit(self, node: ast.AST) -> ast.AST:
                    if sizes.get(id(node)) == size and isinstance(node, ast.expr) and ast.unparse(node) == piece:
                        return ast.Name(name, ast.Load())
                    return self.generic_visit(node)

            tree = ast.fix_missing_locations(Named().visit(tree))
            parts[name], text = piece, ast.unparse(tree)
            taken.add(name)
        return text, parts

    @classmethod
    def lifted(cls, expr: str, word: str = "keyed") -> Tuple[str, Dict[str, List[str]]]:
        """*expr* with each call of *word* under a name of its own: ``(expr, {name: what the
        call is given})``, the same call one name, and one within another before it.

        Example:
            >>> RigExpr.lifted("keyed(d, keyed(c, a)) + a")
            ('keyed2 + a', {'keyed1': ['c', 'a'], 'keyed2': ['d', 'keyed1']})
        """
        taken, lifted = set(cls.names(expr)), {}

        class Lifted(ast.NodeTransformer):
            def visit_Call(self, node: ast.Call) -> ast.AST:
                self.generic_visit(node)
                if getattr(node.func, "id", "") != word:
                    return node
                given = [ast.unparse(arg) for arg in node.args]
                name = next((name for name, held in lifted.items() if held == given), None)
                if name is None:
                    name = f"{word}{len(lifted) + 1}"
                    while name in taken:
                        name += "_"
                    lifted[name] = given
                return ast.Name(name, ast.Load())

        return ast.unparse(Lifted().visit(ast.parse(str(expr), mode="eval"))), lifted

    @classmethod
    def influences(cls, weights: Sequence[str]) -> List[str]:
        """The influence of each lerp in a stack that lands where the weighted mean of
        *weights* does (a host that blends sources one onto the last): the first whole,
        each next ``w_k / (w_0 + ... + w_k)``, none while that sum is not above 0; reduced.

        Example:
            >>> RigExpr.influences(["1.0 - f", "f"])
            ['1.0', 'f']
        """
        out, total = ["1.0"], str(weights[0]) if weights else ""
        for weight in weights[1:]:
            total = f"({total}) + ({weight})"
            out.append(cls.reduce(f"select(({total}) > 0, ({weight}) / ({total}), 0)"))
        return out[: len(weights)]

    @classmethod
    def weights(cls, influences: Sequence[str]) -> List[str]:
        """The weights of the mean a stack of lerps by *influences* lands on: :meth:`influences`
        the other way. Where each influence is the mean so far (``n_k / d_k``, ``d_k`` the
        last one's ``d`` and ``n_k``), its ``n`` (the first ``d_1 - n_1``); else each
        influence times one less each later one's, the mean's weights over a sum of one. Numbers
        alone tell only their ratio: the plainest that has it (:meth:`_plainest`)."""
        if not influences:
            return []
        shares = [cls._share(influence) for influence in influences[1:]]
        settled = lambda expr: cls.reduce(expr) == "0.0"  # noqa: E731
        if shares and cls.reduce(influences[0]) == "1.0" and all(
            settled(f"({d}) - ({before}) - ({n})") for (_n, before), (n, d) in zip(shares, shares[1:])
        ):
            n, d = shares[0]
            out = [cls.reduce(f"({d}) - ({n})")] + [cls.reduce(n) for n, _d in shares]
        else:
            out, left = [], "1.0"
            for influence in reversed(influences):
                out.insert(0, cls.reduce(f"({influence}) * ({left})"))
                left = f"({left}) * (1.0 - ({influence}))"
        held = [cls._number(ast.parse(weight, mode="eval").body) for weight in out]
        whole = len(held) > 1 and None not in held and abs(sum(held) - 1.0) <= cls.UNDONE  # none of what it moves is left its own
        return list(map(repr, cls._plainest(held))) if whole else out

    @classmethod
    def _plainest(cls, shares: Sequence[float]) -> List[float]:
        """The *shares* of a mean, as a person weighs by them: the most of them whole, as a host
        weighs what it is just given, or all of them one, whichever takes the fewer digits; of
        two that take as many, whole where they are all alike.

        Example:
            >>> RigExpr._plainest([0.5, 0.5]), RigExpr._plainest([0.3, 0.7]), RigExpr._plainest([1 / 3, 2 / 3]), RigExpr._plainest([0.5, 0.3, 0.2])
            ([1.0, 1.0], [0.3, 0.7], [0.5, 1.0], [0.5, 0.3, 0.2])
        """
        said = []
        for size in (max(shares), 1.0) if max(shares) == min(shares) else (1.0, max(shares)):
            words = [next(f"{share / size:.{digits}g}" for digits in range(1, 18) if digits == 17 or abs(float(f"{share / size:.{digits}g}") - share / size) <= cls.UNDONE) for share in shares]
            said.append((sum(len(word.replace(".", "").strip("0")) for word in words), list(map(float, words))))
        return min(said, key=lambda way: way[0])[1]

    @classmethod
    def mean_by(cls, weights: Sequence[str]) -> Tuple[str, str]:
        """``(by, rest)``: what the sum of things by *weights*, none below 0, is multiplied by to be
        their mean, and how much of nothing is added, where a host takes the mean of all it
        weighs and nothing where they are all none (a constraint over many bones): 1 there and 0
        anywhere else; reduced. Tests of one value against several numbers are never more than
        one at once, so their sum is their mean as it is.

        Example:
            >>> RigExpr.mean_by(["1 - t", "t"]), RigExpr.mean_by(["n == 1", "n == 2"])
            (('1.0', '0.0'), ('1.0', '-(n == 1.0) - (n == 2.0) + 1.0'))
            >>> RigExpr.mean_by(["u", "v"])
            ('1.0 / select(u + v > 0.0, u + v, 1.0)', 'select(u + v > 0.0, 0.0, 1.0)')
        """
        weights = [cls.reduce(weight) for weight in weights]
        total = cls.reduce(" + ".join(f"({weight})" for weight in weights) or "0.0")
        number = cls._number(ast.parse(total, mode="eval").body)
        if number is not None:
            return repr(1.0 / (number or 1.0)), repr(float(not number))
        tests = [ast.parse(weight, mode="eval").body for weight in weights]
        if all(isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.Eq) and cls._same(test.left, tests[0].left) for test in tests):
            against = [cls._number(test.comparators[0]) for test in tests]
            if None not in against and len(set(against)) == len(against):
                return repr(1.0), cls.reduce(f"1.0 - ({total})")
        return cls.reduce(f"1.0 / select(({total}) > 0.0, {total}, 1.0)"), cls.reduce(f"select(({total}) > 0.0, 0.0, 1.0)")

    @classmethod
    def is_mean(cls, weights: Sequence[str], by: str, rest: str) -> bool:
        """Whether the sum of things by *weights*, times *by*, and *rest* of nothing is their mean
        at all times, and nothing where they are none (:meth:`mean_by`), whoever worked
        them out: told by what they give (:meth:`_probes`).

        Example:
            >>> RigExpr.is_mean(["1.0 - t", "t"], "1.0", "0.0"), RigExpr.is_mean(["t"], "1.0", "1.0 - t")
            (True, False)
        """
        weights = [cls.reduce(weight) for weight in weights]
        by, rest = cls.reduce(by), cls.reduce(rest)
        if cls.mean_by(weights) == (by, rest) and (rest != "1.0" or set(weights) <= {"0.0"}):  # as worked out here
            return True
        try:
            for held in cls._probes((*weights, by, rest)):
                parts, left = [cls.value(weight, held) for weight in weights], cls.value(rest, held)
                if abs(sum(parts) * cls.value(by, held) + left - 1.0) > cls.UNDONE or abs(left) > cls.UNDONE and any(abs(part) > cls.UNDONE for part in parts):
                    return False
        except (ArithmeticError, ValueError):
            return False
        return True

    @classmethod
    def leaves(cls, expr: str, ranges: Optional[Mapping[str, Tuple[float, float]]] = None, low: float = 0.0, high: float = 1.0) -> bool:
        """Whether *expr* gives a number below *low* or above *high* somewhere its variables may
        stand: each within its own of *ranges* (``{variable: (low, high)}``), one with none
        anywhere, or as a part of a whole (:meth:`influences`), which none is below, from none
        up; told by what it gives (:meth:`_probes`). One of more variables than are tried is
        not shown to.

        Example:
            >>> t = {"t": (0.0, 1.0)}
            >>> RigExpr.leaves("1.0 - t", t), RigExpr.leaves("t * 2.0", t), RigExpr.leaves("1.0 - t")
            (False, True, True)
            >>> RigExpr.leaves("select(u + v > 0.0, v / (u + v), 0.0)")
            False
        """
        if cls._share(expr)[1] != "1.0":
            ranges = {**dict.fromkeys(cls.names(expr), (0.0, 1e3)), **(ranges or {})}
        try:
            probes = cls._probes((expr,), ranges)
        except ValueError:
            return False
        for held in probes:
            try:
                value = cls.value(expr, held)
            except (ArithmeticError, ValueError):
                continue
            if value < low - cls.UNDONE or value > high + cls.UNDONE:
                return True
        return False

    @classmethod
    def unheld(cls, expr: str, low: float = 0.0, high: float = 1.0) -> str:
        """What *expr* holds from *low* to *high*, where a host holds what it is given to
        there by itself; *expr* where it is no such clamp.

        Example:
            >>> RigExpr.unheld("clamp(t * 2.0, 0.0, 1.0)"), RigExpr.unheld("1.0 - t")
            ('t * 2.0', '1.0 - t')
        """
        body = ast.parse(cls.reduce(expr), mode="eval").body
        held = cls._calls(body, "clamp", 3) and [cls._number(end) for end in body.args[1:]] == [low, high]
        return ast.unparse(body.args[0]) if held else expr

    #: The most values :meth:`_probes` tries an expression at.
    PROBES = 4096

    @classmethod
    def _probes(cls, exprs: Sequence[str], ranges: Optional[Mapping[str, Tuple[float, float]]] = None) -> List[Dict[str, float]]:
        """Values of the variables of *exprs* that tell what sums and tests of them always give:
        each at every number they name, twice between two and past the ends, with each of the
        others'; one that keeps within its own of *ranges* at its ends and what lies between.

        Raises:
            ValueError: They are more than :attr:`PROBES`."""
        named = {0.0, 1.0}
        for expr in exprs:
            named |= {float(node.value) for node in ast.walk(ast.parse(expr, mode="eval")) if isinstance(node, ast.Constant)}
        at = sorted(named)

        def between(ends: Sequence[float]) -> List[float]:
            return [*ends, *(a + (b - a) * part for a, b in zip(ends, ends[1:]) for part in (0.3, 0.6))]

        def tried(name: str) -> List[float]:
            if name not in (ranges or {}):
                return [at[0] - 1.0, at[-1] + 1.0, *between(at)]
            low, high = ranges[name]
            return between(sorted({low, high, *(value for value in at if low < value < high)}))

        names = sorted({name for expr in exprs for name in cls.names(expr)})
        values = [tried(name) for name in names]
        if math.prod(map(len, values)) > cls.PROBES:
            raise ValueError(f"{len(names)} variables are more than are tried")
        return [dict(zip(names, held)) for held in itertools.product(*values)]

    @classmethod
    def _share(cls, influence: str) -> Tuple[str, str]:
        """``(n, d)`` an influence is the share of: ``select(d > 0, n / d, 0)`` or ``n / d``,
        else itself over one."""
        body = ast.parse(cls.reduce(influence), mode="eval").body
        if (
            isinstance(body, ast.Call)
            and getattr(body.func, "id", None) == "select"
            and len(body.args) == 3
            and isinstance(body.args[0], ast.Compare)
            and isinstance(body.args[0].ops[0], ast.Gt)
            and cls.reduce(ast.unparse(body.args[0].comparators[0])) == "0.0"
            and cls.reduce(ast.unparse(body.args[2])) == "0.0"
        ):
            share = body.args[1]
            if isinstance(share, ast.BinOp) and isinstance(share.op, ast.Div) and cls._same(share.right, body.args[0].left):
                return ast.unparse(share.left), ast.unparse(share.right)
        if isinstance(body, ast.BinOp) and isinstance(body.op, ast.Div):
            return ast.unparse(body.left), ast.unparse(body.right)
        return ast.unparse(body), "1.0"

    #: What :meth:`counts` calls a value that is never a fraction, and one that is only 1 or 0.
    WHOLE, TRUTH = "whole", "truth"

    @classmethod
    def counts(cls, expr: str, held: Optional[Mapping[str, str]] = None) -> str:
        """:attr:`TRUTH` where *expr* is 1 or 0 by what it is, :attr:`WHOLE` where it is a whole
        number, ``""`` where it may be a fraction; *held*: what each variable is, likewise.

        Example:
            >>> RigExpr.counts("floor(a) + 1"), RigExpr.counts("a > 1"), RigExpr.counts("a + 1")
            ('whole', 'truth', '')
        """
        held = held or {}

        def of(node: ast.AST) -> str:
            if isinstance(node, ast.Expression):
                return of(node.body)
            value = cls._number(node)
            if value is not None:
                return cls.TRUTH if value in (0.0, 1.0) else cls.WHOLE if value == math.trunc(value) else ""
            if cls._holds(node):
                return cls.TRUTH
            if isinstance(node, ast.Name):
                return held.get(node.id, "")
            if isinstance(node, ast.UnaryOp):
                return cls.WHOLE if of(node.operand) else ""
            word, parts = "", []
            if isinstance(node, ast.IfExp):
                parts = [node.body, node.orelse]
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                parts = [node.left, node.right]
            elif isinstance(node, ast.Call):
                word = getattr(node.func, "id", "")
                if word in ("floor", "ceil", "trunc", "round"):
                    return of(node.args[0]) or cls.WHOLE
                parts = node.args[1:] if word == "select" else node.args if word in ("min", "max", "abs") else []
            kinds = {of(part) for part in parts}
            if not kinds or "" in kinds:
                return ""
            kept = not isinstance(node, ast.BinOp) or isinstance(node.op, ast.Mult)
            turned = isinstance(node, ast.BinOp) and isinstance(node.op, ast.Sub) and cls._number(node.left) == 1.0
            return cls.TRUTH if kinds == {cls.TRUTH} and (kept or turned) else cls.WHOLE

        return of(ast.parse(expr, mode="eval"))

    @staticmethod
    def names(expr: str) -> Dict[str, int]:
        """``{variable: times read}`` of *expr*; the names of what it calls left out."""
        tree = ast.parse(expr, mode="eval")
        called = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        found: Dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and id(node) not in called:
                found[node.id] = found.get(node.id, 0) + 1
        return found

# !/usr/bin/python
# coding=utf-8
"""Maya's math nodes as math: what each gives, over its own inputs.

One table for the evaluator (:class:`MaEval`), which works it out on numbers, the rig
reader (:class:`MaRigReading`), which states it over what is wired in, and the rig builder
(:class:`MaRigBuilder`), which finds the node an expression is (:meth:`MaFunctions.written`).
The quaternion nodes have theirs in :class:`MaQuaternions`.
"""
import ast
import re
from functools import lru_cache
from typing import Any, Callable, Collection, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.file_utils.ma_file.ma_math import MaMatrix
from pythontk.file_utils.ma_file.ma_quaternions import MaQuaternions
from pythontk.file_utils.ma_file.ma_text import MaText

#: What a variable of a rule reads: the plug it names, or ``(a matrix's plug, row, column)``.
Read = Union[str, Tuple[str, int, int]]
Rule = Tuple[str, Dict[str, Read]]


class _MaFunctionsInternal:
    """The rules that depend on how a node is set, or on how many inputs it has."""

    @staticmethod
    def _dot(a: Sequence[str], b: Sequence[str]) -> str:
        return " + ".join(f"({p}) * ({q})" for p, q in zip(a, b))

    @staticmethod
    def _cross(a: Sequence[str], b: Sequence[str]) -> List[str]:
        return [f"({a[i]}) * ({b[j]}) - ({a[j]}) * ({b[i]})" for i, j in ((1, 2), (2, 0), (0, 1))]

    @classmethod
    def _unit(cls, vector: Sequence[str]) -> List[str]:
        """*vector* over its length; none where it has none, as a file opened there gives."""
        size = f"sqrt({cls._dot(vector, vector)})"
        return [f"select({size} == 0, 0, ({part}) / {size})" for part in vector]

    @staticmethod
    def _three(name: str) -> List[str]:
        return [f"{name}{axis}" for axis in "XYZ"]

    @classmethod
    def _moved(cls, vector: Sequence[str], plug: str, at: int, point: bool) -> Rule:
        """Number *at* of *vector* through the matrix *plug*, as a *point* or a direction."""
        reads: Dict[str, Read] = {f"m{row}{at}": (plug, row, at) for row in range(4 if point else 3)}
        said = cls._dot(vector, [f"m{row}{at}" for row in range(3)]) + (f" + m3{at}" if point else "")
        return said, {**{name: name for name in vector}, **reads}

    @classmethod
    def _product(cls, at: int, operation: int, whole: int) -> Optional[Rule]:
        """A ``vectorProduct``'s: its first vector, their dot (over both lengths where the
        output is made one long: the cosine), their cross, or the first through its matrix
        (a point, which it never makes one long)."""
        a, b = cls._three("input1"), cls._three("input2")
        if operation in (3, 4):
            moved = [cls._moved(a, "matrix", axis, operation == 4) for axis in range(3)]
            reads = {name: read for _said, each in moved for name, read in each.items()} if whole and operation == 3 else moved[at][1]
            return (cls._unit([said for said, _reads in moved])[at] if whole and operation == 3 else moved[at][0]), reads
        if operation == 1:
            dot, size = cls._dot(a, b), f"sqrt(({cls._dot(a, a)}) * ({cls._dot(b, b)}))"
            return cls._read(f"select({size} == 0, 0, ({dot}) / {size})" if whole else dot)
        if operation not in (0, 2):
            return None
        out = a if operation == 0 else cls._cross(a, b)
        return cls._read((cls._unit(out) if whole else out)[at])

    @classmethod
    def _between(cls, attr: str) -> Optional[Rule]:
        """An ``angleBetween``'s: the least turn that takes its first vector's way onto its
        second's, as an angle and an axis (z's where there is no turn), or as xyz angles."""
        a, b = cls._three("vector1"), cls._three("vector2")
        across, dot = cls._cross(a, b), cls._dot(a, b)
        size = f"sqrt({cls._dot(across, across)})"
        if attr == "angle":
            return cls._read(f"atan2({size}, {dot})")
        at = "XYZ".index(attr[-1])
        if attr.startswith("axis"):
            return cls._read(f"select({size} == 0, {float(at == 2)}, ({across[at]}) / {size})")
        whole = f"sqrt(({cls._dot(a, a)}) * ({cls._dot(b, b)})) + {dot}"  # the turn as a quaternion, of any length
        said, turn = MaQuaternions.given("quatToEuler", f"outputRotate{attr[-1]}") or "", dict(zip("XYZW", (*across, whole)))
        return cls._read(cls._put(said, {f"inputQuat{axis}": part for axis, part in turn.items()}))

    @classmethod
    def _turned(cls, at: int, order: int) -> Rule:
        """A ``rotateVector``'s: its vector turned about each axis in turn."""
        out = cls._three("input")
        for axis in MaMatrix.ORDERS[order]:
            i = "xyz".index(axis)
            j, k, by = (i + 1) % 3, (i + 2) % 3, f"rotate{axis.upper()}"
            out[j], out[k] = f"(({out[j]}) * cos({by}) - ({out[k]}) * sin({by}))", f"(({out[j]}) * sin({by}) + ({out[k]}) * cos({by}))"
        return cls._read(out[at])

    @staticmethod
    def _combined(how: int, held: Sequence[str]) -> str:
        """The weight a ``combinationShape`` gives its corrective from those it joins, by its
        ``combinationMethod``: their product, the lowest, or their harmonic mean, which is
        nothing where one of them is no more than nothing."""
        if how == 0:
            return " * ".join(held)
        least = f"min({', '.join(held)})" if len(held) > 1 else held[0]
        return least if how == 1 else f"select({least} <= 0, 0, {len(held)} / ({' + '.join(f'1 / {one}' for one in held)}))"

    @staticmethod
    def _put(said: str, parts: Dict[str, str]) -> str:
        from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr

        return RigExpr.inlined(said, parts)

    @staticmethod
    def _read(said: str) -> Rule:
        """*said*, each variable of it the plug of its name, in the order it names them."""
        from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr

        names = RigExpr.names(said)
        return said, {name: name for name in re.findall(r"[A-Za-z_]\w*", said) if name in names}

    # ------------------------------------------------------------------ the other way
    @staticmethod
    def _head(node: ast.AST) -> str:
        """What *node* is at its top: a word, a sign, or another kind of node."""
        if isinstance(node, ast.Call):
            return str(getattr(node.func, "id", ""))
        return type(node.op if isinstance(node, ast.BinOp) else node).__name__

    @classmethod
    def _terms(cls, node: ast.AST) -> List[ast.AST]:
        """What a sum adds, or a least or a most is of, however it nests."""
        head = cls._head(node)
        if head not in ("Add", "min", "max"):
            return []
        sides = [node.left] if head == "Add" else list(node.args)
        held = [term for side in sides for term in (cls._terms(side) if cls._head(side) == head else [side])]
        return [*held, node.right] if head == "Add" else held

    @classmethod
    def _alike(cls, rule: ast.AST, node: ast.AST, reads: Mapping[str, Any], held: Dict[str, ast.AST]) -> bool:
        """Whether *node* is *rule* with something for each variable it *reads*, which *held*
        is told. A number taken away may stand in *node* as one added, or as nothing at all."""
        if isinstance(rule, ast.Name) and rule.id in reads:
            return ast.dump(held.setdefault(rule.id, node)) == ast.dump(node)
        if isinstance(rule, ast.BinOp) and cls._head(rule) == "Sub" and getattr(rule.right, "id", None) in reads and cls._head(node) != "Sub":
            added = isinstance(node, ast.BinOp) and cls._head(node) == "Add" and isinstance(node.right, ast.Constant)
            left, less = (node.left, -node.right.value) if added else (node, 0.0)
            return cls._alike(rule.left, left, reads, held) and cls._alike(rule.right, ast.Constant(less), reads, held)
        if type(rule) is not type(node):
            return False
        for (_name, one), (_same, other) in zip(ast.iter_fields(rule), ast.iter_fields(node)):
            ones, others = (part if isinstance(part, list) else [part] for part in (one, other))
            if len(ones) != len(others) or not all(
                cls._alike(a, b, reads, held) if isinstance(a, ast.AST) else a == b for a, b in zip(ones, others)
            ):
                return False
        return True

    @classmethod
    def _sides(cls, said: ast.AST) -> Iterator[ast.AST]:
        """What a choice may come to, at any depth."""
        for side in said.args[1:] if cls._head(said) == "select" else ():
            yield side
            yield from cls._sides(side)

    @classmethod
    def _settles(cls, said: ast.AST, held: Mapping[str, ast.AST], node: ast.AST) -> bool:
        """Whether the rule *said* of what is *held* comes to *node*, the choices numbers
        make of it made."""
        from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr

        if not all(name in held for name in RigExpr.names(ast.unparse(said))):
            return False
        whole = RigExpr.inlined(ast.unparse(said), {name: ast.unparse(part) for name, part in held.items()})
        return RigExpr.reduce(RigExpr.settled(whole)) == ast.unparse(node)


class MaFunctions(_MaFunctionsInternal):
    """Each output of a math node as an expression (``RigExpr``'s words) of what it reads,
    angles in radians. Held to Maya 2025's own numbers, where a node has no answer
    (a quotient by nothing, a vector of no length) to what a file opened there gives
    (``tests/test_ma_measured.py``).

    Example:
        >>> MaFunctions.given("divide", "output")
        ('select(input2 == 0, 0, input1 / input2)', {'input2': 'input2', 'input1': 'input1'})
        >>> MaFunctions.given("sum", "output", places=(0, 3))
        ('v0 + v1', {'v0': 'input[0]', 'v1': 'input[3]'})
    """

    #: ``{node type: {output: what it gives}}``, ``@`` each of the node's letters in turn
    #: (:attr:`LETTERS`). A number wired into a yes or no is one from a half on.
    PLAIN: Dict[str, Dict[str, str]] = {
        "absolute": {"output": "abs(input)"},
        "acos": {"output": "acos(clamp(input, -1, 1))"},
        "addDoubleLinear": {"output": "input1 + input2"},
        "and": {"output": "select(round(input1) != 0 and round(input2) != 0, 1, 0)"},
        "asin": {"output": "asin(clamp(input, -1, 1))"},
        "atan": {"output": "atan(input)"},
        "atan2": {"output": "atan2(input1, input2)"},
        "blendColors": {"output@": "lerp(color2@, color1@, blender)"},
        "ceil": {"output": "ceil(input)"},
        "clamp": {"output@": "clamp(input@, min@, max@)"},
        "clampRange": {"output": "select(minimum > maximum, select(input > maximum, maximum, max(input, minimum)), clamp(input, minimum, maximum))"},
        "cos": {"output": "cos(input)"},
        "crossProduct": {"outputX": "input1Y * input2Z - input1Z * input2Y", "outputY": "input1Z * input2X - input1X * input2Z", "outputZ": "input1X * input2Y - input1Y * input2X"},
        "distanceBetween": {"distance": "sqrt((point1X - point2X) ** 2 + (point1Y - point2Y) ** 2 + (point1Z - point2Z) ** 2)"},
        "divide": {"output": "select(input2 == 0, 0, input1 / input2)"},
        "dotProduct": {"output": "input1X * input2X + input1Y * input2Y + input1Z * input2Z"},
        "equal": {"output": "select(abs(input1 - input2) <= epsilon, 1, 0)"},
        "floatCondition": {"outFloat": "select(round(condition) != 0, floatA, floatB)"},
        "floatConstant": {"outFloat": "inFloat"},
        "floor": {"output": "floor(input)"},
        "greaterThan": {"output": "select(input1 > input2, 1, 0)"},
        "inverseLerp": {"output": "select(input1 == input2, 1, (interpolation - input1) / (input2 - input1))"},
        "length": {"output": "sqrt(inputX * inputX + inputY * inputY + inputZ * inputZ)"},
        "lerp": {"output": "lerp(input1, input2, weight)"},
        "lessThan": {"output": "select(input1 < input2, 1, 0)"},
        "log": {"output": "select(input <= 0 or base <= 0 or base == 1, 0, log(input) / log(base))"},
        "modulo": {"output": "select(modulus == 0, 0, input % modulus)"},
        "multDoubleLinear": {"output": "input1 * input2"},
        "mute": {"output": "select(round(mute) != 0, hold, input)"},
        "negate": {"output": "-input"},
        "not": {"output": "select(round(input) == 0, 1, 0)"},
        "or": {"output": "select(round(input1) != 0 or round(input2) != 0, 1, 0)"},
        "pi": {"output": "3.141592653589793"},
        "power": {"output": "input ** exponent"},
        "reverse": {"output@": "1 - input@"},
        "round": {"output": "round(input)"},
        "setRange": {"outValue@": "select(oldMin@ < oldMax@, remap(clamp(value@, oldMin@, oldMax@), oldMin@, oldMax@, min@, max@), select(oldMin@ == oldMax@, value@, max@))"},
        "sin": {"output": "sin(input)"},
        "smoothStep": {"output": "select(leftEdge >= rightEdge, select(input > leftEdge, 1, 0), smoothstep(leftEdge, rightEdge, input))"},
        "subtract": {"output": "input1 - input2"},
        "tan": {"output": "tan(input)"},
        "truncate": {"output": "trunc(input)"},
    }  # fmt: skip
    #: ``{node type: (a setting, what it gives by each value of it)}``, as :attr:`PLAIN`.
    #: A ``multiplyDivide`` by next to nothing gives a hundred thousand.
    CHOSEN: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
        "multiplyDivide": ("operation", "output@", (
            "input1@", "input1@ * input2@", "select(abs(input2@) <= 1e-05, 100000, input1@ / input2@)", "input1@ ** input2@",
        )),
        "floatMath": ("operation", "outFloat", (
            "floatA + floatB", "floatA - floatB", "floatA * floatB", "select(floatB == 0, 0, floatA / floatB)",
            "min(floatA, floatB)", "max(floatA, floatB)", "floatA ** floatB",
        )),
        "floatLogic": ("operation", "outBool", tuple(f"select(floatA {sign} floatB, 1, 0)" for sign in ("==", "!=", "<", ">", "<=", ">="))),
        "condition": ("operation", "outColor@", tuple(
            f"select(firstTerm {sign} secondTerm, colorIfTrue@, colorIfFalse@)" for sign in ("==", "!=", ">", ">=", "<", "<=")
        )),
    }  # fmt: skip
    #: The letters a node's outputs end in, where they are not X, Y and Z.
    LETTERS = dict.fromkeys(("blendColors", "clamp", "condition"), "RGB")
    #: ``{node type: how the numbers of its list come to one}``.
    LISTS: Dict[str, Callable[[List[str]], str]] = {
        "average": lambda held: f"({' + '.join(held)}) / {len(held)}",
        "max": lambda held: f"max({', '.join(held)})" if len(held) > 1 else held[0],
        "min": lambda held: f"min({', '.join(held)})" if len(held) > 1 else held[0],
        "multiply": " * ".join,
        "sum": " + ".join,
    }
    #: ``{node type: what weighs each number of its list}``, a number no weight is stated of whole.
    WEIGHED = {"blendWeighted": "weight"}
    #: ``{node type: the matrix it reads}`` of those that give parts of one, or something moved by it.
    MOVED = {"multiplyPointByMatrix": "matrix", "multiplyVectorByMatrix": "matrix", "pointMatrixMult": "inMatrix"}
    TAKEN = {"axisFromMatrix": "input", "columnFromMatrix": "matrix", "rowFromMatrix": "matrix", "translationFromMatrix": "input"}
    #: The settings a node's rule is picked by, its type's but where one drives nothing else.
    SETTINGS: Dict[str, Tuple[str, ...]] = {
        **{kind: (setting,) for kind, (setting, _out, _rules) in CHOSEN.items()},
        "axisFromMatrix": ("axis",), "combinationShape": ("combinationMethod",), "columnFromMatrix": ("input",), "plusMinusAverage": ("operation",), "pointMatrixMult": ("vectorMultiply",),
        "rotateVector": ("rotateOrder",), "rowFromMatrix": ("input",), "vectorProduct": ("operation", "normalizeOutput"),
    }  # fmt: skip
    #: The nodes a builder says an expression by (:meth:`written`), each with its settings: of
    #: two that say one alike the older, which more rigs are made of.
    WRITTEN: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
        ("reverse", ()), ("plusMinusAverage", (1,)), ("plusMinusAverage", (2,)), *(("multiplyDivide", (way,)) for way in (1, 2, 3)),
        *((kind, ()) for kind in ("divide", "modulo", "log", "inverseLerp", "smoothStep", "clampRange", "setRange", "equal", "and", "or", "not")),
        *(("condition", (way,)) for way in range(6)),
        *((kind, ()) for kind in (
            "clamp", "blendTwoAttr", "distanceBetween", "min", "max", "absolute", "ceil", "floor", "round", "truncate",
            "acos", "asin", "atan", "atan2", "cos", "sin", "tan",
        )),
    )  # fmt: skip
    #: Every node type it has the rule of.
    KINDS: Tuple[str, ...] = (
        *PLAIN, *CHOSEN, *LISTS, *WEIGHED, *MOVED, *TAKEN, "angleBetween", "blendTwoAttr", "choice", "combinationShape", "determinant", "normalize", "plusMinusAverage", "rotateVector", "vectorProduct",
    )  # fmt: skip

    @classmethod
    @lru_cache(maxsize=None)
    def outputs(cls, kind: str) -> Tuple[str, ...]:
        """The numbers a node of type *kind* gives."""
        letters = cls.LETTERS.get(kind, "XYZ")
        if kind in cls.PLAIN or kind in cls.CHOSEN:
            said = cls.PLAIN[kind] if kind in cls.PLAIN else (cls.CHOSEN[kind][1],)
            return tuple(name for out in said for name in ([out.replace("@", letter) for letter in letters] if "@" in out else [out]))
        if kind == "plusMinusAverage":
            return ("output1D", "output2Dx", "output2Dy", "output3Dx", "output3Dy", "output3Dz")
        if kind == "angleBetween":
            return (*(f"{name}{axis}" for name in ("euler", "axis") for axis in letters), "angle")
        if kind in cls.LISTS or kind in cls.WEIGHED or kind in ("blendTwoAttr", "choice", "determinant"):
            return ("output",)
        if kind == "combinationShape":
            return ("outputWeight",)
        return tuple(f"output{axis}" for axis in (letters + "W" if kind in ("columnFromMatrix", "rowFromMatrix") else letters))

    @classmethod
    @lru_cache(maxsize=None)
    def _rules(cls) -> Dict[str, List[Tuple[str, Tuple[int, ...], str, ast.AST, Dict[str, str], List[ast.AST]]]]:
        """``{what a node is at its top: [(type, settings, output, rule, its reads, the sides of
        the rule that are that)]}`` of :attr:`WRITTEN`: whole rules first, then what is left of
        one whose choice numbers make."""
        from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr

        whole: Dict[str, list] = {}
        parts: Dict[str, list] = {}
        for kind, settings in cls.WRITTEN:
            out = cls.outputs(kind)[0]
            said, reads = cls.given(kind, out, settings, (0, 1) if cls.places(kind, out) else ())
            rule = ast.parse(RigExpr.reduce(said), mode="eval").body
            whole.setdefault(cls._head(rule), []).append((kind, settings, out, rule, reads, [rule]))
            sides: Dict[str, List[ast.AST]] = {}
            for side in cls._sides(rule):
                if not isinstance(side, (ast.Name, ast.Constant)):
                    sides.setdefault(cls._head(side), []).append(side)
            for head, held in sides.items():
                parts.setdefault(head, []).append((kind, settings, out, rule, reads, held))
        return {head: [*whole.get(head, ()), *parts.get(head, ())] for head in {**whole, **parts}}

    @classmethod
    def summed(cls, node: ast.AST, keyed: Collection[str]) -> Optional[Dict[str, ast.AST]]:
        """What a ``blendWeighted`` reads to give what the expression *node* says, where it is
        what Maya makes one for: ``{plug: part}`` of two or more numbers of key curves (*keyed*,
        by name) added up, each by a weight of its own; ``None`` for any other.

        Example:
            >>> reads = MaFunctions.summed(ast.parse("one + two * 0.5", mode="eval").body, ("one", "two"))
            >>> {plug: ast.unparse(part) for plug, part in reads.items()}
            {'input[0]': 'one', 'input[1]': 'two', 'weight[1]': '0.5'}
        """
        terms, reads = [(node, 1.0)], {}
        while isinstance(terms[0][0], ast.BinOp) and isinstance(terms[0][0].op, (ast.Add, ast.Sub)):
            both, way = terms[0]
            terms[:1] = [(both.left, way), (both.right, way if isinstance(both.op, ast.Add) else -way)]
        for at, (term, way) in enumerate(terms):
            sides = [term.left, term.right] if isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult) else [term]
            curve = next((side for side in sides if getattr(side, "id", None) in keyed), None)
            if curve is None or len(terms) < 2:
                return None
            reads[f"input[{at}]"] = curve
            rest = next((side for side in sides if side is not curve), None)
            if way < 0.0:
                rest = ast.Constant(-1.0 * rest.value if isinstance(rest, ast.Constant) else -1.0) if rest is None or isinstance(rest, ast.Constant) else ast.BinOp(rest, ast.Mult(), ast.Constant(-1.0))
            if rest is not None:
                reads[f"weight[{at}]"] = rest
        return reads

    @classmethod
    def written(cls, node: ast.AST) -> Optional[Tuple[str, Tuple[int, ...], str, Dict[str, ast.AST]]]:
        """The node that gives what the expression *node* says (``RigExpr.reduce``'s form), by
        the rules it is read by: ``(its type, its settings, its output, {plug: what it reads})``;
        ``None`` where no one node of :attr:`WRITTEN` does. A sum, a least and a most of many
        are one node's. A bare quotient, a bare remainder and a bare arc sine are no node's: each
        node tells apart what has no answer. What is multiplied by one over a number is divided by
        it (:meth:`_divisor`).

        Example:
            >>> kind, settings, out, reads = MaFunctions.written(ast.parse("a * 2.0", mode="eval").body)
            >>> kind, settings, out, {plug: ast.unparse(part) for plug, part in reads.items()}
            ('multiplyDivide', (1,), 'outputX', {'input1X': 'a', 'input2X': '2.0'})
        """
        by = cls._divisor(node)
        if by is not None:
            return "multiplyDivide", (2,), "outputX", {"input1X": node.left, "input2X": ast.Constant(by)}
        terms = cls._terms(node)
        for kind, settings, out, said, reads, sides in cls._rules().get(cls._head(node), ()):
            if len(terms) > 2 and cls.places(kind, out):
                array = reads["v0"].partition("[")[0]
                return kind, settings, out, {f"{array}[{at}]": term for at, term in enumerate(terms)}
            for side in sides:
                held: Dict[str, ast.AST] = {}
                if cls._alike(side, node, reads, held) and (side is said or cls._settles(said, held, node)):
                    return kind, settings, out, {plug: held[name] for name, plug in reads.items()}
        return None

    @staticmethod
    def _divisor(node: ast.AST) -> Optional[float]:
        """What the product *node* divides by, where its factor is no number a person types and one
        over it is (``MaText.typed``). A node holds its numbers in single precision, where 0.24 by
        one over 0.24 is a step short of 1: a switch at the end of its slider was all but off."""
        factor, sign = node.right if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) else None, 1.0
        if isinstance(factor, ast.UnaryOp) and isinstance(factor.op, ast.USub):  # one below zero, as Python spells it
            factor, sign = factor.operand, -1.0
        if not isinstance(factor, ast.Constant) or not factor.value or float(f"{factor.value:.6g}") == factor.value:
            return None
        by = MaText.typed(sign / factor.value)
        return by if by == float(f"{by:.6g}") and abs(by) > 1e-5 else None  # a node divides by no less

    @classmethod
    def places(cls, kind: str, attr: str) -> Optional[str]:
        """The list of inputs a node of type *kind* works out *attr* from; ``None`` for one
        that has none."""
        if kind == "plusMinusAverage":
            return f"input{attr[6:8]}"
        if kind == "combinationShape":
            return "inputWeight"
        return "input" if kind in cls.LISTS or kind in cls.WEIGHED or kind in ("blendTwoAttr", "choice") else None

    @classmethod
    @lru_cache(maxsize=4096)
    def given(cls, kind: str, attr: str, settings: Tuple[int, ...] = (), places: Tuple[int, ...] = ()) -> Optional[Rule]:
        """``(what a node of type *kind* gives at *attr*, {variable: what it reads})``;
        ``None`` where it gives no such number, or is set some way it has none.

        Parameters:
            kind: The node's type (:attr:`KINDS`).
            attr: The output's long name.
            settings: The value of each of the node's :attr:`SETTINGS`.
            places: The places filled of the list it reads (:meth:`places`).
        """
        if attr not in cls.outputs(kind):
            return None
        letters = cls.LETTERS.get(kind, "XYZ") + "W"
        at = letters.index(attr[-1]) if attr[-1] in letters else 0
        if kind in cls.PLAIN:
            rules = cls.PLAIN[kind]
            return cls._read(rules[attr] if attr in rules else rules[f"{attr[:-1]}@"].replace("@", attr[-1]))
        if kind in cls.CHOSEN:
            rules = cls.CHOSEN[kind][2]
            return cls._read(rules[settings[0]].replace("@", attr[-1])) if 0 <= settings[0] < len(rules) else None
        if kind in cls.LISTS or kind in ("plusMinusAverage", "combinationShape"):
            return cls._listed(kind, attr, settings, places)
        if kind in cls.WEIGHED:
            sides = {f"{name}{place}": f"{array}[{place}]" for place in places for name, array in (("v", "input"), ("w", cls.WEIGHED[kind]))}
            return " + ".join(f"v{place} * w{place}" for place in places) or "0", sides
        if kind == "blendTwoAttr":
            sides = ["v0" if 0 in places else "0", "v1" if 1 in places else "0"]
            return f"lerp({sides[0]}, {sides[1]}, attributesBlender)", {**{f"v{i}": f"input[{i}]" for i in (0, 1) if i in places}, "attributesBlender": "attributesBlender"}
        if kind == "choice":
            return cls._picked(places)
        if kind in cls.MOVED:
            vector = cls._three("inPoint" if kind == "pointMatrixMult" else "input")
            return cls._moved(vector, cls.MOVED[kind], at, not settings[0] if settings else kind == "multiplyPointByMatrix")
        if kind in cls.TAKEN:
            line = settings[0] if settings else 3
            sign = "-" if kind == "axisFromMatrix" and line > 2 else ""
            line -= 3 if sign else 0
            return f"{sign}m", {"m": (cls.TAKEN[kind], at, line) if kind == "columnFromMatrix" else (cls.TAKEN[kind], line, at)}
        if kind == "determinant":  # a place's fourth column is none, none, none and one
            rows = [[f"m{row}{column}" for column in range(3)] for row in range(3)]
            return cls._dot(rows[0], cls._cross(rows[1], rows[2])), {f"m{row}{column}": ("input", row, column) for row in range(3) for column in range(3)}
        if kind == "normalize":
            return cls._read(cls._unit(cls._three("input"))[at])
        if kind == "angleBetween":
            return cls._between(attr)
        return cls._turned(at, settings[0]) if kind == "rotateVector" else cls._product(at, *settings)

    @classmethod
    def _listed(cls, kind: str, attr: str, settings: Tuple[int, ...], places: Tuple[int, ...]) -> Rule:
        """What a node that takes a list gives: nothing of none."""
        held, how = [f"v{i}" for i in range(len(places))], cls.LISTS.get(kind)
        if kind == "combinationShape":
            how = lambda held: cls._combined(settings[0], held)  # noqa: E731
        elif how is None:
            how = {1: cls.LISTS["sum"], 2: " - ".join, 3: cls.LISTS["average"]}.get(settings[0], lambda _held: "0")
        array = cls.places(kind, attr)
        leaf = f".{array}{attr[-1]}" if attr[-1] in "xyz" else ""
        said = how(held) if held else "0"
        return said, {name: f"{array}[{place}]{leaf}" for name, place in zip(held, places) if said != "0"}

    @classmethod
    def _picked(cls, places: Tuple[int, ...]) -> Rule:
        """A ``choice``'s: the input its selector (rounded) names, nothing where that is empty."""
        said = "0"
        for index, place in reversed(list(enumerate(sorted(places)))):
            said = f"select(round(selector) == {place}, v{index}, {said})"
        return said, {"selector": "selector", **{f"v{index}": f"input[{place}]" for index, place in enumerate(sorted(places))}}

# !/usr/bin/python
# coding=utf-8
"""What a ``transform/matrix`` record's expression says, as data (:class:`RigMatrix`).

A matrix expression is a product, in the source's row order (``a * b`` applies ``a``
first), of the worlds of the nodes its roles name, constants (``kN``, the record's
``constants``) and eight calls: ``inverse(m)``, ``blend(m, toward, weight, ...)``,
``sum(m, weight, ...)``, ``aim(m, ...)``, ``pin(mesh, u, v, ...)``, ``carry(m, mesh, ...)``,
and the two that make a matrix of numbers the record's plugs drive, ``compose(...)`` and
``rows(...)``. Every host reads it and writes it through here, so no two read it apart.
"""

import ast
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from pythontk.core_utils.engines.rig_graph.rig_expr import RigExpr
from pythontk.core_utils.engines.rig_graph.rig_model import RigRefusal

#: One factor: ``("node", role)``, ``("const", index)``, ``("inverse", terms)``,
#: ``("blend", terms, terms, weight, {part: share})``, ``("sum", ((terms, weight), ...))``,
#: ``("aim", terms, {word: value})``, ``("pin", ("node", role), u, v, {word: value})``,
#: ``("carry", terms, ("node", role), {word: value})``, ``("compose", {part: three numbers})``,
#: ``("rows", twelve numbers)``.
Term = Tuple[Any, ...]


class RigMatrix:
    """The words of a matrix expression, both ways: :meth:`terms` reads one, :meth:`text`
    writes one, and each gives back what the other took.

    ``aim(m, ...)`` is *m* turned in its own space, its size and shear kept: its *axis* by
    the least turn onto the primary way, then about that axis until *up_axis* lies as near
    the secondary way as it can; *weight* of that turn is taken (``on`` 0 takes none), and
    the whole then stands in ``pre * post``. A way is *vector* as a point of *to* seen from
    *m* (``aim``) or as a direction of it (``align``); the primary one may be neither
    (``lock``: *axis* stays), and the secondary one none. A primary way of no length turns
    nothing at all.

    ``blend(m, toward, weight, ...)`` is *m* with each of its :attr:`PARTS` taken *weight* of
    the way to *toward*'s (a turn by the shortest arc), times that part's own share where one is
    said (``rotate=0.5``; a shear's is the size's, unsaid). From no matrix (``k0``, identity)
    whole toward another, with shares of 0 and 1, it is some parts of that one.

    ``transpose(m)`` is *m* with its rows for its columns, all four: of a turn alone, its inverse;
    of any other, where it stood is no place in it.

    ``sum(m, weight, ...)`` is its matrices added number by number, each times the weight after
    it: of weights that add up to 1, between them as they stand, a turn cut short.

    ``pin(a, u, v, map="", split=2)`` is the frame the mesh node *a* carries has at the place *u*,
    *v* of its UV map *map* (the first, unsaid), in that node's own space, so ``pin(a, u, v) * a``
    stands in the world: its X off the mesh, its Z the way U runs. The place is found on the
    mesh as it rests, its faces of four parted by *split* (a mesh's, as a rivet's), and goes
    with it as it bends.

    ``carry(m, a, along="edge", map="", split=2)`` is *m*, told in the own space of the mesh node
    *a*, as that mesh takes it along where it bends: by what becomes of the frame it has at the
    place that, as it rests, is nearest to where *m* stands; so ``carry(m * inverse(a), a) * a``
    is *m* on a mesh nothing bends. That frame is a pin's, its Z along the first edge of its face
    (``edge``) or the way U runs in *map* (``u``).

    ``compose(translate=(...), rotate=(...), scale=(...))`` is the matrix of those numbers, sized,
    then turned (degrees, in xyz), then moved; ``rows((...), (...), (...), (...))`` the one whose
    rows they are, its fourth column that of any place. Each number is in the constants' units.

    Example:
        >>> RigMatrix.terms("k0 * a * inverse(b)")
        [('const', 0), ('node', 'a'), ('inverse', [('node', 'b')])]
        >>> RigMatrix.aim("a", to="b", up_mode="align", up_vector=(0, 1, 0), weight="1.0")
        "aim(a, to=b, up_mode='align', up_vector=(0.0, 1.0, 0.0))"
    """

    #: An aim's words, each what kind of value it takes (its choices, where it is one) and
    #: what it is where the expression says nothing of it.
    AIM: Tuple[Tuple[str, Any, Any], ...] = (
        ("on", "number", 1.0),
        ("weight", "number", 1.0),
        ("axis", "vector", (1.0, 0.0, 0.0)),
        ("mode", ("lock", "aim", "align"), "aim"),
        ("vector", "vector", (0.0, 0.0, 0.0)),
        ("to", "matrix", None),
        ("up_axis", "vector", (0.0, 1.0, 0.0)),
        ("up_mode", ("none", "aim", "align"), "none"),
        ("up_vector", "vector", (0.0, 0.0, 0.0)),
        ("up", "matrix", None),
        ("pre", "matrix", None),
        ("post", "matrix", None),
    )

    #: The words of one matrix whole: its inverse, and its rows for its columns.
    WHOLE: Tuple[str, ...] = ("inverse", "transpose")
    #: A pin's words, and what each is where the expression says nothing of it.
    PIN: Tuple[Tuple[str, Any], ...] = (("map", ""), ("split", 2))
    #: What the frame a mesh carries something by may lie along, and what else ``carry`` says.
    ALONG: Tuple[str, ...] = ("edge", "u")
    CARRY: Tuple[Tuple[str, Any], ...] = (("along", ALONG[0]), *PIN)

    #: The parts a matrix is of, in the order they multiply back into it.
    PARTS: Tuple[str, ...] = ("scale", "shear", "rotate", "translate")
    #: What a ``compose`` says, and each part's numbers where it says none.
    COMPOSED: Tuple[Tuple[str, Tuple[str, str, str]], ...] = (("translate", ("0.0",) * 3), ("rotate", ("0.0",) * 3), ("scale", ("1.0",) * 3))

    @classmethod
    def terms(cls, expr: str) -> List[Term]:
        """The factors of *expr*, first to last. Raises ``ptk.RigRefusal`` for what it
        has no word for."""
        try:
            return cls._terms(ast.parse(str(expr).strip(), mode="eval").body)
        except SyntaxError as error:
            raise RigRefusal(f"no matrix expression: {error.msg}") from error

    @classmethod
    def _terms(cls, node: ast.AST) -> List[Term]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return cls._terms(node.left) + cls._terms(node.right)
        if isinstance(node, ast.Name):
            return [("const", int(node.id[1:])) if re.fullmatch(r"k\d+", node.id) else ("node", node.id)]
        if isinstance(node, ast.Call):
            name, args = getattr(node.func, "id", None), node.args
            if name in cls.WHOLE and len(args) == 1 and not node.keywords:
                return [(name, cls._terms(args[0]))]
            if name == "blend" and len(args) == 3 and all(word.arg in cls.PARTS for word in node.keywords):
                return [("blend", cls._terms(args[0]), cls._terms(args[1]), ast.unparse(args[2]), {word.arg: ast.unparse(word.value) for word in node.keywords})]
            if name == "sum" and args and len(args) % 2 == 0 and not node.keywords:
                return [("sum", tuple((cls._terms(one), ast.unparse(weight)) for one, weight in zip(args[::2], args[1::2])))]
            if name == "aim" and len(args) == 1:
                return [("aim", cls._terms(args[0]), cls._said(node.keywords))]
            words = {("pin", 3): cls.PIN, ("carry", 2): cls.CARRY}.get((str(name), len(args)))
            if words is not None and all(word.arg in dict(words) for word in node.keywords):
                on = args[name == "carry"]
                mesh = cls._terms(on)[0] if isinstance(on, ast.Name) else ("",)
                said = {**dict(words), **{str(word.arg): cls._literal(word.value) for word in node.keywords}}
                if mesh[0] == "node" and said.get("along", cls.ALONG[0]) in cls.ALONG:
                    return [("pin", mesh, ast.unparse(args[1]), ast.unparse(args[2]), said) if name == "pin" else ("carry", cls._terms(args[0]), mesh, said)]
            if name == "compose" and not args and all(word.arg in dict(cls.COMPOSED) for word in node.keywords):
                return [("compose", {**dict(cls.COMPOSED), **{str(word.arg): cls._three(word.value) for word in node.keywords}})]
            if name == "rows" and len(args) == 4 and not node.keywords:
                return [("rows", tuple(number for row in args for number in cls._three(row)))]
        raise RigRefusal(f"no matrix form for {ast.unparse(node)!r}")

    @staticmethod
    def _literal(node: ast.AST) -> Any:
        """What *node* says outright: a word, a number, a vector."""
        try:
            return ast.literal_eval(node)
        except (ValueError, TypeError) as error:
            raise RigRefusal(f"{ast.unparse(node)!r} is no word, number or vector") from error

    @staticmethod
    def _three(node: ast.AST) -> Tuple[str, ...]:
        if not isinstance(node, ast.Tuple) or len(node.elts) != 3:
            raise RigRefusal(f"three numbers, not {ast.unparse(node)!r}")
        return tuple(ast.unparse(number) for number in node.elts)

    @classmethod
    def _said(cls, keywords: Sequence[ast.keyword]) -> Dict[str, Any]:
        """Every word of an aim, as given or as it is unsaid."""
        kinds, said = {word: kind for word, kind, _ in cls.AIM}, {word: unsaid for word, _, unsaid in cls.AIM}
        for given in keywords:
            kind = kinds.get(given.arg)
            if kind == "matrix":
                said[given.arg] = cls._terms(given.value)
            elif kind == "number":
                said[given.arg] = ast.unparse(given.value)
            elif kind is not None:
                value = cls._literal(given.value)
                three = isinstance(value, (tuple, list)) and len(value) == 3 and all(isinstance(number, (int, float)) for number in value)
                if not three if kind == "vector" else value not in kind:
                    raise RigRefusal(f"an aim's {given.arg} is not {value!r}")
                said[given.arg] = tuple(map(float, value)) if kind == "vector" else value
            else:
                raise RigRefusal(f"an aim has no {given.arg!r}")
        return said

    @classmethod
    def text(cls, terms: Sequence[Term]) -> str:
        """*terms* as an expression (:meth:`terms`, the other way)."""
        if not terms:
            raise ValueError("an empty matrix product")
        return " * ".join(cls._text(term) for term in terms)

    @classmethod
    def _text(cls, term: Term) -> str:
        kind = term[0]
        if kind == "node":
            return str(term[1])
        if kind == "const":
            return f"k{term[1]}"
        if kind in cls.WHOLE:
            return f"{kind}({cls.text(term[1])})"
        if kind == "blend":
            return cls.blend(cls.text(term[1]), cls.text(term[2]), term[3], **term[4])
        if kind == "sum":
            return cls.sum((cls.text(one), weight) for one, weight in term[1])
        if kind == "pin":
            return cls.pin(str(term[1][1]), *term[2:4], **term[4])
        if kind == "carry":
            return cls.carry(cls.text(term[1]), str(term[2][1]), **term[3])
        if kind == "compose":
            return cls.compose(**term[1])
        if kind == "rows":
            return cls.rows(term[1])
        matrices = {word for word, held, _ in cls.AIM if held == "matrix"}
        return cls.aim(cls.text(term[1]), **{w: cls.text(v) if w in matrices and v else v for w, v in term[2].items()})

    @classmethod
    def share(cls, shares: Mapping[str, Any], part: str) -> str:
        """How much of its weight a blend that says *shares* gives *part*."""
        return str(shares.get(part, cls.share(shares, "scale") if part == "shear" else "1.0"))

    @classmethod
    def blend(cls, matrix: str, toward: str, weight: Any, **shares: Any) -> str:
        """``blend(matrix, toward, weight, ...)``, a share that says what none says left out."""
        said = {part: cls.share(shares, part) for part in cls.PARTS}
        kept = [f"{part}={said[part]}" for part in reversed(cls.PARTS) if cls.number(said[part]) != 1.0 and part != "shear"]
        if not cls._same(said["shear"], said["scale"]):
            kept.append(f"shear={said['shear']}")
        return f"blend({', '.join([matrix, toward, str(weight), *kept])})"

    @staticmethod
    def sum(parts: Iterable[Tuple[str, Any]]) -> str:
        """``sum(...)`` of each ``(matrix, weight)`` of *parts*."""
        return f"sum({', '.join(f'{one}, {weight}' for one, weight in parts)})"

    @classmethod
    def pin(cls, mesh: str, u: Any, v: Any, **said: Any) -> str:
        """``pin(mesh, u, v, ...)`` of the words *said*, one that says what no word says left out."""
        return f"pin({', '.join([mesh, str(u), str(v), *cls._kept(cls.PIN, said)])})"

    @classmethod
    def carry(cls, matrix: str, mesh: str, **said: Any) -> str:
        """``carry(matrix, mesh, ...)`` of the words *said*, as :meth:`pin`."""
        return f"carry({', '.join([matrix, mesh, *cls._kept(cls.CARRY, said)])})"

    @staticmethod
    def _kept(words: Sequence[Tuple[str, Any]], said: Mapping[str, Any]) -> List[str]:
        return [f"{word}={said[word]!r}" for word, unsaid in words if said.get(word, unsaid) != unsaid]

    @classmethod
    def compose(cls, **said: Sequence[Any]) -> str:
        """``compose(...)`` of the parts *said*, three numbers each, one that is none left out."""
        kept = []
        for part, unsaid in cls.COMPOSED:
            numbers = [str(number) for number in said.get(part, unsaid)]
            if not all(map(cls._same, numbers, unsaid)):
                kept.append(f"{part}=({', '.join(numbers)})")
        return f"compose({', '.join(kept)})"

    @staticmethod
    def rows(numbers: Sequence[Any]) -> str:
        """``rows(...)`` of twelve *numbers*, three a row."""
        said = [", ".join(map(str, numbers[at : at + 3])) for at in range(0, 12, 3)]
        return f"rows(({'), ('.join(said)}))"

    @classmethod
    def _same(cls, one: Any, other: Any) -> bool:
        return str(one) == str(other) or cls.number(one) is not None and cls.number(one) == cls.number(other)

    @classmethod
    def aim(cls, matrix: str, **said: Any) -> str:
        """``aim(matrix, ...)`` of the words *said*, a matrix or a number as its text; one
        that says what no word says is left out."""
        out = [matrix]
        for word, kind, unsaid in cls.AIM:
            value = said.pop(word, unsaid)
            if kind == "matrix":
                if value:
                    out.append(f"{word}={value}")
            elif kind == "number":
                if cls.number(value) != unsaid:
                    out.append(f"{word}={value}")
            elif kind == "vector":
                value = tuple(float(v) + 0.0 for v in value)
                if value != unsaid:
                    out.append(f"{word}={value!r}")
            elif value != unsaid:
                out.append(f"{word}={value!r}")
        if said:
            raise ValueError(f"an aim has no {sorted(said)[0]!r}")
        return f"aim({', '.join(out)})"

    @staticmethod
    def number(value: Any) -> Optional[float]:
        """The number *value* is or spells (``"(-2)"`` too), ``None`` for one worked out."""
        try:
            return float(value.strip("()") if isinstance(value, str) else value)
        except (TypeError, ValueError):
            return None

    @classmethod
    def each(cls, terms: Sequence[Term], change: Callable[[Term], Term], length: float = 1.0) -> List[Term]:
        """*terms* with every node and constant, at any depth, as *change* gives it, first to
        last, and each length it says (a point an aim is told, a move) times *length*."""

        def sized(numbers: Sequence[str]) -> Tuple[str, ...]:
            return tuple(numbers) if length == 1.0 else tuple(RigExpr.reduce(f"({number}) * {length!r}") for number in numbers)

        out: List[Term] = []
        for term in terms:
            if term[0] in cls.WHOLE:
                term = (term[0], cls.each(term[1], change, length))
            elif term[0] == "blend":
                term = ("blend", cls.each(term[1], change, length), cls.each(term[2], change, length), *term[3:])
            elif term[0] == "sum":
                term = ("sum", tuple((cls.each(one, change, length), weight) for one, weight in term[1]))
            elif term[0] == "pin":
                term = ("pin", change(term[1]), *term[2:])
            elif term[0] == "carry":
                term = ("carry", cls.each(term[1], change, length), change(term[2]), term[3])
            elif term[0] == "compose":
                term = ("compose", {**term[1], "translate": sized(term[1]["translate"])})
            elif term[0] == "rows":
                term = ("rows", (*term[1][:9], *sized(term[1][9:])))
            elif term[0] == "aim":
                inner, said = cls.each(term[1], change, length), cls.within(term[2], lambda held: cls.each(held, change, length))
                for point, mode in (("vector", "mode"), ("up_vector", "up_mode")):
                    if said[mode] == "aim":  # a direction has no length
                        said[point] = tuple(v * length for v in said[point])
                term = ("aim", inner, said)
            else:
                term = change(term)
            out.append(term)
        return out

    @classmethod
    def within(cls, said: Mapping[str, Any], change: Callable[[Any], Any]) -> Dict[str, Any]:
        """An aim's words *said*, each matrix there is as *change* gives it."""
        matrices = {word for word, kind, _ in cls.AIM if kind == "matrix"}
        return {word: change(value) if word in matrices and value is not None else value for word, value in said.items()}

# !/usr/bin/python
# coding=utf-8
"""A program said in numbers and vectors alone (:class:`_RigProgramSpelling`), for a host
whose own language has no turn, no table and not every word."""

from __future__ import annotations

import ast
import copy
from typing import Any, Callable, Collection, Dict, List, Mapping, Sequence, Tuple


class _RigProgramSpelling:
    """One text spelled over the *words* a host has (``RigProgram.spelled_out``): each ``Rot``
    in two locals, its quaternion's x y z and its w, each other word its definition, each
    table read an expression of its values. What a spelling states more than once (an operand
    of a definition, a turn's parts) is held in a local of its own, declared ahead of the
    statement, or, of what one side of a choice alone works out, on that side (:meth:`_chosen`):
    what a test guards (``unit(1.0 / a) if a != 0.0 else v``) is worked out behind it still."""

    #: Each type's value before anything is worked out.
    NOTHING = {"float": "0.0", "int": "0", "bool": "0 > 1", "Vec": "Vec(0.0, 0.0, 0.0)"}

    def __init__(self, program: type, words: Collection[str], tables: Sequence[Mapping[str, Any]]):
        self.program, self.words, self.tables = program, words, tables
        self.kinds: Dict[str, str] = {}  # each local's type, as the text holds it
        self.parts: Dict[str, Tuple[str, str]] = {}  # each turn's: (its x y z, its w)
        self.names: set = set()
        self.ahead: List[ast.stmt] = []
        self.changed = False

    @staticmethod
    def _read(text: str) -> ast.expr:
        return ast.parse(text, mode="eval").body

    def _kind(self, node: ast.expr) -> str:
        return self.program.kind(ast.unparse(node), self.kinds) or "float"

    def _fresh(self) -> str:
        k = 1
        while f"s{k}" in self.names:
            k += 1
        self.names.add(f"s{k}")
        return f"s{k}"

    def _declare(self, name: str, kind: str, value: ast.expr) -> str:
        self.ahead.append(ast.AnnAssign(ast.Name(name, ast.Store()), ast.Name(kind, ast.Load()), value, 1))
        return name

    def _held(self, node: ast.expr) -> ast.expr:
        """*node* as a name (a number stays one): a local that holds it, where it is none."""
        if isinstance(node, (ast.Name, ast.Constant)):
            return node
        kind, name = self._kind(node), self._fresh()
        self.kinds[name] = kind
        if kind == "Rot":
            self._turned(name, node)
        else:
            self._declare(name, kind, self._value(node))
        return ast.Name(name, ast.Load())

    def _turned(self, name: str, node: ast.expr) -> None:
        """The turn local *name* declared as the turn *node*, in two locals."""
        said = self._turn(node)
        self.parts.setdefault(name, (self._fresh(), self._fresh()))
        for part, kind, value in zip(self.parts[name], ("Vec", "float"), said):
            self._declare(part, kind, self._read(value))

    def _parts(self, node: ast.expr) -> Tuple[str, str]:
        return self.parts[self._held(node).id]

    def _apart(self, spell: Callable[[ast.expr], Any], node: ast.expr) -> Tuple[List[ast.stmt], Any]:
        """``(the statements *spell* needs ahead of it, what it says of *node*)``."""
        ahead, self.ahead = self.ahead, []
        said = spell(node)
        made, self.ahead = self.ahead, ahead
        return made, said

    @staticmethod
    def _put(name: str, value: ast.expr) -> ast.stmt:
        return ast.Assign([ast.Name(name, ast.Store())], value)

    def _chosen(self, node: ast.IfExp, kinds: Sequence[str], spell: Callable[[ast.expr], List[ast.expr]]) -> List[ast.expr]:
        """A choice of sides *spell* says as an expression for each of *kinds*: a choice still
        where no side needs a local, else a local for each, set by a statement."""
        test = self._value(node.test)
        sides = [self._apart(spell, side) for side in (node.body, node.orelse)]
        if not any(ahead for ahead, _said in sides):
            return [ast.IfExp(copy.deepcopy(test), one, other) for one, other in zip(*(said for _ahead, said in sides))]
        names = [self._declare(self._fresh(), kind, self._read(self.NOTHING[kind])) for kind in kinds]
        self.kinds.update(zip(names, kinds))
        self.ahead.append(ast.If(test, *([*ahead, *map(self._put, names, said)] for ahead, said in sides)))
        return [ast.Name(name, ast.Load()) for name in names]

    def _joined(self, node: ast.BoolOp) -> ast.expr:
        """Tests joined, each side past the first worked out only where those before it leave
        it to be."""
        sides = [self._apart(self._value, side) for side in node.values]
        self.ahead += sides[0][0]
        if not any(ahead for ahead, _said in sides[1:]):
            return ast.BoolOp(node.op, [said for _ahead, said in sides])
        name = self._fresh()
        self.kinds[name] = "bool"
        self._declare(name, "bool", self._read(self.NOTHING["bool"]))
        so_far = lambda value: ast.IfExp(value, self._read("1 > 0"), self._read("0 > 1"))  # noqa: E731 -- a number is a test too
        self.ahead.append(self._put(name, so_far(sides[0][1])))
        for ahead, said in sides[1:]:
            held = ast.Name(name, ast.Load())
            test = held if isinstance(node.op, ast.And) else ast.UnaryOp(ast.Not(), held)
            self.ahead.append(ast.If(test, [*ahead, self._put(name, so_far(said))], []))
        return ast.Name(name, ast.Load())

    def _defined(self, node: ast.Call) -> ast.expr:
        """A call to a defined word as its definition over what it is given."""
        params, expression = self.program.DEFINED[node.func.id]
        given = dict(zip(params, map(self._held, node.args)))

        class Named(ast.NodeTransformer):
            def visit_Name(self, part: ast.Name) -> ast.expr:
                return given.get(part.id, part)

            def visit_Call(self, part: ast.Call) -> ast.expr:
                part.args = [self.visit(arg) for arg in part.args]
                return part

        return Named().visit(self._read(expression))

    def _turn(self, node: ast.expr) -> Tuple[str, str]:
        """``(its x y z, its w)``, the turn *node* as two expressions."""
        if isinstance(node, ast.Name):
            return self.parts[node.id]
        if isinstance(node, ast.BinOp):
            (v, w), (by, turn) = self._parts(node.left), self._parts(node.right)
            return f"{v} * {turn} + {by} * {w} + ({by} ^ {v})", f"{w} * {turn} - {v} * {by}"
        if isinstance(node, ast.IfExp):
            return tuple(map(ast.unparse, self._chosen(node, ("Vec", "float"), lambda side: list(map(self._read, self._parts(side))))))
        if node.func.id in self.program.DEFINED:
            return self._turn(self._defined(node))
        v, w = (ast.unparse(self._held(part)) for part in (ast.Call(ast.Name("Vec", ast.Load()), node.args[:3], []), node.args[3]))
        size = self._held(self._read(f"sqrt({v} * {v} + {w} * {w})")).id
        return f"{v} / ({size} if {size} != 0 else 1.0)", f"{w} / {size} if {size} != 0 else 1.0"

    def _value(self, node: ast.expr) -> ast.expr:
        """*node*, no turn, spelled."""
        if isinstance(node, ast.Attribute) and self.kinds.get(node.value.id) == "Rot":
            v, w = self.parts[node.value.id]
            return self._read(w if node.attr == "w" else f"{v}.{node.attr}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult) and self._kind(node.right) == "Rot":
            v, (by, w) = self._held(node.left).id, self._parts(node.right)
            return self._read(f"{v} + (({by} ^ {v}) * {w} + ({by} ^ ({by} ^ {v}))) * 2.0")
        if isinstance(node, ast.Call) and node.func.id == self.program.LOOKUP:
            self.changed = True
            at = [ast.unparse(self._held(ast.Call(ast.Name("float", ast.Load()), [arg], []))) for arg in node.args[1:]]
            return self._read(self.program.lookup_expression(self.tables[node.args[0].value], at))
        if isinstance(node, ast.Call) and node.func.id in self.program.DEFINED and node.func.id not in self.words:
            self.changed = True
            return self._value(self._defined(node))
        if isinstance(node, ast.IfExp):
            return self._chosen(node, (self._kind(node),), lambda side: [self._value(side)])[0]
        if isinstance(node, ast.BoolOp):
            return self._joined(node)
        if isinstance(node, ast.Compare) and len(node.ops) > 1:  # tests joined, each number between two of them told in both
            sides = [node.left, *node.comparators]
            return self._joined(ast.BoolOp(ast.And(), [ast.Compare(copy.deepcopy(one), [op], [copy.deepcopy(other)]) for one, op, other in zip(sides, node.ops, sides[1:])]))
        for name, held in ast.iter_fields(node):
            if isinstance(held, ast.expr):
                setattr(node, name, self._value(held))
            elif isinstance(held, list):
                setattr(node, name, [self._value(one) if isinstance(one, ast.expr) else one for one in held])
        return node

    # -- statements -----------------------------------------------------------------

    def spelled(self, text: str) -> str:
        tree = ast.parse(text)
        self.names.update(node.id for node in ast.walk(tree) if isinstance(node, ast.Name))
        body = self._block(tree.body)
        return ast.unparse(ast.fix_missing_locations(ast.Module(body, []))) if self.changed else text

    def _block(self, body: Sequence[ast.stmt]) -> List[ast.stmt]:
        out: List[ast.stmt] = []
        for node in body:
            held, self.ahead = self.ahead, []
            said = self._statement(node)
            out += [*self.ahead, *said]
            self.ahead = held
        return out

    def _statement(self, node: ast.stmt) -> List[ast.stmt]:
        if isinstance(node, (ast.AnnAssign, ast.Assign)):
            target = node.target if isinstance(node, ast.AnnAssign) else node.targets[0]
            name = getattr(target, "id", None)
            if isinstance(node, ast.AnnAssign):
                self.kinds[name] = node.annotation.id
            if self.kinds.get(name) != "Rot":
                node.value = self._value(node.value)
                return [node]
            self.changed = True
            if any(getattr(part, "id", None) == name for part in ast.walk(node.value)):  # both parts of what it was
                node.value = self._held(node.value) if not isinstance(node.value, ast.Name) else node.value
            said = self._turn(node.value)
            declares = isinstance(node, ast.AnnAssign)
            parts = self.parts.setdefault(name, (self._fresh(), self._fresh()))
            return [ast.parse(f"{part}: {kind} = {value}" if declares else f"{part} = {value}").body[0] for part, kind, value in zip(parts, ("Vec", "float"), said)]
        if isinstance(node, ast.If):
            node.test = self._value(node.test)
            node.body, node.orelse = self._block(node.body), self._block(node.orelse)
        elif isinstance(node, ast.While):
            node.test = self._value(node.test)
            told, self.ahead = self.ahead, []
            node.body = self._block(node.body)
            if told:  # what the test is told by, told again each time round
                ends = ast.If(ast.UnaryOp(ast.Not(), node.test), [ast.Break()], [])
                node.test, node.body = self._read("1 > 0"), [*told, ends, *node.body]
        return [node]

# !/usr/bin/python
# coding=utf-8
"""A Maya ``expression``'s text as the rig graph's ``program`` (``RigProgram``): numbers,
vectors, branches and loops, read with no Maya, run, and written back as MEL.

What the text may call is :data:`MaExpression.CALLS` and nothing else: text that calls
more (a command, a script) is no program, and the expression's outputs keep what the
file was saved with.
"""

import ast
import copy
import keyword
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

from pythontk.core_utils.engines.rig_graph.rig_program import RigProgram


class MaExpression:
    """One expression: :attr:`program` is its text in the graph's form, :meth:`run` its outputs."""

    #: MEL's words, as the program states them (``{0}`` its first argument).
    CALLS: Dict[str, str] = {
        **{name: name for name in (
            "abs", "acos", "asin", "atan", "atan2", "ceil", "cos", "exp", "floor", "fmod", "hypot", "log", "log10",
            "max", "min", "pow", "sin", "sqrt", "tan", "trunc", "sign", "float", "int", "mag", "unit", "rot", "angle",
            "linstep", "smoothstep", "dot", "cross",
        )},
        "cosd": "cos(radians({0}))", "sind": "sin(radians({0}))", "tand": "tan(radians({0}))",
        "acosd": "degrees(acos({0}))", "asind": "degrees(asin({0}))", "atand": "degrees(atan({0}))",
        "atan2d": "degrees(atan2({0}, {1}))", "clamp": "clamp({2}, {0}, {1})", "deg_to_rad": "radians", "rad_to_deg": "degrees",
        "crossProduct": "cross({0}, {1})", "vector": "Vec",
    }  # fmt: skip
    #: The words that give MEL a float of whole numbers too, where the form gives a whole one
    #: (measured in 2025: ``max(1, 2) / 4`` is 0.5).
    FLOATS = frozenset(("abs", "max", "min"))
    TOKEN = re.compile(
        r"\s+|//[^\n]*|/\*.*?\*/|(?P<put>\.[IO]\[\d+\])|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>\$?[A-Za-z_]\w*)"
        r"|(?P<sign><<|>>|\+\+|--|[-+*/%^]=|[=!<>]=|&&|\|\||[-+*/%^=<>!?:;,.(){}])",
        re.S,
    )
    TYPES = {"int": "int", "float": "float", "vector": "Vec"}
    TURNS = RigProgram.TURNS  # of all its loops, each time it runs
    #: Infix, the loosest first, as Maya runs MEL (measured in 2025): its cross product ``^``
    #: binds looser than its arithmetic and comparisons and tighter than ``&&``, left to right,
    #: so ``a + b ^ c`` is ``(a + b) ^ c``.
    LEVELS = (("||",), ("&&",), ("^",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%"))
    #: The most :meth:`outputs` lets one formula grow to, its locals written out (parts of its
    #: tree), where the text itself is no longer.
    FOLDED = 1000
    #: Names a local cannot take in the program: it takes them with a ``_`` after.
    TAKEN = frozenset((*keyword.kwlist, "I", "O", *RigProgram.CLOCK))

    def __init__(self, text: str):
        self._words: List[tuple] = []
        at = 0
        while at < len(text):
            hit = self.TOKEN.match(text, at)
            if not hit:
                raise ValueError(f"cannot read {text[at:at + 20]!r}")
            if hit.lastgroup:
                self._words.append((hit.lastgroup, hit.group(hit.lastgroup)))
            at = hit.end()
        self._words += [("sign", ";"), ("end", "")]  # Maya takes a last statement with no ``;`` of its own
        self._at, self._kinds, self.lines = 0, {}, []  # type: ignore[var-annotated]
        self._steps: List[List[str]] = []  # each loop the reading is in: a for's step, a while's none
        # An output the text reads again (``a.ty = a.tx + 1``, once it has set ``a.tx``) is kept
        # in a local too: the form sets one and never reads it.
        locals_ = {self._local(word) for group, word in self._words if group == "name" and word.startswith("$")}
        again = dict.fromkeys(word[1:] for (group, word), after in zip(self._words, self._words[1:]) if group == "put" and word[1] == "O" and after[1] != "=")
        self._again = {}  # type: Dict[str, str]
        for put in again:
            self._again[put] = next(name for name in (f"out{put[2:-1]}{'_' * k}" for k in range(len(locals_) + 1)) if name not in locals_)
            self._kinds[self._again[put]] = "float"
            self._line(0, f"{self._again[put]}: float = 0.0")
        self._set: Set[str] = set()  # the outputs set by now, whichever way it went
        while self._see()[0] != "end":
            self._statement(0)
        #: The text in the graph's ``program`` form, written one way (MEL's parentheses are its own).
        self.program = ast.unparse(ast.parse("\n".join(self.lines) or "pass"))
        errors = RigProgram.validate(self.program)
        if errors:
            raise ValueError(errors[0])

    @classmethod
    def read(cls, text: str) -> Optional["MaExpression"]:
        """The expression of *text*; ``None`` where it asks for more than this runs."""
        try:
            return cls(text)
        except (ValueError, SyntaxError, RecursionError, IndexError, KeyError):
            return None

    def run(self, inputs: Dict[int, float], frame: float, time: float) -> Optional[Dict[int, float]]:
        """``{output index: value}``; ``None`` where the text fails on these values."""
        return RigProgram.run(self.program, inputs, frame, time, self.TURNS)

    # --------------------------------------------------------------- reading
    def outputs(self) -> Optional[Dict[int, ast.AST]]:
        """``{k: what output *k* is set to}``, in a driver's words with input ``j`` named
        ``_i<j>``, where the text only works out numbers: one it keeps in a local is written
        out where it is read, and an ``if`` is a choice between what its two sides leave.
        ``None`` for any other: a loop, a whole number or a vector kept, an output one side
        alone sets (it keeps what it was), whole numbers divided as MEL divides them, or a
        formula that outgrows both :data:`FOLDED` and the text."""
        state: Dict[Any, ast.AST] = {}  # by a local's name or an output's number
        whole = ast.parse(self.program)
        try:
            self._folded(whole.body, state, max(self.FOLDED, self._parts(whole)))
        except ValueError:
            return None
        return {held: said for held, said in state.items() if isinstance(held, int)}

    @classmethod
    def _folded(cls, body: Sequence[ast.stmt], state: Dict[Any, ast.AST], most: int) -> None:
        """Take each statement of *body* into *state*, what each local and output is by then,
        none of more than *most* parts."""
        for line in body:
            if isinstance(line, ast.Pass):
                continue
            if isinstance(line, ast.If):
                test = cls._written(line.test, state)
                sides = dict(state), dict(state)
                for side, inside in zip(sides, (line.body, line.orelse)):
                    cls._folded(inside, side, most)
                for held in dict.fromkeys((*sides[0], *sides[1])):
                    then, other = (side.get(held) for side in sides)
                    if then is None or other is None:
                        if isinstance(held, int):
                            raise ValueError(f"output {held} is set on one side alone")
                    elif held not in state and not isinstance(held, int):
                        continue  # each side's own
                    elif ast.dump(then) == ast.dump(other):
                        state[held] = then
                    else:
                        state[held] = cls._sized(ast.IfExp(copy.deepcopy(test), then, other), most)
                continue
            made = isinstance(line, ast.AnnAssign)
            target = line.target if made else line.targets[0] if isinstance(line, ast.Assign) and len(line.targets) == 1 else None
            if isinstance(target, ast.Name) and (getattr(line.annotation, "id", None) == "float" if made else target.id in state):
                held = target.id
            elif isinstance(target, ast.Subscript) and getattr(target.value, "id", None) == "O":
                held = target.slice.value
            else:
                raise ValueError("more than numbers")
            state[held] = cls._sized(cls._written(line.value, state), most)

    @staticmethod
    def _parts(said: ast.AST) -> int:
        return sum(1 for _part in ast.walk(said))

    @classmethod
    def _sized(cls, said: ast.AST, most: int) -> ast.AST:
        """*said*, where it has no more than *most* parts."""
        if cls._parts(said) > most:
            raise ValueError("a formula this long is a program's")
        return said

    @classmethod
    def _written(cls, value: ast.AST, state: Mapping[Any, ast.AST]) -> ast.AST:
        """*value* in a driver's words, each local it reads written out as *state* has it."""
        floats = {held: "float" for held in state if isinstance(held, str)}
        for part in ast.walk(value):  # two whole numbers: MEL divides them as whole numbers
            if isinstance(part, ast.BinOp) and isinstance(part.op, (ast.Div, ast.Mod)):
                if all(RigProgram.kind(ast.unparse(side), floats) == "int" for side in (part.left, part.right)):
                    raise ValueError("whole numbers divided")

        class Words(ast.NodeTransformer):
            def visit_Name(self, part: ast.Name) -> ast.AST:
                return copy.deepcopy(state[part.id]) if part.id in state else part

            def visit_Subscript(self, part: ast.Subscript) -> ast.AST:
                if getattr(part.value, "id", None) == "I":
                    return ast.Name(f"_i{part.slice.value}", ast.Load())
                raise ValueError("a part of a vector")

            def visit_BinOp(self, part: ast.BinOp) -> ast.AST:
                self.generic_visit(part)
                if isinstance(part.op, ast.Mod):  # MEL's remainder is ``fmod``'s, never Python's
                    return ast.Call(func=ast.Name("fmod", ast.Load()), args=[part.left, part.right], keywords=[])
                return part

            def visit_Call(self, part: ast.Call) -> ast.AST:
                part.args = [self.visit(one) for one in part.args]  # what it calls is no variable, whatever one is named
                return part.args[0] if getattr(part.func, "id", None) == "float" and len(part.args) == 1 else part

        return Words().visit(copy.deepcopy(value))

    def _see(self, ahead: int = 0) -> tuple:
        return self._words[min(self._at + ahead, len(self._words) - 1)]

    def _take(self, word: Optional[str] = None) -> str:
        held = self._see()[1]
        if word is not None and held != word:
            raise ValueError(f"{word!r} expected, not {held!r}")
        self._at += 1
        return held

    def _line(self, depth: int, text: str) -> None:
        self.lines.append("    " * depth + text)

    def _block(self, depth: int) -> None:
        before = len(self.lines)
        self._statement(depth)
        if len(self.lines) == before:
            self._line(depth, "pass")

    def _statement(self, depth: int) -> None:
        word = self._see()[1]
        if word == "{":
            self._take()
            while self._see()[1] != "}":
                self._statement(depth)
            self._take()
        elif word == ";":
            self._take()
        elif word == "if":
            self._take()
            self._line(depth, f"if {self._group()}:")
            before = set(self._set)
            self._block(depth + 1)
            then, self._set = self._set, before
            if self._see()[1] == "else":
                self._take()
                self._line(depth, "else:")
                self._block(depth + 1)
            self._set &= then
        elif word == "while":
            self._take()
            self._line(depth, f"while {self._group()}:")
            self._loop(depth, [])
        elif word == "for":
            self._take()
            self._take("(")
            self._assigns(depth, ";")
            test = "1" if self._see()[1] == ";" else self._expression()
            self._take(";")
            held, self.lines = self.lines, []
            self._assigns(depth + 1, ")")
            step, self.lines = self.lines, held
            self._line(depth, f"while {test}:")
            self._loop(depth, [line.strip() for line in step])
            self.lines += step
        elif word in ("break", "continue", "return"):
            if word == "continue" and self._steps:  # a for's step still runs
                for line in self._steps[-1]:
                    self._line(depth, line)
            self._line(depth, self._take())
            self._take(";")
        else:
            self._assigns(depth, ";")

    def _loop(self, depth: int, step: List[str]) -> None:
        """The block of a loop, which may never run: what it sets is not counted on after it."""
        before = set(self._set)
        self._steps.append(step)
        self._block(depth + 1)
        self._steps.pop()
        self._set = before

    def _group(self) -> str:
        self._take("(")
        inside = self._expression()
        self._take(")")
        return inside

    def _local(self, word: str) -> str:
        """The program's name for MEL's ``$word``."""
        name = word[1:]
        return f"{name}_" if name in self.TAKEN else name

    def _assigns(self, depth: int, stop: str) -> None:
        """``float $a = 1, $b;``, ``$a += 2``, ``.O[0] = $a``, ``$a = $b = 3``, up to *stop*."""
        kind = self.TYPES[self._take()] if self._see()[1] in self.TYPES and self._see(1)[1].startswith("$") else ""
        while self._see()[1] != stop:
            targets = [self._target()]
            while self._see()[1] == "=" and self._see(2)[1] == "=":
                self._take()
                targets.append(self._target())
            name, how = targets[-1], self._see()[1]
            if how in ("++", "--"):
                self._take()
                value = f"{self._held(name)} {how[0]} 1"
            elif how in ("=", "+=", "-=", "*=", "/=", "%=", "^="):
                self._take()
                value = self._expression()
                if how != "=":
                    value = f"{self._held(name)} {how[0]} ({value})"
            elif kind:
                value = {"float": "0.0", "int": "0"}.get(kind, "Vec(0.0, 0.0, 0.0)")
            else:
                raise ValueError(f"nothing is done with {name!r}")
            for at, name in reversed(list(enumerate(targets))):
                typed = kind if at == 0 else ""  # the type said is the first one's
                put, kept = name.startswith("O["), self._again.get(name)
                if kept:
                    self._line(depth, f"{kept} = {value}")
                if typed or (not put and name not in self._kinds):
                    held = self._kinds[name] = typed or self._kind(value)  # MEL declares it by what it is first set to
                    self._line(depth, f"{name}: {held} = {value}")
                else:
                    self._line(depth, f"{name} = {kept or value}")
                if put:
                    self._set.add(name)
                value = kept or (value if put else name)
            if self._see()[1] != stop:
                self._take(",")
        self._take(stop)

    def _target(self) -> str:
        """What the next word sets, by the program's name for it: a local, or an output."""
        group, target = self._see()
        if group == "put" and target.startswith(".O"):
            name = target[1:]
        elif group == "name" and target.startswith("$"):
            name = self._local(target)
        else:
            raise ValueError(f"{target!r} is no value to set")
        self._take()
        return name

    def _held(self, name: str) -> str:
        """What *name*, a local or an output, holds by now.

        Raises:
            ValueError: an output not set yet each way it may have gone: it reads what it
                was when the expression last ran, which no program keeps.
        """
        if not name.startswith("O["):
            return name
        if name not in self._set:
            raise ValueError(f"{name} is read before it is set")
        return self._again[name]

    def _kind(self, value: str) -> str:
        """The type of *value*, as MEL gives a local it is first set to: the form's own
        (``RigProgram.kind``), a truth an ``int`` as MEL holds one.

        Raises:
            ValueError: *value* has no value on the types its locals hold.
        """
        kind = RigProgram.kind(value, self._kinds)
        if kind is None:
            raise ValueError(f"{value!r} has no value")
        return "int" if kind == "bool" else kind

    def _expression(self) -> str:
        test = self._infix(0)
        if self._see()[1] != "?":
            return test
        self._take()
        yes = self._expression()
        self._take(":")
        return f"({yes} if {test} else {self._expression()})"

    def _infix(self, level: int) -> str:
        if level == len(self.LEVELS):
            return self._one()
        left = self._infix(level + 1)
        while self._see()[1] in self.LEVELS[level]:
            sign = self._take()
            right = self._infix(level + 1)
            left = f"({left} {({'||': 'or', '&&': 'and'}).get(sign, sign)} {right})"
        return left

    def _one(self) -> str:
        group, word = self._see()
        self._take()
        if word == "-" or word == "+":
            return f"({word}{self._one()})"
        if word == "!":
            return f"(not {self._one()})"
        if word == "(":
            if self._see()[1] in self.TYPES and self._see(1)[1] == ")":  # a cast
                kind = self.TYPES[self._take()]
                self._take(")")
                value = self._one()
                if isinstance(ast.parse(value, mode="eval").body, ast.IfExp) and self._kind(value) == kind:
                    return value  # only what MEL needs to know a choice's type: `mel` says it again
                return f"{kind}({value})"
            inside = self._expression()
            self._take(")")
            return f"({inside})"
        if word == "<<":
            parts = [self._expression()]
            while self._see()[1] == ",":
                self._take()
                parts.append(self._expression())
            self._take(">>")
            return f"Vec({', '.join(parts)})"
        if group == "number":
            return word.lstrip("0") or "0" if word.isdigit() else word
        if group == "put":
            return self._held(word[1:])
        if group == "name" and word.startswith("$"):
            return self._part(self._local(word))
        if word in ("frame", "time"):
            return word
        if word in ("true", "on", "yes", "false", "off", "no"):
            return str(int(word in ("true", "on", "yes")))
        if group == "name" and word in self.CALLS and self._see()[1] == "(":
            self._take("(")
            parts = []
            while self._see()[1] != ")":
                parts.append(self._expression())
                if self._see()[1] == ",":
                    self._take()
            self._take(")")
            said = self.CALLS[word]
            if word in self.FLOATS and all(self._kind(part) == "int" for part in parts):
                parts[0] = f"float({parts[0]})"
            if word == "crossProduct" and len(parts) != 2:
                raise ValueError(f"{word} with these arguments is no word of a program")
            return said.format(*parts) if "{" in said else f"{said}({', '.join(parts)})"
        raise ValueError(f"{word!r} is nothing this runs")

    def _part(self, value: str) -> str:
        if self._see()[1] == "." and self._see(1)[1] in ("x", "y", "z"):
            self._take()
            return f"{value}.{self._take()}"
        return value

    # --------------------------------------------------------------- writing
    #: The program's words, as MEL says them (``{0}`` its first argument).
    SAID = {"clamp": "clamp({1}, {2}, {0})", "radians": "deg_to_rad({0})", "degrees": "rad_to_deg({0})", "float": "(float)({0})", "int": "(int)({0})"}
    SIGNS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%", ast.BitXor: "^"}
    COMPARE = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
    #: How tightly MEL binds each sign (its :data:`LEVELS`; a choice binds loosest, 0).
    BINDS = {sign: rank for rank, level in enumerate(LEVELS, 1) for sign in level}
    #: A sign by itself (``-a``, ``!a``) binds tighter than any infix, a word or a number tightest.
    ALONE, WHOLE = len(LEVELS) + 1, len(LEVELS) + 2

    @classmethod
    def mel(cls, program: str, tables: Sequence[Mapping[str, Any]] = (), told: Optional[Callable[[Any], Any]] = None) -> str:
        """*program* (the graph's ``program`` form, the *tables* it reads with it) as an
        expression's MEL text, a turn and a table spelled out over MEL's words, each number as
        *told* has it (``MaText.number``)."""
        errors = RigProgram.validate(program, tables)
        if errors:
            raise ValueError(errors[0])
        program = RigProgram.spelled_out(program, (*cls.CALLS, *cls.SAID), tables)
        lines: List[str] = []
        declared: Dict[str, str] = {}  # a local's name -> its type in the form
        casts = {"int": "int", "bool": "int", "float": "float", "Vec": "vector"}

        class Named(ast.NodeTransformer):
            """A restatement's parameters, each as the operand it stands for."""

            def __init__(self, held: Dict[str, ast.AST]):
                self.held = held

            def visit_Name(self, part: ast.Name) -> ast.AST:
                return self.held.get(part.id, part)

        def name(held: str) -> str:
            return "$" + (held[:-1] if held.endswith("_") and held[:-1] in cls.TAKEN else held)

        def number(value: float) -> str:
            text = repr(told(value) if told else value)
            return text.replace("e", ".0e") if isinstance(value, float) and "e" in text and "." not in text else text

        def said(node: ast.AST, least: int = 0) -> str:
            """*node* as MEL, in parentheses where it binds looser than *least*."""
            text, rank = form(node)
            return f"({text})" if rank < least else text

        def part(node: ast.AST, least: int = 0) -> str:
            """*node* as a part of a larger value. MEL gives a choice no type, so a call refuses
            one and a product of two reads it wrong: each is cast to the type the form gives it."""
            if isinstance(node, ast.IfExp):
                return f"({casts[RigProgram.kind(ast.unparse(node), declared)]})({said(node)})"
            return said(node, least)

        def form(node: ast.AST) -> tuple:
            if isinstance(node, ast.Constant):
                return number(node.value), cls.WHOLE
            if isinstance(node, ast.Name):
                return (node.id if node.id in RigProgram.CLOCK else name(node.id)), cls.WHOLE
            if isinstance(node, ast.Subscript):
                return f".{node.value.id}[{node.slice.value}]", cls.WHOLE
            if isinstance(node, ast.Attribute):
                return f"{part(node.value, cls.WHOLE)}.{node.attr}", cls.WHOLE
            if isinstance(node, ast.BinOp):
                sign = cls.SIGNS[type(node.op)]
                rank = cls.BINDS[sign]
                return f"{part(node.left, rank)} {sign} {part(node.right, rank + 1)}", rank
            if isinstance(node, ast.UnaryOp):
                sign = "!" if isinstance(node.op, ast.Not) else "-" if isinstance(node.op, ast.USub) else ""
                operand = part(node.operand, cls.ALONE)
                # MEL reads "--" as its decrement: a minus over a minus stands in parentheses.
                return f"{sign}({operand})" if sign == "-" == operand[:1] else f"{sign}{operand}", cls.ALONE
            if isinstance(node, ast.BoolOp):
                sign = "&&" if isinstance(node.op, ast.And) else "||"
                rank = cls.BINDS[sign]
                return f" {sign} ".join(part(value, rank + 1) for value in node.values), rank
            if isinstance(node, ast.Compare):
                sides = [node.left, *node.comparators]
                parts = [f"{part(a, cls.BINDS[s] + 1)} {s} {part(b, cls.BINDS[s] + 1)}" for a, s, b in (
                    (a, cls.COMPARE[type(op)], b) for a, op, b in zip(sides, node.ops, sides[1:]))]
                rank = cls.BINDS[cls.COMPARE[type(node.ops[0])]] if len(parts) == 1 else cls.BINDS["&&"]
                return " && ".join(parts if len(parts) == 1 else (f"({part})" for part in parts)), rank
            if isinstance(node, ast.IfExp):
                return f"{said(node.test, 1)} ? {said(node.body, 1)} : {said(node.orelse, 1)}", 0
            parts = [part(arg) for arg in node.args]
            if node.func.id == "Vec":
                return f"<<{', '.join(parts if len(parts) == 3 else parts * 3)}>>", cls.WHOLE
            word = node.func.id
            if word not in cls.SAID and word not in cls.CALLS and word in RigProgram.RESTATED:
                # MEL has no like of it: written as the form restates it, over words MEL has.
                params, expression = RigProgram.RESTATED[word]
                return form(Named(dict(zip(params, node.args))).visit(ast.parse(expression, mode="eval").body))
            known = cls.SAID.get(word)
            if word in cls.FLOATS and RigProgram.kind(ast.unparse(node), declared) == "int":
                return f"(int)({word}({', '.join(parts)}))", cls.WHOLE
            return (known.format(*parts) if known else f"{word}({', '.join(parts)})"), cls.WHOLE

        def block(body: List[ast.stmt], depth: int) -> None:
            pad = "    " * depth
            for node in body:
                if isinstance(node, ast.AnnAssign):
                    held = node.target.id
                    kind = "vector" if node.annotation.id == "Vec" else "int" if node.annotation.id in ("int", "bool") else "float"
                    lines.append(f"{pad}{'' if held in declared else kind + ' '}{name(held)} = {said(node.value)};")
                    declared[held] = node.annotation.id
                elif isinstance(node, ast.Assign):
                    lines.append(f"{pad}{said(node.targets[0])} = {said(node.value)};")
                elif isinstance(node, ast.If):
                    lines.append(f"{pad}if ({said(node.test)}) {{")
                    block(node.body, depth + 1)
                    if node.orelse:
                        lines.append(f"{pad}}}")
                        lines.append(f"{pad}else {{")
                        block(node.orelse, depth + 1)
                    lines.append(f"{pad}}}")
                elif isinstance(node, ast.While):
                    lines.append(f"{pad}while ({said(node.test)}) {{")
                    block(node.body, depth + 1)
                    lines.append(f"{pad}}}")
                elif not isinstance(node, ast.Pass):
                    lines.append(f"{pad}{type(node).__name__.lower()};")

        block(ast.parse(program).body, 0)
        return "\n".join(lines) + "\n"

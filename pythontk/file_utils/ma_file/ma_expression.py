# !/usr/bin/python
# coding=utf-8
"""A Maya ``expression``'s text, run with no Maya: numbers, vectors, branches and loops.

The text is turned into Python once and run at every frame. What it may call is the
table below and nothing else: text that calls more (a command, a script) does not run
at all, and the expression's outputs keep what the file was saved with.
"""

import math
import random
import re
from typing import Any, Callable, Dict, List, Optional


class Vec(tuple):
    """A MEL ``vector``: ``*`` of two is their dot product, ``^`` their cross product."""

    def __new__(cls, x=0.0, y=0.0, z=0.0):
        return tuple.__new__(cls, (float(x), float(y), float(z)))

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
        if isinstance(other, tuple):
            return sum(a * b for a, b in zip(self, other))
        return Vec(*(a * other for a in self))

    __rmul__ = __mul__

    def __truediv__(self, other):
        return Vec(*(a / other for a in self))

    def __xor__(self, other):
        (a, b, c), (x, y, z) = self, Vec.of(other)
        return Vec(b * z - c * y, c * x - a * z, a * y - b * x)

    def __bool__(self):
        return any(self)

    @staticmethod
    def of(value):
        return value if isinstance(value, Vec) else Vec(value, value, value)

    def mag(self) -> float:
        return math.sqrt(self * self)


def _divide(a, b):
    if isinstance(a, int) and isinstance(b, int):
        return int(a / b)
    return a / b


def _rotated(v, axis, angle):
    axis = axis / (axis.mag() or 1.0)
    c, s = math.cos(angle), math.sin(angle)
    return v * c + (axis ^ v) * s + axis * ((axis * v) * (1 - c))


class MaExpression:
    """One expression: :meth:`run` gives its outputs."""

    CALLS: Dict[str, Callable] = {
        "abs": abs, "acos": math.acos, "asin": math.asin, "atan": math.atan, "atan2": math.atan2, "ceil": math.ceil, "cos": math.cos,
        "cosd": lambda v: math.cos(math.radians(v)), "sind": lambda v: math.sin(math.radians(v)), "tand": lambda v: math.tan(math.radians(v)),
        "acosd": lambda v: math.degrees(math.acos(v)), "asind": lambda v: math.degrees(math.asin(v)),
        "atand": lambda v: math.degrees(math.atan(v)), "atan2d": lambda a, b: math.degrees(math.atan2(a, b)),
        "exp": math.exp, "floor": math.floor, "fmod": math.fmod, "hypot": math.hypot, "log": math.log, "log10": math.log10,
        "max": max, "min": min, "pow": math.pow, "sin": math.sin, "sqrt": math.sqrt, "tan": math.tan, "trunc": math.trunc,
        "clamp": lambda low, high, v: min(max(v, low), high), "sign": lambda v: (v > 0) - (v < 0),
        "deg_to_rad": math.radians, "rad_to_deg": math.degrees, "float": float, "int": int,
        "dot": lambda a, b: a * b, "dotProduct": lambda a, b, unit=0: (a * b) / ((a.mag() * b.mag()) or 1.0) if unit else a * b, "cross": lambda a, b: a ^ b,
        "crossProduct": lambda a, b, *_: a ^ b, "mag": Vec.mag, "unit": lambda v: v / (v.mag() or 1.0), "rot": _rotated,
        "angle": lambda a, b: math.acos(min(max((a * b) / ((a.mag() * b.mag()) or 1.0), -1.0), 1.0)),
        "linstep": lambda a, b, v: min(max((v - a) / ((b - a) or 1.0), 0.0), 1.0),
        "smoothstep": lambda a, b, v: (lambda t: t * t * (3 - 2 * t))(min(max((v - a) / ((b - a) or 1.0), 0.0), 1.0)),
        "vector": lambda *v: Vec(*v) if len(v) == 3 else Vec.of(v[0]),
        "rand": lambda *v: random.Random(0).uniform(*(v if len(v) == 2 else (0, v[0]))),
    }  # fmt: skip
    TOKEN = re.compile(
        r"\s+|//[^\n]*|/\*.*?\*/|(?P<put>\.[IO]\[\d+\])|(?P<number>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>\$?[A-Za-z_]\w*)"
        r"|(?P<sign><<|>>|\+\+|--|[-+*/%^]=|[=!<>]=|&&|\|\||[-+*/%^=<>!?:;,.(){}])",
        re.S,
    )
    TYPES = ("int", "float", "vector")
    TURNS = 1_000_000  # of all its loops, each time it runs
    #: Infix, the loosest first.
    LEVELS = (("||",), ("&&",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%", "^"))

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
        self._words.append(("end", ""))
        self._at, self._kinds, self.lines = 0, {}, []  # type: ignore[var-annotated]
        while self._see()[0] != "end":
            self._statement(1)
        source = "def run(I, O, frame, time):\n" + ("\n".join(self.lines) or "    pass")
        space: Dict[str, Any] = {"__builtins__": {}, "Vec": Vec, "_divide": _divide, "_turn": self._turn, "float": float, "int": int, "bool": bool, "_vector": Vec.of}
        space.update({f"f_{name}": call for name, call in self.CALLS.items()})
        exec(compile(source, "<expression>", "exec"), space)  # noqa: S102 - built here, from the table's words alone
        self._run = space["run"]

    @classmethod
    def read(cls, text: str) -> Optional["MaExpression"]:
        """The expression of *text*; ``None`` where it asks for more than this runs."""
        try:
            return cls(text)
        except (ValueError, SyntaxError, RecursionError):
            return None

    def run(self, inputs: Dict[int, float], frame: float, time: float) -> Optional[Dict[int, float]]:
        """``{output index: value}``; ``None`` where the text fails on these values."""
        out: Dict[int, float] = {}
        self._turns = 0
        try:
            self._run(inputs, out, frame, time)
        except (ArithmeticError, ValueError, TypeError, KeyError, NameError, AttributeError):
            return None
        return out

    def _turn(self, goes_on: Any) -> Any:
        """*goes_on*, of a loop about to turn; one that does not end is none this runs."""
        self._turns += 1
        if self._turns > self.TURNS:
            raise ValueError("a loop without end")
        return goes_on

    # --------------------------------------------------------------- reading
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
            self._block(depth + 1)
            if self._see()[1] == "else":
                self._take()
                self._line(depth, "else:")
                self._block(depth + 1)
        elif word == "while":
            self._take()
            self._line(depth, f"while _turn({self._group()}):")
            self._block(depth + 1)
        elif word == "for":
            self._take()
            self._take("(")
            self._assigns(depth, ";")
            test = "True" if self._see()[1] == ";" else self._expression()
            self._take(";")
            held, self.lines = self.lines, []
            self._assigns(depth + 1, ")")
            step, self.lines = self.lines, held
            self._line(depth, f"while _turn({test}):")
            before = len(self.lines)
            self._block(depth + 1)
            if any(line.strip() == "continue" for line in self.lines[before:]):
                raise ValueError("a loop that skips its step")
            self.lines += step
        elif word in ("break", "continue", "return"):
            self._line(depth, self._take())
            self._take(";")
        else:
            self._assigns(depth, ";")

    def _group(self) -> str:
        self._take("(")
        inside = self._expression()
        self._take(")")
        return inside

    def _assigns(self, depth: int, stop: str) -> None:
        """``float $a = 1, $b;``, ``$a += 2``, ``.O[0] = $a``, up to *stop*."""
        kind = self._take() if self._see()[1] in self.TYPES and self._see(1)[1].startswith("$") else ""
        while self._see()[1] != stop:
            group, target = self._see()
            if group == "put" and target.startswith(".O"):
                name, held = target[1:], "float"
            elif group == "name" and target.startswith("$"):
                name = f"v_{target[1:]}"
                held = self._kinds.setdefault(target, kind) if kind else self._kinds.get(target, "")
            else:
                raise ValueError(f"{target!r} is no value to set")
            self._take()
            how = self._see()[1]
            if how in ("++", "--"):
                self._take()
                self._line(depth, f"{name} = {name} {how[0]} 1")
            elif how in ("=", "+=", "-=", "*=", "/=", "%=", "^="):
                self._take()
                value = self._expression()
                if how != "=":
                    value = f"_divide({name}, {value})" if how == "/=" else f"{name} {how[0]} ({value})"
                into = {"float": "float", "int": "int", "vector": "_vector"}.get(held, "")
                self._line(depth, f"{name} = {into}({value})")
            elif kind:
                self._line(depth, f"{name} = {({'float': '0.0', 'int': '0'}).get(kind, 'Vec()')}")
            else:
                raise ValueError(f"nothing is done with {target!r}")
            if self._see()[1] == ",":
                self._take()
        self._take(stop)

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
            if sign == "/":
                left = f"_divide({left}, {right})"
            else:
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
                kind = self._take()
                self._take(")")
                return f"{'_vector' if kind == 'vector' else kind}({self._one()})"
            inside = self._expression()
            self._take(")")
            return self._part(f"({inside})")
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
            return word[1:]
        if group == "name" and word.startswith("$"):
            return self._part(f"v_{word[1:]}")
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
            return self._part(f"f_{word}({', '.join(parts)})")
        raise ValueError(f"{word!r} is nothing this runs")

    def _part(self, value: str) -> str:
        if self._see()[1] == "." and self._see(1)[1] in ("x", "y", "z"):
            self._take()
            return f"{value}.{self._take()}"
        return value

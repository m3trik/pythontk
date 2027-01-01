# !/usr/bin/python
# coding=utf-8
"""Maya's quaternion nodes as math: what each gives, over its own inputs.

One table for the evaluator (:class:`MaEval`), which works it out on numbers, and the rig
reader (:class:`MaRigReading`), which states it over what is wired in.
"""
import math
from functools import lru_cache
from typing import Dict, Optional, Tuple

from pythontk.file_utils.ma_file.ma_math import MaMatrix


class MaQuaternions:
    """Each output of a quaternion node as an expression (``RigExpr``'s words) of the node's
    inputs by their long names, angles in radians. Held to Maya 2025's own numbers, of
    quaternions of any length, in every rotate order (``tests/test_ma_measured.py``).

    Example:
        >>> MaQuaternions.given("quatConjugate", "outputQuatX")
        '-inputQuatX'
        >>> MaQuaternions.given("quatToEuler", "outputRotateX", still="YZ")
        'atan2(2 * inputQuatX * inputQuatW, inputQuatW * inputQuatW - inputQuatX * inputQuatX)'
    """

    AXES = "XYZW"
    #: ``{node type: its inputs, a quaternion each}``; ``eulerToQuat`` reads angles, and
    #: ``axisAngleToQuat`` an axis (and an ``inputAngle``).
    INPUTS: Dict[str, Tuple[str, ...]] = {
        **dict.fromkeys(("quatAdd", "quatSub", "quatProd", "quatSlerp"), ("input1Quat", "input2Quat")),
        **dict.fromkeys(("quatNegate", "quatConjugate", "quatInvert", "quatNormalize", "quatToEuler", "quatToAxisAngle"), ("inputQuat",)),
        "eulerToQuat": ("inputRotate",),
        "axisAngleToQuat": ("inputAxis",),
    }
    #: The plug that says the order angles are told in, by node type.
    ORDER = {"quatToEuler": "inputRotateOrder", "eulerToQuat": "inputRotateOrder"}
    #: How near 1 the dot of a slerp's two quaternions is one line, as one past it is (they are
    #: of any length): Maya then mixes the two themselves, the second on the first's side.
    ONE_LINE = 1e-5
    #: Under this share of its length a turn's middle angle is a quarter: it is split as locked.
    GIMBAL = 1e-9
    #: Half the angle under which a turn is about no axis of its own (Maya then says z), and how
    #: short an axis turns nothing (measured in 2025).
    NO_TURN, NO_AXIS = 2.0**0.5 * 1e-5, 1e-5

    @classmethod
    def outputs(cls, kind: str) -> Tuple[str, ...]:
        """The numbers a node of type *kind* gives."""
        if kind == "quatToAxisAngle":
            return (*(f"outputAxis{a}" for a in "XYZ"), "outputAngle")
        return tuple(f"outputRotate{a}" for a in "XYZ") if kind == "quatToEuler" else tuple(f"outputQuat{a}" for a in cls.AXES)

    @classmethod
    def reads(cls, kind: str) -> Tuple[str, ...]:
        """The numbers a node of type *kind* works from, its settings apart."""
        axes = "XYZ" if kind in ("eulerToQuat", "axisAngleToQuat") else cls.AXES
        beside = {"quatSlerp": ("inputT",), "axisAngleToQuat": ("inputAngle",)}
        return (*(f"{name}{a}" for name in cls.INPUTS[kind] for a in axes), *beside.get(kind, ()))

    @classmethod
    @lru_cache(maxsize=None)
    def given(cls, kind: str, attr: str, order: int = 0, way: int = 0, still: str = "") -> Optional[str]:
        """What a node of type *kind* gives at *attr*; ``None`` where it gives no such number.

        Parameters:
            kind: The node's type.
            attr: The output's long name.
            order: The node's rotate order, where it has one (:attr:`ORDER`).
            way: A slerp's ``angleInterpolation``: 0 the shorter way, 1 as the two stand, 2
                with the second turned over.
            still: The axes a ``quatToEuler`` holds at none: of a turn about one axis alone
                the other two angles are none, whichever way rounding would spell them.
        """
        if attr not in cls.outputs(kind):
            return None
        at = attr[-1]
        if kind == "quatToEuler":
            return cls._angle(at.lower(), MaMatrix.ORDERS[order], still.lower())
        if kind == "eulerToQuat":
            return cls._spun(at, MaMatrix.ORDERS[order])
        if kind in ("quatToAxisAngle", "axisAngleToQuat"):
            return cls._about(kind, attr)
        (a, b), index = [[f"{name}{axis}" for axis in cls.AXES] for name in (*cls.INPUTS[kind], *cls.INPUTS[kind])[:2]], cls.AXES.index(at)
        length = " + ".join(f"{v} * {v}" for v in a)
        turned = a[index] if at == "W" else f"-{a[index]}"
        if kind == "quatSlerp":
            return cls._swept(a, b, index, way)
        return {
            "quatAdd": f"{a[index]} + {b[index]}",
            "quatSub": f"{a[index]} - {b[index]}",
            "quatNegate": f"-{a[index]}",
            "quatConjugate": turned,
            "quatInvert": f"{turned} / ({length})",
            "quatNormalize": f"{a[index]} / sqrt({length})",
            "quatProd": cls._product(b, a)[index],
        }[kind]

    @staticmethod
    def _product(p, q) -> Tuple[str, ...]:
        """*p* times *q*, each four expressions: the turn of *q*, then *p*'s."""
        (x, y, z, w), (i, j, k, r) = p, q
        return (
            f"{w} * {i} + {x} * {r} + {y} * {k} - {z} * {j}", f"{w} * {j} - {x} * {k} + {y} * {r} + {z} * {i}",
            f"{w} * {k} + {x} * {j} - {y} * {i} + {z} * {r}", f"{w} * {r} - {x} * {i} - {y} * {j} - {z} * {k}",
        )  # fmt: skip

    @classmethod
    def _swept(cls, a, b, index: int, way: int) -> str:
        t, dot = "inputT", " + ".join(f"{p} * {q}" for p, q in zip(a, b))
        over = f"select({dot} < 0, -1, 1)" if way == 0 else "1" if way == 1 else "-1"
        along = f"({over} * ({dot}))"
        sine = f"sqrt(max(1 - {along} * {along}, 0))"
        angle = f"atan2({sine}, {along})"
        swept = f"(sin((1 - {t}) * {angle}) * {a[index]} + {over} * sin({t} * {angle}) * {b[index]}) / {sine}"
        return f"select(abs({dot}) < {1.0 - cls.ONE_LINE!r}, {swept}, (1 - {t}) * {a[index]} + select({dot} < 0, -1, 1) * {t} * {b[index]})"

    @classmethod
    def _about(cls, kind: str, attr: str) -> str:
        """One number of a turn as an angle about an axis one long, or of the turn that makes:
        up to a whole one, for a quaternion of a ``w`` under none is the longer way round."""
        way, at = [f"{cls.INPUTS[kind][0]}{a}" for a in "XYZ"], attr[-1]
        size = f"sqrt({' + '.join(f'{v} * {v}' for v in way)})"
        if kind == "quatToAxisAngle":
            if attr == "outputAngle":
                return f"2 * atan2({size}, inputQuatW)"
            return f"select({size} <= {cls.NO_TURN!r} * max(inputQuatW, 0), {int(at == 'Z')}, {way['XYZ'.index(at)]} / {size})"
        none, turned = ("1", "cos(inputAngle / 2)") if at == "W" else ("0", f"{way['XYZ'.index(at)]} / {size} * sin(inputAngle / 2)")
        return f"select({size} < {cls.NO_AXIS!r}, {none}, {turned})"

    @classmethod
    def _spun(cls, at: str, order: str) -> str:
        """One number of the turn by three angles in *order*, the first of them first."""
        held = None
        for axis in order:
            half = f"inputRotate{axis.upper()} / 2"
            one = [f"sin({half})" if name == axis else "0" for name in "xyz"] + [f"cos({half})"]
            held = one if held is None else [f"({part})" for part in cls._product(one, held)]
        return held[cls.AXES.index(at)]

    @classmethod
    def _angle(cls, axis: str, order: str, still: str) -> str:
        """The angle about *axis* in *order*, by the spelling Maya picks (``MaMatrix.picked``)."""
        x, y, z, w = (f"inputQuat{a}" for a in cls.AXES)
        named, turning = dict(zip("xyz", (x, y, z))), [a for a in "xyz" if a not in still]
        if len(turning) < 2:
            if axis not in turning:
                return "0"
            v = named[axis]
            angle = f"atan2(2 * {v} * {w}, {w} * {w} - {v} * {v})"
            # Of the middle axis, which alone passes no quarter, Maya spells the turn on past it.
            return angle if axis != order[1] else f"select({angle} < {-math.pi / 2!r}, {angle} + {2 * math.pi!r}, {angle})"

        def element(row: str, column: str) -> str:  # of the turn's matrix, times the quaternion's length squared
            p, q = named[row], named[column]
            if row == column:
                others = [named[a] for a in "xyz" if a != row]
                return f"({w} * {w} + {p} * {p} - {others[0]} * {others[0]} - {others[1]} * {others[1]})"
            third = next(a for a in "xyz" if a not in (row, column))
            sign = "+" if ("xyz".index(column) - "xyz".index(row)) % 3 == 1 else "-"
            return f"(2 * ({p} * {q} {sign} {named[third]} * {w}))"

        i, j, k = order
        sign = 1 if ("xyz".index(j) - "xyz".index(i)) % 3 == 1 else -1
        flat = f"sqrt({element(i, i)} * {element(i, i)} + {element(i, j)} * {element(i, j)})"
        free = f"{flat} > {cls.GIMBAL!r} * ({' + '.join(f'{v} * {v}' for v in (x, y, z, w))})"
        first = f"select({free}, atan2({sign} * {element(j, k)}, {element(k, k)}), atan2({-sign} * {element(k, j)}, {element(j, j)}))"
        middle = f"atan2({-sign} * {element(i, k)}, {flat})"
        last = f"select({free}, atan2({sign} * {element(i, j)}, {element(i, i)}), 0)"
        twin = f"{first} + {last} - {middle} + {3 * math.pi!r} < abs({first}) + abs({middle}) + abs({last})"
        plain = {i: first, j: middle, k: last}[axis]
        return f"select({twin}, {f'{math.pi!r} - {plain}' if axis == j else f'{plain} + {math.pi!r}'}, {plain})"

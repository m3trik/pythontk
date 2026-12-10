# !/usr/bin/python
# coding=utf-8
"""The golden cases every port of the format's name fold is held to.

Wherever the format matches a name ignoring case (a take's, a file's), both
names are lower-cased as Python's ``str.lower`` does (``NodeNames.TEXT``;
:meth:`GlbMedia.fold` is that fold on a file's name): by Unicode's full
lower-case mapping, one code point at a time, but for the capital sigma, whose
lower case reads the code points around it (Unicode's ``Final_Sigma``: a cased
code point before it, case-ignorable ones aside, and none after). A port that
holds its own copy of the mapping is only as good as the cases that pin it to
the reference, so they are generated from ``str.lower`` at test time
(``Conformance.cases("name_fold")``), and the document names the Unicode
version they were made by (``unidata_version``), the one the port is held to.

Every case is one name and the reference's lower case of it:
``{"name", "input", "expected"}``. The named cases come first -- one per
clause of the fold -- then the mapping's: every code point the mapping moves,
each run's neighbors outside it (a run being code points in a row, or every
other one, moved by one amount, as a port's table holds them), the code
points between a run's every other one, and each code point whose lower case
is longer than itself; then the sigma's: a capital sigma after, before and
between a code point of each kind its context reads (by general category,
whether it is cased, whether it is case-ignorable), the first and last of
each kind; then random names of those code points and sigmas, so every
earlier case keeps its place.
"""

import random
import sys
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

#: The capital sigma, the one code point whose lower case reads a context.
SIGMA = chr(0x3A3)


class NameFoldConformance:
    """The golden cases of the format's name fold (``str.lower``)."""

    #: Text only: nothing to round, so no quantity has a bound.
    TOLERANCE: Dict[str, float] = {}

    #: Code points to a mapping case: the mapping reads no context but the
    #: sigma's, which those cases hold none of.
    PER_CASE = 64

    @staticmethod
    def fold(text: str) -> str:
        """*text* as the format folds a name: ``str.lower``."""
        return text.lower()

    @classmethod
    def case(cls, text: str, name: Optional[str] = None) -> Dict[str, Any]:
        """One case: *text* and the reference's lower case of it."""
        return {"name": name, "input": text, "expected": cls.fold(text)}

    @staticmethod
    def code_points() -> List[int]:
        """Every code point a name may hold: all but the surrogates."""
        return [c for c in range(sys.maxunicode + 1) if not 0xD800 <= c <= 0xDFFF]

    @classmethod
    def runs(cls) -> List[Tuple[int, int, int, int]]:
        """The one-code-point mapping as runs ``(first, last, step, delta)``:
        code points in a row (step 1) or every other one (step 2), each moved
        by *delta*."""
        found: List[Tuple[int, int, int, int]] = []
        for code in cls.code_points():
            lower = cls.fold(chr(code))
            if len(lower) != 1 or lower == chr(code):
                continue
            delta = ord(lower) - code
            if found:
                first, last, step, moved = found[-1]
                gap = code - last
                if moved == delta and gap in (1, 2) and (first == last or gap == step):
                    found[-1] = (first, code, gap, delta)
                    continue
            found.append((code, code, 1, delta))
        return found

    @classmethod
    def mapped(cls) -> List[int]:
        """The code points the mapping cases hold, in order: every one the
        mapping moves, each run's neighbors outside it and between its every
        other one, and each whose lower case is longer than itself."""
        held = set()
        for first, last, step, _delta in cls.runs():
            held.update(range(first, last + 1))
            held.update((first - 1, last + 1))
        for code in cls.code_points():
            if len(cls.fold(chr(code))) > 1:
                held.add(code)
        held.discard(ord(SIGMA))  # its own cases: it reads a context
        return sorted(c for c in held if 0 <= c <= sys.maxunicode and not 0xD800 <= c <= 0xDFFF)

    @classmethod
    def kinds(cls) -> List[int]:
        """The first and last code point of each kind a sigma's context reads:
        its general category, and how a sigma reads it before and after
        (cased, case-ignorable), as ``str.lower`` reads them."""
        kinds: Dict[Tuple[str, bool, bool, bool], List[int]] = {}
        for code in cls.code_points():
            category = unicodedata.category(chr(code))
            if category in ("Cn", "Co", "Cs"):
                continue
            x = chr(code)
            key = (
                category,
                cls.fold(x + SIGMA).endswith(chr(0x3C2)),  # cased, never case-ignorable
                cls.fold("A" + x + SIGMA).endswith(chr(0x3C2)),  # case-ignorable, or cased
                cls.fold("A" + SIGMA + x)[1] == chr(0x3C2),  # case-ignorable, or not cased
            )
            ends = kinds.setdefault(key, [code, code])
            ends[1] = code
        return sorted({code for ends in kinds.values() for code in ends})

    @classmethod
    def named(cls) -> List[Dict[str, Any]]:
        """One case per clause of the fold."""
        c = cls.case
        return [
            c("BODY.WAV", "ascii"),
            c(chr(0x130) + ".wav", "dotted_capital_i_is_i_and_a_dot_above"),
            c(chr(0x212A) + "ey", "kelvin_sign_is_k"),
            c(chr(0x1E9E), "capital_sharp_s_is_sharp_s_never_ss"),
            c(chr(0x10400) + "x", "astral_letter"),
            c(SIGMA, "sigma_alone"),
            c("A" + SIGMA, "sigma_ends_a_word"),
            c("A" + SIGMA + "B", "sigma_inside_a_word"),
            c(SIGMA + "B", "sigma_starts_a_word"),
            c("A" + SIGMA + SIGMA, "two_sigmas"),
            c("A" + SIGMA + "_1.wav", "sigma_before_a_mark_that_is_no_letter"),
            c("A" + SIGMA + "'x", "sigma_before_a_word_break_mark_then_a_letter"),
        ]

    @classmethod
    def mapping_cases(cls) -> List[Dict[str, Any]]:
        """The mapping's cases: :meth:`mapped`, :attr:`PER_CASE` to a case."""
        codes = cls.mapped()
        return [
            cls.case(
                "".join(chr(c) for c in codes[i : i + cls.PER_CASE]),
                f"mapping_{codes[i]:04X}",
            )
            for i in range(0, len(codes), cls.PER_CASE)
        ]

    @classmethod
    def sigma_cases(cls, kinds: List[int]) -> List[Dict[str, Any]]:
        """A sigma after, before and between each of *kinds*' code points."""
        cases = []
        for code in kinds:
            x = chr(code)
            for text, where in (
                (x + SIGMA, "after"),
                ("A" + x + SIGMA, "skipped_before"),
                ("A" + SIGMA + x, "before"),
                ("A" + SIGMA + x + "b", "skipped_after"),
            ):
                cases.append(cls.case(text, f"sigma_{where}_{code:04X}"))
        return cases

    @classmethod
    def random_case(
        cls, rng: random.Random, kinds: List[int], index: int
    ) -> Dict[str, Any]:
        """A random name of up to 8 code points, sigmas among them."""
        pool = [chr(c) for c in kinds] + [SIGMA, SIGMA, "A", "a", "."]
        text = "".join(rng.choice(pool) for _ in range(rng.randint(1, 8)))
        return cls.case(text, f"random_{index}")

    @classmethod
    def cases(cls, seed: int = 0, count: int = 64) -> Dict[str, Any]:
        """The conformance document: ``{"tolerance", "unidata_version", "cases"}``.

        Parameters:
            seed: The random names' seed -- the same seed, the same cases.
            count: Random names after the generated cases.
        """
        rng = random.Random(seed)
        kinds = cls.kinds()
        cases = (
            cls.named()
            + cls.mapping_cases()
            + cls.sigma_cases(kinds)
            + [cls.random_case(rng, kinds, i) for i in range(count)]
        )
        return {
            "tolerance": dict(cls.TOLERANCE),
            "unidata_version": unicodedata.unidata_version,
            "cases": cases,
        }

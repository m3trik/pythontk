# !/usr/bin/python
# coding=utf-8
"""Ranks documents by how well their words answer a need put in plain words.

:meth:`ApiSurface.search <pythontk.ApiSurface.search>` ranks a public API with
it; it knows nothing of one: a document is a mapping of its parts to their
text, and what a part weighs is given.

Adopted, not built: BM25F, the ranking text search engines use (a rare word
says more than a common one, a word said again adds less each time), without
its markdown of long parts, which changed nothing here. Weighed: ``rank_bm25`` and ``whoosh`` are dependencies,
and pythontk takes none; SQLite's FTS5 is not in every host's Python; an index
of every word, kept: a second to build, where the few documents a question
touches are split in a tenth of one.
"""

import math
import re
from collections import defaultdict
from functools import lru_cache
from typing import Dict, Iterable, List, Mapping, Sequence


class _WordRank:
    """Ranks documents whose parts weigh as *weights* say."""

    #: A name's words: an acronym (several, "UVs"), a capitalized or plain word, a number.
    _WORD = re.compile(r"[A-Z]{2,}s(?![a-z])|[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
    #: What may be a name: its words, however they are joined.
    _NAME = re.compile(r"[A-Za-z0-9_]+")
    #: The endings one word takes and another drops ("merged", "merging").
    _ENDINGS = ("ing", "ed", "er", "ly", "s")
    #: What a word counts for where only part of a longer one is typed.
    PART = 0.7

    def __init__(self, weights: Mapping[str, float], saturation: float = 1.5):
        """
        Parameters:
            weights: What a word in each part of a document counts for; a part
                not named here is not read.
            saturation: How soon a word said again stops adding (0: at once).
        """
        self.weights = dict(weights)
        self.saturation = saturation

    @classmethod
    def words(cls, text: str) -> List[str]:
        """The words of *text*, each by its stem: a name's (``getTools``,
        ``get_tools``) and, after them, that name run together, as it may be
        typed ("gettools", "gltf" for ``glTF``)."""
        found = []
        for name in cls._NAME.findall(text):
            words = [word.lower() for word in cls._WORD.findall(name)]
            found.extend(map(cls.stem, words))
            if len(words) > 1:
                found.append(cls.stem("".join(words)))
        return found

    @staticmethod
    @lru_cache(maxsize=None)  # a library's words are few thousands, said many times over
    def stem(word: str) -> str:
        """*word* without the endings its other forms change, so "merges",
        "merged" and "merging" are one word. A light rule, not a dictionary's:
        what it returns need be no word, only the same for each form."""
        if word.endswith("ies") and len(word) > 4:
            word = word[:-3] + "y"
        elif word.endswith("es") and len(word) > 4:
            word = word[:-1]
        cut = True
        while cut:
            cut = False
            for ending in _WordRank._ENDINGS:
                left = 2 if ending == "s" else 3  # "uvs", "ids"
                if word.endswith(ending) and len(word) - len(ending) >= left and not word.endswith("ss"):
                    word, cut = word[: -len(ending)], True
                    if word[-1] == word[-2] and word[-1] not in "aeiousl":
                        word = word[:-1]  # "mapped", "map"
                    break
        return word[:-1] if len(word) > 3 and word.endswith("e") else word

    def rank(
        self, documents: Iterable[Mapping[str, str]], questions: Sequence[Sequence[str]]
    ) -> List[int]:
        """The place of each document that says a word of *questions*, the best first.

        Parameters:
            documents: Each one's parts, by name, and their text.
            questions: One need in one or several wordings, each its
                :meth:`words`. A document's score is the sum over them, so one
                that several wordings name leads; alike ones keep their order.
        """
        asked = {word for question in questions for word in question}
        count, said = self._said(documents, asked)
        total: Dict[int, float] = defaultdict(float)
        for question in questions:
            score: Dict[int, float] = defaultdict(float)
            named: Dict[int, int] = defaultdict(int)
            words = sorted(set(question))
            for word in words:
                rare = math.log(1 + (count - len(said[word]) + 0.5) / (len(said[word]) + 0.5))
                for place, much in said[word].items():
                    score[place] += rare * much * (self.saturation + 1) / (self.saturation + much)
                    named[place] += 1
            for place, much in score.items():
                # One that names every word beats one that says a single word often.
                total[place] += much * (1 + named[place] / len(words))
        return sorted(total, key=lambda place: (-total[place], place))

    def _said(self, documents, asked):
        """``(how many documents, {word: {place: how much of it that one says}})``.

        A document is split into words only where its text holds one of
        *asked*; a word none says whole counts, less, where a longer one holds it.
        """
        roots = (word.rstrip("y") if len(word) > 3 else word for word in asked)  # "copies"
        touched = re.compile("|".join(map(re.escape, roots)) or r"(?!)").search
        count, weighed = 0, {}
        for place, document in enumerate(documents):
            count += 1
            text = " ".join([document.get(name, "") for name in self.weights]).lower().replace("_", "")
            if touched(text):
                weighed[place] = into = {}
                for name, weight in self.weights.items():
                    for word in self.words(document.get(name, "")):
                        into[word] = into.get(word, 0.0) + weight
        said = {}
        for word in asked:
            said[word] = {place: words[word] for place, words in weighed.items() if word in words}
            if not said[word] and len(word) > 2:
                said[word] = {
                    place: self.PART * max(held)
                    for place, words in weighed.items()
                    for held in [[much for whole, much in words.items() if word in whole]]
                    if held
                }
        return count, said

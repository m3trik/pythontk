# !/usr/bin/python
# coding=utf-8
"""A sheet's actions: the words its Action cells may hold, as its template declares them.

A template in the cell format declares each word as data (``ColumnMap.actions``): the row
cells it takes and needs, its settings, whether its row plays a take, and the sentence a row
of it reads as.  This module reads one row against that declaration -- what its cells say,
what is wrong with them and how to fix it, and the row said back as a sentence.  Nothing
here knows any word: the words are the template's.

A declaration::

    "use": {
        "acts": {"trigger": "select", "effect": "play"},
        "cells": ["target", "with", "clip", "members"],
        "needs": ["target", "clip"],
        "take": true,
        "when": "user",
        "settings": {"trigger": {"choices": ["select", "hold", "near"], "default": "select"},
                     "hold": {"type": "number", "min": 0}},
        "says": {"": "Selecting {target}[ with {with} in hand] plays {clip}",
                 "trigger=hold": "Holding {target}[ with {with} in hand] plays {clip}"}
    }

A word is a building block: one mechanism, named for what it does at its most general. A
specific behavior is a child of it, the block with settings, never a word of its own; each
block's declaration lists its children by name (``children``: each ``{name, title, settings,
cells, aka}``, a value ``""`` where the row gives it), the words a sheet once wrote for it
(``former``, which the converter renames) and the words people use for it (``aka``, which find
it). The menus, the search, the chips and the guide read those lists, so a project makes its
own children by writing settings::

    "use": {..., "children": [{"name": "hold", "title": "Press and hold",
                               "settings": {"trigger": "hold"}}]}

A sheet in cells has two kinds of row.  A step's row (the one with its ID) is the step
alone: its name, its voice line, where it goes by itself (To) and its own settings; it
holds no action.  Each row under it is one action.  A step, a row and a setting are each
held to the declaration by one check (``check_step_row``, ``check_row``, ``check_step``),
every problem said as an issue at its cell with its fix.

The empty word (``""``) declares what a row with no Action is, where a template gives it a
meaning (a row that only lists a shot's members); a template that declares none refuses it.

A setting is declared once, for every word, in the template's ``settings``: its type, the
primitive it belongs to (:attr:`ManifestActions.PRIMITIVES`) and its bounds, so a name means
one thing in every word. A word lists the settings it takes and adds only what is its own:
its ``choices``, its ``default`` and whether it is ``required`` (:meth:`resolve` joins the two)::

    "settings": {"when": {"type": "choice", "primitive": "trigger"}},
    "actions": {"button": {..., "settings": {"when": {"choices": ["end", "start"], "default": "end"}}}}
"""

from __future__ import annotations

import functools
import json
import re
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

__all__ = ["ManifestActions"]

#: One problem with a row: the header of the cell it is in, and what is wrong with its fix.
Issue = Tuple[str, str]


class _ManifestActionsInternal(object):
    """Internal helpers for ManifestActions."""

    _SEGMENT = re.compile(r"\[([^\[\]]*)\]")
    _FIELD = re.compile(r"\{(\w+)\}")
    _COLOR = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")
    _OBJECT = re.compile(
        r"^[^\s;=,]+$"
    )  # one name, or a path (TABLE|KEY_GRP): no spaces, separators or pairs
    _FLAGS = {
        "on": True,
        "yes": True,
        "true": True,
        "off": False,
        "no": False,
        "false": False,
    }
    _SECOND = re.compile(
        r",\s*\w+\s*="
    )  # a second pair after a comma: settings are split by ; or a line

    @staticmethod
    def _joined(names: Sequence[str]) -> str:
        """*names* as words: ``A``, ``A and B``, ``A, B and C``."""
        names = [n for n in names if n]
        if len(names) < 2:
            return "".join(names)
        return "%s and %s" % (", ".join(names[:-1]), names[-1])

    @staticmethod
    def _fill(template: str, values: Mapping[str, str]) -> str:
        """*template* with its ``{fields}`` filled; a ``[bracketed part]`` whose field is empty is dropped."""

        def part(match: "re.Match") -> str:
            inner = match.group(1)
            fields = _ManifestActionsInternal._FIELD.findall(inner)
            return inner if all(values.get(f) for f in fields) else ""

        text = _ManifestActionsInternal._SEGMENT.sub(part, template)
        text = _ManifestActionsInternal._FIELD.sub(
            lambda m: values.get(m.group(1), ""), text
        )
        return re.sub(r"\s{2,}", " ", text).strip()

    @staticmethod
    def _value_error(
        name: str, value: str, declared: Mapping[str, Any]
    ) -> Optional[str]:
        """Why *value* is no value of the setting *name* as *declared*, with its fix; None where it is."""
        choices = declared.get("choices")
        kind = declared.get("type") or ("choice" if choices else "text")
        if kind != "text" and _ManifestActionsInternal._SECOND.search(value):
            return "'%s=%s' holds two settings: write a ; between them, not a comma" % (
                name,
                value,
            )
        if choices and value.lower() not in [str(c).lower() for c in choices]:
            return "'%s' is no %s: write one of %s" % (
                value,
                name,
                ", ".join(str(c) for c in choices),
            )
        if kind == "integer" and not re.fullmatch(r"[+-]?\d+", value):
            return "%s takes a whole number, not '%s': write one (3, or -1)" % (name, value)
        if kind in ("number", "integer"):
            try:
                number = float(value)
            except ValueError:
                return "%s takes a number, not '%s': write a number" % (name, value)
            low, high = declared.get("min"), declared.get("max")
            if low is not None and number < low:
                return "%s is at least %s, not %s: write %s or more" % (
                    name,
                    low,
                    value,
                    low,
                )
            if high is not None and number > high:
                return "%s is at most %s, not %s: write %s or less" % (
                    name,
                    high,
                    value,
                    high,
                )
        elif kind == "flag" and value.lower() not in _ManifestActionsInternal._FLAGS:
            return "%s is on or off, not '%s': write on or off" % (name, value)
        elif (
            kind == "color"
            and not choices
            and not _ManifestActionsInternal._COLOR.match(value)
        ):
            return (
                "%s takes a colour as #RRGGBB, not '%s': write its six hex digits (#ffcc00)"
                % (name, value)
            )
        elif kind == "object" and not _ManifestActionsInternal._OBJECT.match(value):
            return (
                "%s names one object, as the scene spells it, not '%s': write its name alone, or the end of "
                "its path that tells it apart where two share it" % (name, value)
            )
        return None


class ManifestActions(_ManifestActionsInternal):
    #: The words a sheet once wrote that are no block's: ``note`` (a row for people) is no word,
    #: its text belongs in the Notes column. Every other former word is its block's (``former``).
    RETIRED: Dict[str, str] = {"note": ""}

    #: Each primitive kind a word's ``acts`` names, and the surface it acts on, which is what the
    #: word's group follows from (:meth:`group_of`). A trigger is what starts it, an effect what it
    #: does, a look what is shown for its span.
    KINDS: Dict[str, Dict[str, str]] = {
        "trigger": {"start": "step", "end": "step", "after": "step", "select": "object", "hold": "object",
                    "near": "object", "button": "placard", "answer": "placard"},
        "effect": {"appear": "scene", "go": "scene", "state": "scene", "play": "scene", "move": "scene",
                   "speak": "scene", "advance": "step", "grab": "hand", "return": "hand", "check": "placard"},
        "look": {"highlight": "object", "pointer": "object", "xray": "object", "ring": "scene",
                 "list": "placard", "screen": "placard", "page": "placard"},
    }
    #: The groups both manifests list the words under, in their order: ``(name, what it holds,
    #: its rule over the surfaces a word's primitives act on)``. Disjoint: a word matches one.
    GROUPS: Tuple[Tuple[str, str, Any], ...] = (
        ("Placard", "what the placard offers and shows",
         lambda s: "placard" in s.values()),
        ("Interact", "what the user does to the scene, and the hand",
         lambda s: "placard" not in s.values() and (s.get("trigger") == "object" or s.get("effect") == "hand")),
        ("Hints", "marks an object; gone when its span ends",
         lambda s: s.get("look") == "object" and "effect" not in s),
        ("Scene", "the scene changes, and the task goes on, by itself",
         lambda s: "placard" not in s.values() and s.get("trigger") != "object" and s.get("effect") in ("scene", "step")),
    )

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def built_in() -> Mapping[str, Mapping[str, Any]]:
        """Every word file's declaration (``Mapping.WORDS_DIR``), by word, read once: what a
        reader with no template at hand (a panel's menu, the converter) reads a word from."""
        from pythontk.core_utils.engines.shots.manifest.mapping import Mapping as _Mapping

        out = {}
        for path in sorted(_Mapping.WORDS_DIR.glob("*.json")):
            if not path.stem.startswith("_"):
                out[path.stem] = json.loads(path.read_text(encoding="utf-8"))
        return MappingProxyType(out)

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def shared_settings() -> Mapping[str, Mapping[str, Any]]:
        """The settings every word takes, each as ``_settings.json`` declares it once (its type,
        primitive, bounds and help), by name, read once: what a word file's own ``{}`` for a
        setting means, where no template has merged them (:meth:`built_in`'s readers)."""
        from pythontk.core_utils.engines.shots.manifest.mapping import Mapping as _Mapping

        return MappingProxyType(json.loads(_Mapping.SETTINGS_FILE.read_text(encoding="utf-8")))

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def former() -> Mapping[str, str]:
        """The words a sheet once wrote, and what each is now: each word file's ``former``, and
        :attr:`RETIRED`. The one migration map, read by the converter (:meth:`migrate`) and the
        row check. Never a synonym a sheet may use: a sheet is written in the words of its
        template, and an old word is refused with its fix."""
        out = dict(ManifestActions.RETIRED)
        for word, declared in ManifestActions.built_in().items():
            for old in declared.get("former") or ():
                out[old] = word
        return MappingProxyType(out)

    @staticmethod
    def children(declared: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        """A block's children as its declaration lists them: each ``{name, title, settings,
        cells, aka}`` (the last three may be absent; a value ``""`` is the row's to give).
        Empty for a block with none, or for no declaration."""
        return [dict(c) for c in (declared or {}).get("children") or () if isinstance(c, dict)]

    @staticmethod
    def ready_made(child: Mapping[str, Any]) -> bool:
        """Whether *child* is whole as declared: every value it sets is given, so a menu can add
        it as it is (one a row must finish, such as a step to go to, is not)."""
        values = list((child.get("settings") or {}).values()) + list((child.get("cells") or {}).values())
        return all(str(v) != "" for v in values)

    @staticmethod
    def children_of(
        declared: Optional[Mapping[str, Any]],
        settings: Optional[Mapping[str, Any]] = None,
        cells: Optional[Mapping[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """The children of a block a row is, by its settings and cells: each child all of
        whose values the row has (``""``: any value there), less one another child that matches
        says more of, in the block's order. Empty for a row of the block as declared."""
        settings = {k: str(v).strip() for k, v in (settings or {}).items() if v is not None}
        cells = {k: str(v).strip() for k, v in (cells or {}).items() if v is not None}

        def same(own: str, value: str) -> bool:
            try:
                return float(own) == float(value)  # a number as a sheet writes it: 0, 0.0
            except ValueError:
                return own.lower() == value.lower()

        def has(given: Mapping[str, str], wanted: Mapping[str, Any]) -> bool:
            for key, value in wanted.items():
                own = given.get(key, "")
                if not own or (str(value) != "" and not same(own, str(value))):
                    return False
            return True

        hits = [
            c
            for c in ManifestActions.children(declared)
            if (c.get("settings") or c.get("cells"))
            and has(settings, c.get("settings") or {})
            and has(cells, c.get("cells") or {})
        ]

        def keys(c: Mapping[str, Any]) -> set:
            return set(c.get("settings") or {}) | {"cell:" + k for k in c.get("cells") or {}}

        return [c for c in hits if not any(keys(c) < keys(o) for o in hits)]

    @staticmethod
    def chip(
        word: str,
        declared: Optional[Mapping[str, Any]] = None,
        settings: Optional[Mapping[str, Any]] = None,
        cells: Optional[Mapping[str, Any]] = None,
    ) -> str:
        """A row as a chip says it: its block, the take it plays where its Clip cell names one
        (``Use A01_1``; a word that plays none, whose Clip only times its row, names none),
        then what makes it that child (``Use A07 hold``, ``Highlight ring``), then the values of
        its key (``distinct``) that no cell says, which tell it from the line's other rows of its
        block (``Point VALVE_BACK``, an object by its name; ``Use B02_2 after B02_1``), a child
        only a key's setting makes said by that value, then its label and where it goes
        (``Button 'YES' -> B05``). A
        row that is several children names each, in the block's order, joined by commas
        (``Ghost opacity, framed, shell``): a child's name may be two words (``after
        next``), so spaces alone would run them together. A child made only by a label or a
        To is said by those values.

        Parameters:
            word: The row's block.
            declared: Its declaration; None reads the word's file (:meth:`built_in`).
            settings: The row's settings.
            cells: The row's cells (``clip``, ``label``, ``to``, ...).
        """
        if declared is None:
            declared = ManifestActions.built_in().get(word)
        parts = [word.replace("_", " ").title()] if word else []
        clip = str((cells or {}).get("clip") or "").strip()
        if clip and (declared or {}).get("take"):
            parts.append(clip)
        own = (declared or {}).get("settings") or {}
        keyed: Dict[str, str] = {}
        for key in (declared or {}).get("distinct") or ():
            value = str((settings or {}).get(key) or "").strip()
            kind = (own.get(key) or {}).get("type") or (ManifestActions.shared_settings().get(key) or {}).get("type")
            if key in own and value:
                keyed[key] = value if kind == "object" else "%s %s" % (key, value)
        named = [
            c["name"]
            for c in ManifestActions.children_of(declared, settings, cells)
            if c.get("settings")
            and c.get("name")
            and not (
                set(c["settings"]) <= set(keyed)
                and all(str(v) == "" for v in c["settings"].values())
            )
        ]
        if named:
            parts.append(", ".join(named))
        parts.extend(keyed.values())
        label = str((cells or {}).get("label") or "").strip()
        to = str((cells or {}).get("to") or "").strip()
        if label:
            parts.append("'%s'" % label)
        if to:
            parts.append("\u2192 %s" % to)
        return " ".join(parts)

    @staticmethod
    def find(
        text: str, actions: Optional[Mapping[str, Any]] = None
    ) -> List[Tuple[str, Optional[Dict[str, Any]]]]:
        """The blocks *text* names, by their own name, a word a sheet once wrote for them, a
        word people use for them, or one of their children (its name, title or ``aka``): each
        ``(block, child)``, the child None where the block itself was named, in the blocks'
        order. What a search finds, and what the row check tells a sheet to write instead.

        Parameters:
            text: What was typed or written, in any case and spacing.
            actions: The template's declarations; None: the word files (:meth:`built_in`).
        """
        wanted = ManifestActions.word(text)
        if not wanted:
            return []
        actions = ManifestActions.built_in() if actions is None else actions
        out: List[Tuple[str, Optional[Dict[str, Any]]]] = []
        for word, declared in actions.items():
            if not word or not isinstance(declared, Mapping):
                continue
            own = [word] + list(declared.get("former") or ()) + list(declared.get("aka") or ())
            if wanted in {ManifestActions.word(n) for n in own}:
                out.append((word, None))
                continue
            for c in ManifestActions.children(declared):
                names = [c.get("name") or "", c.get("title") or ""] + list(c.get("aka") or ())
                if wanted in {ManifestActions.word(n) for n in names}:
                    out.append((word, c))
                    break
        return out

    @staticmethod
    def write_instead(block: str, child: Optional[Mapping[str, Any]], headers: Mapping[str, str]) -> str:
        """What to write for a block's child: the block, then the settings and cells that make it
        (``use, and trigger=hold in Settings``)."""

        def head(key: str) -> str:
            return headers.get(key) or key.title()

        if not child:
            return "write %s" % block
        said = []
        settings = child.get("settings") or {}
        if settings:
            shown = ", ".join("%s=%s" % (k, v) if str(v) != "" else "%s=<value>" % k for k, v in settings.items())
            said.append("%s in %s" % (shown, head("settings")))
        for key, value in (child.get("cells") or {}).items():
            said.append("%s in %s" % (value, head(key)) if str(value) != "" else "its %s" % head(key))
        return "write %s%s" % (block, ", and " + ManifestActions._joined(said) if said else "")

    @staticmethod
    def migrate(rows: Sequence[Dict[str, str]], action: str = "Action", notes: str = "Notes",
                step: str = "Step") -> List[Dict[str, str]]:
        """A sheet's rows in today's words (:meth:`former`): each old word renamed, and
        each ``note`` row folded into the Notes of an action row of its step (its own Notes,
        then its other cells' text, joined with ``; ``): the action row above it, else the
        next one. Rows are dicts by header, as a CSV reader gives them; the step rows and
        every other cell are left as they are.

        Parameters:
            rows: The sheet's rows, in order.
            action: The Action column's header.
            notes: The Notes column's header.
            step: The Step column's header (a row with an ID there is a step's own row).

        Returns:
            The rows, migrated: a new list; the input is not changed.
        """
        out: List[Dict[str, str]] = []
        last = None  # the step's latest action row (an index into out)
        waiting: List[str] = []  # note text for the step's next action row

        def join(at: int, texts: List[str]) -> None:
            out[at][notes] = "; ".join(t for t in [(out[at].get(notes) or "").strip()] + texts if t)

        for row in rows:
            row = dict(row)
            if (row.get(step) or "").strip():
                old = ManifestActions.former().get((row.get(action) or "").strip().lower())
                if old is not None:
                    row[action] = old  # a step row holds no action: an old word on one is renamed, a note's goes
                if waiting and last is None and out:
                    join(len(out) - 1, waiting)  # a step with no action row: its own row keeps them
                last, waiting = None, []
                out.append(row)
                continue
            word = (row.get(action) or "").strip()
            now = ManifestActions.former().get(word.lower())
            if now == "":
                said = [row.get(notes) or ""] + [v for k, v in row.items() if k not in (action, notes, step) and v]
                text = "; ".join(t.strip() for t in said if t and t.strip())
                if text and last is not None:
                    join(last, [text])
                elif text:
                    waiting.append(text)
                continue
            if now:
                row[action] = now
            out.append(row)
            if word:
                last = len(out) - 1
                if waiting:
                    join(last, waiting)
                    waiting = []
        if waiting and out:
            join(len(out) - 1, waiting)  # the last step had no action row: its own row keeps them
        return out

    @staticmethod
    def group_named(word: str) -> Optional[str]:
        """The group of the word named *word*, read from its file (``Mapping.WORDS_DIR``):
        what a panel sorts its words under. None for a word with no file (a template's
        own, a behavior no sheet writes)."""
        from pythontk.core_utils.engines.shots.manifest.mapping import Mapping

        path = Mapping.WORDS_DIR / f"{word}.json"
        if not word or not path.is_file():
            return None
        import json

        return ManifestActions.group_of(json.loads(path.read_text(encoding="utf-8")))

    @staticmethod
    def in_groups(words: Sequence[str]) -> List[Tuple[Optional[str], List[str]]]:
        """*words* sorted into :attr:`GROUPS`, in their order, each group's words in the
        order given, then those in no group (``None``): what a menu lists, a section each."""
        order = [name for name, _, _ in ManifestActions.GROUPS] + [None]
        found: Dict[Optional[str], List[str]] = {}
        for word in words:
            found.setdefault(ManifestActions.group_named(word), []).append(word)
        return [(group, found[group]) for group in order if group in found]

    @staticmethod
    def group_of(declared: Mapping[str, Any]) -> Optional[str]:
        """The group a word falls in: the one :attr:`GROUPS` rule the surfaces of its
        primitives (its ``acts``, by :attr:`KINDS`) match. Computed, never declared,
        so a project's own word lands in a group with no code.

        Parameters:
            declared: The word's declaration, as its template has it.

        Returns:
            The group's name; None for a word that acts on nothing (a row for people).

        Raises:
            ValueError: Its ``acts`` name a kind :attr:`KINDS` lacks, or match no
                group or several.
        """
        acts = declared.get("acts") or {}
        if not acts:
            return None
        surfaces = {}
        for primitive, kind in acts.items():
            table = ManifestActions.KINDS.get(primitive) or {}
            if kind not in table:
                raise ValueError(f"a {primitive} '{kind}' is none of {sorted(table)}")
            surfaces[primitive] = table[kind]
        hits = [name for name, _, rule in ManifestActions.GROUPS if rule(surfaces)]
        if len(hits) != 1:
            raise ValueError(f"its primitives {dict(acts)} match {hits or 'no group'}: a word matches one")
        return hits[0]

    """Rows read against a template's declared actions (``ColumnMap.actions``)."""

    #: The row cells a word may take or need; Settings and the notes are every word's.
    CELLS = ("target", "with", "clip", "members", "label", "to")
    #: What each cell holds, as the fix of a needed one left empty says it.
    HOLDS = {
        "target": "the part it is about, by its scene name",
        "with": "the tool in hand",
        "clip": "the take it plays (its step's ID; <ID>_<n> where the step plays several)",
        "members": "what its take animates",
        "label": "the words it shows",
        "to": "where it goes (next, a step's ID, restart, exit or retry)",
    }
    #: When a word happens: as its step starts, on the user, as it ends, or never (a note).
    WHEN = ("start", "user", "end", "none")
    #: Where a choice may go besides a step: the next step, the first, out, or nowhere (a wrong answer).
    DESTINATIONS = ("next", "restart", "exit", "retry")
    #: The types a setting may declare (``choices`` alone makes one a choice); ``integer`` is a
    #: whole number, as JSON Schema names it (a count, which a reader takes as an int);
    #: ``object`` is one object's exact name (a node's, or the end of its path that tells it
    #: apart where two share it); ``state`` one of its targets' indicator-light states, as the
    #: delivery's emissive groups name them (``off``, ``amber``), held to them by a reader that
    #: knows the delivery.
    SETTING_TYPES = (
        "text",
        "number",
        "integer",
        "flag",
        "choice",
        "color",
        "clip",
        "step",
        "span",
        "object",
        "state",
    )
    #: The parts a word is made of, each setting belonging to one: what starts it, what must be
    #: true first, what it does, what a shown thing looks like and where a placed thing sits.
    PRIMITIVES = ("trigger", "requirement", "effect", "look", "place")
    #: What a template's ``settings`` declares of each setting, once for every word.
    SETTING_KEYS = ("type", "primitive", "min", "max", "help")
    #: What a word adds of its own to a setting it takes.
    WORD_SETTING_KEYS = ("choices", "default", "required")
    #: What a word that places something places it for (its ``places``), read by Placement: where
    #: the user stands, where a pointer points from, where a picture is taken from, where a
    #: held part is brought. Its object is its ``where`` setting, else the helper made for it.
    PURPOSES = ("stand", "point", "view", "hold")
    #: The setting a word that places something names its object in.
    WHERE = "where"
    #: The span that is its own step's: a shown thing lasts until its step ends.
    SPAN_STEP = "step"
    #: The span of a word whose rows another word completes (its ``done_by``: a list's
    #: ``check``): it lasts through the step of the last of them, and goes as the next starts.
    SPAN_DONE = "done"

    @staticmethod
    def validate_actions(value: Any) -> List[str]:
        """What is wrong with a template's ``actions`` (``ColumnMap``'s field validator)."""
        if not isinstance(value, dict):
            return ["expected {word: declaration}"]
        errors: List[str] = []
        for word, declared in value.items():
            if not isinstance(declared, dict):
                errors.append("%r: expected a declaration (a mapping)" % word)
                continue
            if word != ManifestActions.word(word):
                errors.append(
                    "%r: a word is lower case with underscores (%r)"
                    % (word, ManifestActions.word(word))
                )
            own_settings = list(declared.get("settings") or {})
            for key in ("cells", "needs", "distinct"):
                unknown = [
                    c
                    for c in declared.get(key) or ()
                    if c not in ManifestActions.CELLS
                    and not (key == "distinct" and c in own_settings)
                ]
                if unknown:
                    errors.append(
                        "%r: %s names %s, not one of %s"
                        % (word, key, unknown, list(ManifestActions.CELLS))
                    )
            for group in declared.get("needs_any") or ():
                own = list(declared.get("cells") or ()) + list(
                    declared.get("settings") or {}
                )
                unknown = [c for c in group if c not in own]
                if unknown or len(group) < 2:
                    errors.append(
                        "%r: needs_any lists two or more of its cells or settings, not %s"
                        % (word, list(group))
                    )
            places = declared.get("places")
            if places is not None:
                if places not in ManifestActions.PURPOSES:
                    errors.append(
                        "%r: places one of %s, not %r"
                        % (word, list(ManifestActions.PURPOSES), places)
                    )
                if ManifestActions.WHERE not in (declared.get("settings") or {}):
                    errors.append(
                        "%r: a word that places something takes a '%s' setting"
                        % (word, ManifestActions.WHERE)
                    )
            for key in ("needs", "distinct"):
                missing = [
                    c
                    for c in declared.get(key) or ()
                    if c not in (declared.get("cells") or ())
                    and not (key == "distinct" and c in own_settings)
                ]
                if missing:
                    errors.append(
                        "%r: %s %s, which its cells do not list%s"
                        % (
                            word,
                            key,
                            missing,
                            " (nor its settings)" if key == "distinct" else "",
                        )
                    )
            if declared.get("when") not in (None,) + ManifestActions.WHEN:
                errors.append(
                    "%r: when is one of %s" % (word, list(ManifestActions.WHEN))
                )
            for name, setting in (declared.get("settings") or {}).items():
                keys = ManifestActions.WORD_SETTING_KEYS + ManifestActions.SETTING_KEYS
                kind = setting.get("type") if isinstance(setting, dict) else None
                if (
                    not isinstance(setting, dict)
                    or set(setting) - set(keys)
                    or kind not in (None,) + ManifestActions.SETTING_TYPES
                ):
                    errors.append(
                        "%r: setting %r is {%s}: its type (one of %s), primitive and bounds are the "
                        "template's settings'"
                        % (word, name, ", ".join(ManifestActions.WORD_SETTING_KEYS), list(ManifestActions.SETTING_TYPES))
                    )
            says = declared.get("says")
            if says is not None and not isinstance(says, (str, dict)):
                errors.append("%r: says is a sentence, or {condition: sentence}" % word)
            errors += ManifestActions._family_errors(word, declared)
        errors += ManifestActions._shared_name_errors(value)
        return errors

    #: What a block's child declares.
    CHILD_KEYS = ("name", "title", "settings", "cells", "aka")

    @staticmethod
    def _family_errors(word: str, declared: Mapping[str, Any]) -> List[str]:
        """What is wrong with a block's ``former``, ``aka`` and ``children``: lists of words, and
        each child a name and title made of settings it takes and cells it has."""
        errors: List[str] = []
        for key in ("former", "aka"):
            names = declared.get(key)
            if names is not None and (not isinstance(names, list) or not all(isinstance(n, str) and n for n in names)):
                errors.append("%r: %s is a list of words" % (word, key))
        for old in declared.get("former") or ():
            if isinstance(old, str) and old != ManifestActions.word(old):
                errors.append("%r: a former word is written as a sheet wrote it (%r)" % (word, ManifestActions.word(old)))
        children = declared.get("children")
        if children is None:
            return errors
        if not isinstance(children, list):
            return errors + ["%r: children is a list of {%s}" % (word, ", ".join(ManifestActions.CHILD_KEYS))]
        own_settings = set(declared.get("settings") or {})
        own_cells = set(declared.get("cells") or ())
        seen = set()
        for c in children:
            if not isinstance(c, dict) or set(c) - set(ManifestActions.CHILD_KEYS) or not c.get("name") or not c.get("title"):
                errors.append(
                    "%r: a child is {%s}, with a name and a title: %r"
                    % (word, ", ".join(ManifestActions.CHILD_KEYS), c)
                )
                continue
            if c["name"] in seen:
                errors.append("%r: two children are named %r" % (word, c["name"]))
            seen.add(c["name"])
            if not (c.get("settings") or c.get("cells")):
                errors.append("%r: its child %r sets nothing: a child is the block with settings" % (word, c["name"]))
            unknown = sorted(set(c.get("settings") or {}) - own_settings)
            if unknown:
                errors.append("%r: its child %r sets %s, which it does not take" % (word, c["name"], unknown))
            unknown = sorted(set(c.get("cells") or {}) - own_cells)
            if unknown:
                errors.append("%r: its child %r fills %s, which are not its cells" % (word, c["name"], unknown))
            choices = {n: (s or {}).get("choices") for n, s in (declared.get("settings") or {}).items()}
            for name, value in (c.get("settings") or {}).items():
                if value != "" and choices.get(name) and str(value) not in [str(v) for v in choices[name]]:
                    errors.append(
                        "%r: its child %r sets %s=%s, not one of %s" % (word, c["name"], name, value, choices[name])
                    )
        return errors

    @staticmethod
    def _shared_name_errors(actions: Mapping[str, Any]) -> List[str]:
        """Names that read as two things: a former word that is a word now, or the former of two
        blocks, or that another block's search words claim; a word's ``aka`` that is a word."""
        errors: List[str] = []
        words = {w for w in actions if w}
        owner: Dict[str, str] = {}
        for word, declared in actions.items():
            if not isinstance(declared, dict):
                continue
            for old in declared.get("former") or ():
                if old in words:
                    errors.append("%r: its former word %r is a word" % (word, old))
                elif owner.setdefault(old, word) != word:
                    errors.append("%r: its former word %r is also %r's" % (word, old, owner[old]))
            for name in declared.get("aka") or ():
                if ManifestActions.word(name) in words:
                    errors.append("%r: its search word %r is a word" % (word, name))
        for word, declared in actions.items():
            if not isinstance(declared, dict):
                continue
            names = list(declared.get("aka") or ()) + [
                n for c in ManifestActions.children(declared) for n in [c.get("name")] + list(c.get("aka") or ())
            ]
            for name in names:
                other = owner.get(ManifestActions.word(name or ""))
                if other and other != word:
                    errors.append("%r: %r is %r's former word, so it may not find %r" % (word, name, other, word))
        return errors

    @staticmethod
    def validate_settings(value: Any) -> List[str]:
        """What is wrong with a template's ``settings`` (``ColumnMap``'s field validator): each
        declared once, ``{type, primitive, min, max, help}``, its type one of
        :attr:`SETTING_TYPES` and its primitive one of :attr:`PRIMITIVES`."""
        if not isinstance(value, dict):
            return ["expected {setting: declaration}"]
        errors: List[str] = []
        for name, declared in value.items():
            if name != ManifestActions.word(name):
                errors.append(
                    "%r: a setting is lower case with underscores (%r)"
                    % (name, ManifestActions.word(name))
                )
            if not isinstance(declared, dict):
                errors.append("%r: expected a declaration (a mapping)" % name)
                continue
            unknown = set(declared) - set(ManifestActions.SETTING_KEYS)
            if unknown:
                errors.append(
                    "%r: declares %s, not one of %s: a word gives its own %s"
                    % (
                        name,
                        sorted(unknown),
                        list(ManifestActions.SETTING_KEYS),
                        ", ".join(ManifestActions.WORD_SETTING_KEYS),
                    )
                )
            if declared.get("type") not in ManifestActions.SETTING_TYPES:
                errors.append(
                    "%r: its type is one of %s" % (name, list(ManifestActions.SETTING_TYPES))
                )
            if declared.get("primitive") not in ManifestActions.PRIMITIVES:
                errors.append(
                    "%r: it belongs to one of %s (its primitive)"
                    % (name, list(ManifestActions.PRIMITIVES))
                )
        return errors

    @staticmethod
    def check_declared(actions: Mapping[str, Any], settings: Mapping[str, Any]) -> List[str]:
        """What is wrong between a template's words and its ``settings``: a setting a word takes
        that the template does not declare, a word restating a declared type, primitive or bound
        otherwise, a choice no word gives its choices, and a placing word whose ``where`` is no
        object. Empty where they agree."""
        errors: List[str] = []
        if not isinstance(actions, dict) or not isinstance(settings, dict):
            return errors
        for word, declared in actions.items():
            if not isinstance(declared, dict):
                continue
            for name, own in (declared.get("settings") or {}).items():
                table = settings.get(name)
                if not isinstance(table, dict):
                    errors.append(
                        "%r: takes the setting %r, which the template's settings do not declare: "
                        "declare it there once (type and primitive)" % (word, name)
                    )
                    continue
                for key in ManifestActions.SETTING_KEYS:
                    if isinstance(own, dict) and key in own and own[key] != table.get(key):
                        errors.append(
                            "%r: restates %r's %s as %r, which the template's settings declare %r: "
                            "a setting means one thing in every word" % (word, name, key, own[key], table.get(key))
                        )
                if table.get("type") == "choice" and not (own or {}).get("choices"):
                    errors.append("%r: gives the choice %r no choices" % (word, name))
            if declared.get("places") is not None and (settings.get(ManifestActions.WHERE) or {}).get("type") != "object":
                errors.append(
                    "%r: a word that places something takes '%s' declared of type object"
                    % (word, ManifestActions.WHERE)
                )
        return errors

    @staticmethod
    def resolve(actions: Mapping[str, Any], settings: Mapping[str, Any]) -> Dict[str, Any]:
        """*actions* with each setting a word takes declared whole: the template's declaration
        (*settings*) under what the word gives of its own (its choices, default, required), so
        every reader of a word reads one declaration. A word's own key wins; a name the template
        does not declare is left as the word gives it (:meth:`check_declared` says so)."""
        out: Dict[str, Any] = {}
        for word, declared in (actions or {}).items():
            if not isinstance(declared, dict) or not declared.get("settings"):
                out[word] = declared
                continue
            joined = {
                name: dict(settings.get(name) or {}, **(own or {}))
                for name, own in declared["settings"].items()
            }
            out[word] = dict(declared, settings=joined)
        return out

    @staticmethod
    def word(cell: str) -> str:
        """An Action cell as its word: lower case, anything but letters and digits an underscore
        (``"Pick Up"`` -> ``pick_up``). Nothing else about a cell is normalized."""
        return re.sub(r"[^0-9a-z]+", "_", (cell or "").strip().lower()).strip("_")

    @staticmethod
    def names(cell: str) -> List[str]:
        """The names a cell lists, one per line, in order."""
        return [n.strip() for n in (cell or "").splitlines() if n.strip()]

    @staticmethod
    def read_settings(cell: str) -> Tuple[Dict[str, str], List[str]]:
        """``(settings, errors)`` for a Settings cell: ``key=value`` pairs split by ``;`` or a line.

        A part that is no pair, or a name given twice, is an error; the names are lower-cased.
        """
        settings: Dict[str, str] = {}
        errors: List[str] = []
        for part in re.split(r"[;\n]", cell or ""):
            part = part.strip()
            if not part:
                continue
            name, equals, value = part.partition("=")
            name, value = name.strip().lower(), value.strip()
            if not equals or not name or not value:
                errors.append("'%s' is no setting: write name=value" % part)
            elif name in settings:
                errors.append("%s is set twice: keep one" % name)
            else:
                settings[name] = value
        return settings, errors

    @staticmethod
    def setting(
        row: Mapping[str, Any], declared: Optional[Mapping[str, Any]], name: str
    ) -> Optional[str]:
        """The value *row* gives the setting *name*, else its declared default (None: neither)."""
        value = (row.get("settings") or {}).get(name)
        if value is not None:
            return value
        default = ((declared or {}).get("settings") or {}).get(name, {}).get("default")
        return None if default is None else str(default)

    @staticmethod
    def check_row(
        row: Mapping[str, Any], actions: Mapping[str, Any], headers: Mapping[str, str]
    ) -> List[Issue]:
        """What is wrong with one row's own cells, each with its fix.

        Parameters:
            row: The row as the reader made it: ``word``, ``assets`` (its Target's names), ``with``
                and ``members`` (names), ``clip``, ``label``, ``to``, ``settings`` and
                ``setting_errors``.
            actions: The template's declarations.
            headers: ``{cell key: the sheet's own header}`` for the messages (``action``,
                ``target``, ``settings`` and each of :attr:`CELLS`).
        """
        issues: List[Issue] = []

        def head(key: str) -> str:
            return headers.get(key) or key.title()

        word = row.get("word", "")
        filled = {
            "target": bool(row.get("assets")),
            "with": bool(row.get("with")),
            "clip": bool(row.get("clip")),
            "members": bool(row.get("members")),
            "label": bool(row.get("label")),
            "to": bool(row.get("to")),
        }
        declared = actions.get(word)
        if declared is not None and declared.get("made"):
            issues.append(
                (
                    head("action"),
                    "'%s' is made from its step, never written in Action: %s" % (word, declared["made"]),
                )
            )
            return issues
        if declared is None:
            now = ManifestActions.former().get(word)
            found = ManifestActions.find(word, actions) if word and now is None else []
            if now is not None and word:
                issues.append(
                    (
                        head("action"),
                        "'%s' is now %s" % (word, "'%s': write it" % now if now else "no word: a comment goes in Notes"),
                    )
                )
            elif found:
                issues.append(
                    (
                        head("action"),
                        "'%s' is no word: it is %s"
                        % (
                            word,
                            " or ".join(
                                "%s (%s)" % (b, ManifestActions.write_instead(b, c, headers)) for b, c in found
                            ),
                        ),
                    )
                )
            elif word:
                known = ", ".join(sorted(w for w in actions if w))
                issues.append(
                    (
                        head("action"),
                        "'%s' is no action of this template: write one of %s"
                        % (word, known),
                    )
                )
            else:
                issues.append(
                    (
                        head("action"),
                        "the row fills %s and names no action: write one in %s"
                        % (
                            ManifestActions._joined(
                                [head(k) for k, on in filled.items() if on]
                                or [head("settings")]
                            ),
                            head("action"),
                        ),
                    )
                )
            return issues
        shown = word or "a row with no %s" % head("action")
        cells = declared.get("cells") or ()
        for key, on in filled.items():
            if on and key not in cells:
                issues.append(
                    (head(key), "%s takes no %s: clear it" % (shown, head(key)))
                )
        for key in declared.get("needs") or ():
            if not filled.get(key) and headers and key not in headers:
                continue  # the sheet has no such column: said once for the sheet (missing_columns)
            if not filled.get(key):
                issues.append(
                    (
                        head(key),
                        "%s needs its %s: write %s"
                        % (shown, head(key), ManifestActions.HOLDS[key]),
                    )
                )
        given = row.get("settings") or {}
        # Cells a variant needs beside the word's own (``needs_if``: {"trigger=near": ["with"]}): the part a near
        # use brings to its slot is its With, so a near row names it.
        for variant, cells in (declared.get("needs_if") or {}).items():
            name, _, value = variant.partition("=")
            chosen = given.get(name, ((declared.get("settings") or {}).get(name) or {}).get("default"))
            if str(chosen) == value:
                for key in cells:
                    if not (filled.get(key) or given.get(key)):
                        issues.append((head(key), "%s with %s needs its %s" % (shown, variant, head(key))))
        for group in declared.get("needs_any") or ():
            if not any(filled.get(key) or given.get(key) for key in group):
                named = [head(k) if k in ManifestActions.CELLS else k for k in group]
                issues.append(
                    (
                        head(group[0]),
                        "%s needs its %s: fill one of them"
                        % (shown, " or its ".join(named)),
                    )
                )
        to = row.get("to") or ""
        for error in row.get("setting_errors") or ():
            issues.append((head("settings"), error))
        settings = declared.get("settings") or {}
        for name, value in (row.get("settings") or {}).items():
            if name not in settings:
                issues.append(
                    (
                        head("settings"),
                        "%s has no setting '%s': %s"
                        % (shown, name, ManifestActions._instead(settings)),
                    )
                )
                continue
            error = ManifestActions._value_error(name, value, settings[name])
            if error:
                issues.append((head("settings"), error))
        for name, setting in settings.items():
            if setting.get("required") and name not in (row.get("settings") or {}):
                issues.append(
                    (
                        head("settings"),
                        "%s needs its %s: write %s=<value>" % (shown, name, name),
                    )
                )
        if (
            to
            and "to" in cells
            and to.lower() in ManifestActions.DESTINATIONS
            and to != to.lower()
        ):
            issues.append(
                (
                    head("to"),
                    "'%s' is written in lower case: write %s" % (to, to.lower()),
                )
            )
        return issues

    @staticmethod
    def check_step(
        rows: Sequence[Mapping[str, Any]],
        actions: Mapping[str, Any],
        headers: Mapping[str, str],
        step_id: str,
        step_ids: Sequence[str],
        legal=None,
    ) -> List[Tuple[int, Issue, bool]]:
        """What is wrong between one step's rows and the sheet: ``[(row index, issue, is a warning)]``.

        A take two rows play, an effect row or an ``after`` naming a take its step lacks, a choice
        going to a step the sheet lacks, two rows of a word on one object (or the step) sharing what the
        word declares ``distinct`` (two buttons of one Label; a word declaring none: two rows at all), two rows whose own helpers would share a name
        (``ManifestPlacement.helper_names``); and, as a warning, a take not named for its step (its
        ID, or its ID and ``_<n>``) and a span that names a step the sheet has passed (what it
        shows would stay).

        Parameters:
            rows: The step's rows, read.
            actions: The template's declarations.
            headers: ``{cell key: header}`` for the messages.
            step_id: The step's ID as the reader spells it.
            step_ids: Every step's ID, as the reader spells them.
            legal: How a step ID written in a cell is spelled as the reader spells it (``B03.5`` -> ``B03_5``).
        """
        legal = legal or (lambda text: text)

        def head(key: str) -> str:
            return headers.get(key) or key.title()

        out: List[Tuple[int, Issue, bool]] = []
        # Two rows naming no helper that would be given one name (ManifestPlacement.helper_names: one purpose, one
        # target): the second must say which object it happens at.
        from pythontk.core_utils.engines.shots.manifest.manifest_placement import (
            ManifestPlacement,
        )

        placing = [
            dict(row, places=(actions.get(row.get("word", "")) or {}).get("places"))
            for row in rows
        ]
        helpers: Dict[str, int] = {}
        for n, helper in enumerate(
            ManifestPlacement.helper_names(step_id, placing) if step_id else ()
        ):
            if helper is None:
                continue
            if helper in helpers:
                out.append(
                    (
                        n,
                        (
                            head("settings"),
                            "an earlier row of the step names its own helper %s too: give this one "
                            "its own object (where=<name>), or both would be the one helper"
                            % helper,
                        ),
                        False,
                    )
                )
            else:
                helpers[helper] = n
        takes: Dict[str, int] = {}
        for n, row in enumerate(rows):
            if row.get("take") and row.get("clip"):
                if row["clip"] in takes:
                    out.append(
                        (
                            n,
                            (
                                head("clip"),
                                "the take %s is played by an earlier row of the step: "
                                "name this row's own take" % row["clip"],
                            ),
                            False,
                        )
                    )
                else:
                    takes[row["clip"]] = n
        for n, row in enumerate(rows):
            declared = actions.get(row.get("word", "")) or {}
            clip = row.get("clip") or ""
            if (
                clip
                and row.get("take")
                and not re.fullmatch(r"%s(?:_\d+)?" % re.escape(step_id), legal(clip))
            ):
                out.append(
                    (
                        n,
                        (
                            head("clip"),
                            "the take %s is not named for its step: %s, or %s_<n>, "
                            "says which step it is everywhere"
                            % (clip, step_id, step_id),
                        ),
                        True,
                    )
                )
            if (
                clip
                and not row.get("take")
                and "clip" in (declared.get("cells") or ())
                and clip not in takes
            ):
                out.append(
                    (
                        n,
                        (
                            head("clip"),
                            "no row of the step plays a take %s: name one of %s, or clear it"
                            % (clip, ", ".join(takes) or "its takes (it has none)"),
                        ),
                        False,
                    )
                )
            for name, setting in (declared.get("settings") or {}).items():
                value = (row.get("settings") or {}).get(name)
                if (
                    value
                    and setting.get("type") == "clip"
                    and (value not in takes or takes[value] == n)
                ):
                    others = ", ".join(t for t, at in takes.items() if at != n)
                    out.append(
                        (
                            n,
                            (
                                head("settings"),
                                "%s names the take %s, which no other row of the step plays: %s"
                                % (
                                    name,
                                    value,
                                    "name one of %s, or clear it" % others
                                    if others
                                    else "clear it",
                                ),
                            ),
                            False,
                        )
                    )
                if (
                    value
                    and setting.get("type") == "step"
                    and legal(value) not in step_ids
                ):
                    out.append(
                        (
                            n,
                            (
                                head("settings"),
                                "%s names the step %s, which the sheet lacks: write a step's ID"
                                % (name, value),
                            ),
                            False,
                        )
                    )
                if (
                    value
                    and setting.get("type") == "span"
                    and value.lower() == ManifestActions.SPAN_DONE
                    and not declared.get("done_by")
                ):
                    out.append(
                        (
                            n,
                            (
                                head("settings"),
                                "nothing completes a %s row, so %s=%s never ends: write a step's ID, or %s"
                                % (row.get("word", ""), name, value, ManifestActions.SPAN_STEP),
                            ),
                            False,
                        )
                    )
                elif (
                    value
                    and setting.get("type") == "span"
                    and value.lower() not in (ManifestActions.SPAN_STEP, ManifestActions.SPAN_DONE)
                ):
                    if legal(value) not in step_ids:
                        out.append(
                            (
                                n,
                                (
                                    head("settings"),
                                    "the sheet has no step %s for %s: write a step's ID, or %s "
                                    "(while its own step runs)"
                                    % (value, name, ManifestActions.SPAN_STEP),
                                ),
                                False,
                            )
                        )
                    elif step_id in step_ids and step_ids.index(
                        legal(value)
                    ) <= step_ids.index(step_id):
                        # It ends as that step starts, and the sheet is past it: only a jump back ends it.
                        out.append(
                            (
                                n,
                                (
                                    head("settings"),
                                    "%s names %s, which the sheet is past by this step, so what "
                                    "the row shows stays: name a later step, or %s"
                                    % (name, value, ManifestActions.SPAN_STEP),
                                ),
                                True,
                            )
                        )
            to = row.get("to") or ""
            if (
                to
                and "to" in (declared.get("cells") or ())
                and to.lower() not in ManifestActions.DESTINATIONS
                and legal(to) not in step_ids
            ):
                out.append(
                    (
                        n,
                        (
                            head("to"),
                            "the sheet has no step %s: write a step's ID, or one of %s"
                            % (to, ", ".join(ManifestActions.DESTINATIONS)),
                        ),
                        False,
                    )
                )
        out.extend(ManifestActions._keyed(rows, actions, head, {n for n, _, warned in out if not warned}))
        return out

    @staticmethod
    def _keyed(
        rows: Sequence[Mapping[str, Any]],
        actions: Mapping[str, Any],
        head,
        said: Set[int],
    ) -> List[Tuple[int, Issue, bool]]:
        """Two rows of a step that are one row: a row is its object, its block and the values of
        what its block declares ``distinct`` (cells or settings), and no two rows of a step share
        that. A block that declares nothing is one to an object in a step (one to a step, where it
        names no object), on each object it names. The key's own primitive says how two stand together: a label, the
        options of a choice; a ``where``, side by side, a helper each; a take, each its own;
        ``after``, in turn. A row an earlier check of the step already refused (*said*) is left to
        what it said.
        """
        out: List[Tuple[int, Issue, bool]] = []
        seen: Dict[Tuple[Any, ...], int] = {}
        for n, row in enumerate(rows):
            word = row.get("word", "")
            declared = actions.get(word)
            if not word or declared is None or n in said:
                continue
            keys = list(declared.get("distinct") or ())
            cells = declared.get("cells") or ()
            own = declared.get("settings") or {}

            def value(key: str) -> str:
                raw = row.get(key) if key in cells else (row.get("settings") or {}).get(key)
                return " ".join(str(raw or "").split())

            # A line is one object (a row naming several stands on each of theirs), or the step.
            key = tuple(value(k).lower() for k in keys)
            clashes = [a for a in row.get("assets") or [""] if seen.setdefault((word, a) + key, n) != n]  # each registered
            target = clashes[0] if clashes else None
            if target is None:
                continue
            at = " at %s" % target if target else ""
            if not keys:
                one = "one to an object in a step" if target else "one to a step"
                text = "%s an earlier %s row%s, and a %s is %s: keep one row and write its settings there, or move this one to a later step" % (
                    "%s has" % target if target else "the step has",
                    word,
                    " in this step" if target else "",
                    word,
                    one,
                )
                out.append((n, (head("action"), text), False))
            elif all(k in cells for k in keys):
                # A cell names it (two buttons of one Label): each needs its own.
                out.append(
                    (
                        n,
                        (
                            head(keys[0]),
                            "another %s row of the step%s has the %s '%s': give each its own"
                            % (word, at, " and ".join(head(k) for k in keys), " ".join(value(k) for k in keys)),
                        ),
                        False,
                    )
                )
            else:
                names = " and ".join(k.title() for k in keys)
                fix = ", ".join(
                    "%s=<%s>"
                    % (
                        k,
                        {"object": "name", "clip": "take"}.get(
                            (own.get(k) or {}).get("type") or "", (own.get(k) or {}).get("type") or "value"
                        ),
                    )
                    for k in keys
                    if k not in cells
                )
                values = [value(k) for k in keys]
                same = (
                    "has the same %s '%s'" % (names, " ".join(v for v in values if v))
                    if any(values)
                    else "has no %s either" % names
                )
                out.append(
                    (
                        n,
                        (
                            head("settings"),
                            "another %s row of the step%s %s: give this one its own (%s)" % (word, at, same, fix),
                        ),
                        False,
                    )
                )
        return out

    @staticmethod
    def step_rows(
        steps: Sequence[Any], actions: Mapping[str, Any], every_page: bool = False
    ) -> Dict[str, List[Dict[str, Any]]]:
        """The rows each step makes of its own cells and rows: the words a template declares
        ``made``, by step ID, in the template's order of them. What both manifests show and build
        beside the rows the sheet writes; never written in Action, never written back to a sheet.

        - ``placard`` where the step's Placard cell is filled (its words in the row's ``placard``), a
          row of the step is triggered from the placard (a button, an answer), or a list is up over
          the step: from the list's step to the one before its span ends (``done``: through the step
          of the last row that completes it; ``step``: it goes as its own step ends, and puts up no
          page); on every step where *every_page*.
        - ``voice`` where the step's Voice or Audio cell is filled.
        - ``advance`` where no row of the step is triggered from the placard; its ``to`` is the
          step row's To.

        Parameters:
            steps: The steps as the reader made them (``BuilderStep``): their ``rows`` (each read,
                its ``word`` and ``settings``), ``audio`` (the Voice cell), ``to``, and the
                pass-through ``placard_text`` and ``audio_file``.
            actions: The template's declarations.
            every_page: A page on every step (the course's option).
        """
        made = [w for w, d in actions.items() if w and (d or {}).get("made")]
        if not made:
            return {}

        def surfaces(word: str) -> Dict[str, str]:
            acts = (actions.get(word) or {}).get("acts") or {}
            return {kind: ManifestActions.KINDS.get(kind, {}).get(name, "") for kind, name in acts.items()}

        def rows_of(step: Any) -> List[Mapping[str, Any]]:
            return [r for r in getattr(step, "rows", None) or () if r.get("word")]

        ids = [getattr(step, "step_id", "") for step in steps]
        up: set = set()  # the steps a list is up over
        for i, step in enumerate(steps):
            for row in rows_of(step):
                declared = actions.get(row["word"]) or {}
                done_by = declared.get("done_by")
                if not done_by or surfaces(row["word"]).get("look") != "placard":
                    continue
                span = str(ManifestActions.setting(row, declared, "until") or "").strip()
                if span.lower() == ManifestActions.SPAN_STEP:
                    continue
                end = len(steps)  # no end: up to the task's end
                if span.lower() == ManifestActions.SPAN_DONE:
                    last = -1
                    for j in range(i, len(steps)):
                        later = rows_of(steps[j])
                        if j > i and any(r["word"] == row["word"] for r in later):
                            break
                        if any(r["word"] == done_by for r in later):
                            last = j
                    end = last + 1 if last >= 0 else len(steps)
                elif span:
                    named = [n for n, sid in enumerate(ids) if sid.upper() == span.upper().replace(".", "_")]
                    end = named[0] if named else len(steps)
                up.update(ids[i:max(end, i)])

        out: Dict[str, List[Dict[str, Any]]] = {}
        for step in steps:
            sid = getattr(step, "step_id", "")
            columns = step.pass_through if hasattr(step, "pass_through") else {}
            chooses = any(surfaces(r["word"]).get("trigger") == "placard" for r in rows_of(step))
            text = str(columns.get("placard_text") or "").strip()
            wanted = {
                "placard": every_page or bool(text) or chooses or sid in up,
                "voice": bool(str(getattr(step, "audio", "") or "").strip() or str(columns.get("audio_file") or "").strip()),
                "advance": not chooses,
            }
            rows = []
            for word in made:
                if not wanted.get(word):
                    continue
                row: Dict[str, Any] = {"word": word, "settings": {}, "assets": []}
                if word == "placard" and text:
                    row["placard"] = text
                if word == "advance" and getattr(step, "to", ""):
                    row["to"] = step.to
                rows.append(row)
            if rows:
                out[sid] = rows
        return out

    @staticmethod
    def _instead(settings: Mapping[str, Any]) -> str:
        """The fix for a setting a word or a step does not have: the ones it has, else to clear it."""
        return (
            "clear it, or write one of %s" % ", ".join(sorted(settings))
            if settings
            else "clear it (it has none)"
        )

    @staticmethod
    def missing_columns(
        rows: Sequence[Mapping[str, Any]], actions: Mapping[str, Any]
    ) -> List[Issue]:
        """The columns *rows* need and their sheet's header lacks, each once: ``[(the Action
        column's header, what is missing and its fix)]``. A row says its own empty cell
        (:meth:`check_row`); a column the sheet does not have is the sheet's, said once.

        Parameters:
            rows: Rows as the reader made them, each with its ``word`` and ``headers``
                (``{cell key: the sheet's own header}`` for the columns its header carries).
            actions: The template's declarations.
        """
        lacking: Dict[str, List[str]] = {}
        action = "Action"
        for row in rows:
            headers = row.get("headers") or {}
            action = headers.get("action") or action
            for key in (actions.get(row.get("word", "")) or {}).get("needs") or ():
                if (
                    headers
                    and key not in headers
                    and row["word"] not in lacking.setdefault(key, [])
                ):
                    lacking[key].append(row["word"])
        return [
            (
                action,
                "the sheet has no %s column, which %s need%s: add the column"
                % (
                    key.title(),
                    ManifestActions._joined(sorted(words)),
                    "" if len(words) > 1 else "s",
                ),
            )
            for key, words in lacking.items()
            if words
        ]

    @staticmethod
    def check_step_row(
        to: str,
        settings: Mapping[str, str],
        errors: Sequence[str],
        declared: Mapping[str, Any],
        headers: Mapping[str, str],
        step_ids: Sequence[str],
        legal=None,
    ) -> List[Issue]:
        """What is wrong with a step row's own To and Settings, each with its fix.

        Parameters:
            to: Its To cell: where the step goes by itself once done.
            settings: Its Settings cell, read (:meth:`read_settings`).
            errors: What that reading could not read.
            declared: The settings a step may have (the template's ``step_settings``).
            headers: ``{cell key: header}`` for the messages.
            step_ids: Every step's ID, as the reader spells them.
            legal: How a step ID written in a cell is spelled as the reader spells it.
        """
        legal = legal or (lambda text: text)
        issues: List[Issue] = [
            (headers.get("settings") or "Settings", error) for error in errors
        ]
        if (
            to
            and to.lower() not in ("next", "restart", "exit")
            and legal(to) not in step_ids
        ):
            issues.append(
                (
                    headers.get("to") or "To",
                    "the sheet has no step %s: write a step's ID, next, "
                    "restart or exit" % to,
                )
            )
        for name, value in settings.items():
            if name not in declared:
                issues.append(
                    (
                        headers.get("settings") or "Settings",
                        "a step has no setting '%s': %s"
                        % (name, ManifestActions._instead(declared)),
                    )
                )
                continue
            error = ManifestActions._value_error(name, value, declared[name])
            if error:
                issues.append((headers.get("settings") or "Settings", error))
        return issues

    @staticmethod
    def sentence(row: Mapping[str, Any], actions: Mapping[str, Any]) -> str:
        """The row said as a sentence, from its word's ``says`` (empty: the word declares none).

        ``says`` is one sentence, or ``{condition: sentence}``: the first whose condition
        (``name=value``, of a cell or a setting, its default counted) holds, else the one under ``""``.
        """
        declared = actions.get(row.get("word", ""))
        if not declared:
            return ""
        says = declared.get("says") or ""
        values = {
            "target": ManifestActions._joined(row.get("assets") or ()),
            "with": ManifestActions._joined(row.get("with") or ()),
            "members": ManifestActions._joined(row.get("members") or ()),
            "clip": row.get("clip") or "",
            "to": row.get("to") or "",
            "label": ", ".join(ManifestActions.names(row.get("label") or "")),
        }
        for name, setting in (declared.get("settings") or {}).items():
            # A span is said where the row writes one: its default (its step, done) goes without saying.
            own = (setting or {}).get("type") == "span"
            values.setdefault(name, ((row.get("settings") or {}).get(name) if own else ManifestActions.setting(row, declared, name)) or "")
        if isinstance(says, dict):
            chosen = says.get("", "")
            for condition, text in says.items():
                name, equals, value = condition.partition("=")
                if (
                    equals
                    and str(values.get(name.strip(), "")).lower()
                    == value.strip().lower()
                ):
                    chosen = text
                    break
            says = chosen
        return ManifestActions._fill(says, values)

    @staticmethod
    def objects(row: Mapping[str, Any], actions: Mapping[str, Any]) -> List[str]:
        """Every object a row names, each once: its Target, With and Members, and each setting its
        word declares an object (``where``) -- what a sheet read alone stands for its delivery by."""
        out: List[str] = []
        named = (
            list(row.get("assets") or ())
            + list(row.get("with") or ())
            + list(row.get("members") or ())
        )
        declared = (actions.get(row.get("word", "")) or {}).get("settings") or {}
        named += [
            str(value)
            for name, value in (row.get("settings") or {}).items()
            if (declared.get(name) or {}).get("type") == "object" and value
        ]
        for name in named:
            if name not in out:
                out.append(name)
        return out

    @staticmethod
    def members(row: Mapping[str, Any]) -> List[str]:
        """What the take a row plays animates: its Members, else its Target's and its With's names."""
        listed = list(row.get("members") or ())
        if listed:
            return listed
        out: List[str] = []
        for name in list(row.get("assets") or ()) + list(row.get("with") or ()):
            if name not in out:
                out.append(name)
        return out

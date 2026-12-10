# !/usr/bin/python
# coding=utf-8
"""Tests for a sheet in the cell format (``ManifestActions`` and the reader's cell rows).

DCC-free. A template that declares its actions reads a row by its cells: the word in its
Action cell, the names in Target, With and Members, its take in Clip, a choice's Label and
To, and its Settings. These hold the declared words to their cells, each issue to its cell
and fix, a row said back as a sentence, and a shot per take.
"""

import csv
import io
import os
import sys
import tempfile
import unittest

_PKG_PARENT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PKG_PARENT not in sys.path:
    sys.path.insert(0, _PKG_PARENT)

from pythontk.core_utils.engines.shots.manifest.manifest_actions import ManifestActions
from pythontk.core_utils.engines.shots.manifest.manifest_model import ColumnMap
from pythontk.core_utils.engines.shots.manifest.mapping import Mapping
from pythontk.core_utils.schema_spec import SchemaError

HEADER = "Step,Step Name,Voice,Placard,Audio,Action,Target,With,Clip,Members,Label,To,Settings,Notes"


def _as_written(row: str) -> list:
    """*row* as the sheet writes it. A test writes a step and its first action on one line for
    brevity; a sheet writes the step's own row, then the action on the row below it."""
    cells = next(csv.reader(io.StringIO(row)))
    if len(cells) != len(HEADER.split(",")) or not cells[0] or not any(cells[5:11]):
        return [cells]
    return [cells[:5] + [""] * 9, [""] * 5 + cells[5:]]


def _sheet(*rows: str, as_written: bool = False) -> str:
    """A sheet of *rows* under the cell format's header, as a temp CSV's path; *as_written* writes
    each row as the test gives it (:func:`_as_written` otherwise)."""
    fd, path = tempfile.mkstemp(suffix=".csv")
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(HEADER.split(","))
        for row in rows:
            writer.writerows(
                [next(csv.reader(io.StringIO(row)))] if as_written else _as_written(row)
            )
    return path


def _read(
    *rows: str, template: str = "interactive", as_written: bool = False, **options
):
    path = _sheet(*rows, as_written=as_written)
    try:
        return Mapping.resolve(path, name=template, options=options or None)
    finally:
        os.remove(path)


def _issues(steps):
    return [
        issue for step in steps for row in step.rows for issue in row.get("issues", ())
    ]


class TestWordsAndSettings(unittest.TestCase):
    def test_a_word_is_read_without_regard_to_case_or_spacing(self):
        self.assertEqual(ManifestActions.word(" Pick Up "), "pick_up")
        self.assertEqual(ManifestActions.word("USE"), "use")

    def test_a_settings_cell_is_pairs_and_says_what_is_no_pair(self):
        settings, errors = ManifestActions.read_settings("Trigger=hold; seconds = 2")
        self.assertEqual(settings, {"trigger": "hold", "seconds": "2"})
        self.assertEqual(errors, [])
        _, errors = ManifestActions.read_settings("hold; trigger=a; trigger=b")
        self.assertEqual(len(errors), 2)
        self.assertIn("name=value", errors[0])
        self.assertIn("twice", errors[1])

    def test_a_template_refuses_a_malformed_declaration(self):
        bad = {
            "Use": {
                "cells": ["target", "tool"],
                "needs": ["clip"],
                "when": "later",
                "settings": {"x": {"type": "date"}},
            },
            "go": {
                "cells": ["target"],
                "places": "fly",
                "needs_any": [["target", "nowhere"]],
            },
        }
        errors = ManifestActions.validate_actions(bad)
        text = " ".join(errors)
        for word in (
            "lower case",
            "tool",
            "needs",
            "when",
            "setting 'x'",
            "places one of",
            "a 'where' setting",
            "needs_any",
        ):
            self.assertIn(word, text)
        with self.assertRaises(SchemaError):
            ColumnMap.validate({"actions": bad}).raise_or_warn()

    def test_a_setting_is_declared_once_and_a_word_gives_only_its_own(self):
        """A setting's type and primitive are the template's ``settings``, once for every word: a word
        restating one otherwise, taking one the template does not declare, or leaving a choice without
        choices is refused, and a word read from the template carries its setting declared whole."""
        settings = {"fade": {"type": "number", "min": 0, "primitive": "look"},
                    "where": {"type": "text", "primitive": "place"}}
        actions = {"show": {"cells": ["target"], "settings": {"fade": {"type": "text"}, "blink": {}}},
                   "go": {"cells": ["target"], "places": "stand", "settings": {"where": {}}}}
        text = " ".join(ManifestActions.check_declared(actions, settings))
        for said in ("restates 'fade''s type", "'blink'", "of type object"):
            self.assertIn(said, text)
        self.assertIn("primitive", " ".join(ManifestActions.validate_settings({"x": {"type": "number"}})))
        declared = Mapping.load_mapping("interactive")["columns"]["actions"]["button"]["settings"]["when"]
        self.assertEqual((declared["type"], declared["primitive"], declared["default"]), ("choice", "trigger", "end"))
        with self.assertRaises(SchemaError):
            ColumnMap.validate({"settings": settings, "actions": actions}).raise_or_warn()

    def test_every_word_of_a_built_in_template_takes_settings_its_template_declares(self):
        for name in ("interactive", "linear"):
            columns = Mapping.load_mapping(name)["columns"]
            self.assertEqual(ManifestActions.check_declared(columns["actions"], columns["settings"]), [], name)
            used = {s for word in columns["actions"].values() for s in word.get("settings") or {}}
            self.assertEqual(used, set(columns["settings"]), "%s declares only the settings its words take" % name)

    def test_the_words_a_build_keys_are_declared_and_linear_declares_no_other(self):
        from pythontk.core_utils.engines.shots.manifest.behaviors import Behaviors

        keyed = set(Behaviors.list_behaviors())
        linear = set(Mapping.load_mapping("linear")["columns"]["actions"]) - {""}
        self.assertLessEqual(
            linear, keyed, "a Linear sheet's every word is one the Shot Manifest keys"
        )
        self.assertLessEqual(
            {"show", "hide", "highlight"},
            set(Mapping.load_mapping("interactive")["columns"]["actions"]),
        )

    def test_the_built_in_templates_declare_their_words(self):
        interactive = Mapping.load_mapping("interactive")["columns"]["actions"]
        self.assertEqual(len(interactive), 20, "the 17 words a sheet writes and the 3 its steps make")
        self.assertEqual(sorted(w for w, d in interactive.items() if d.get("made")), ["advance", "placard", "voice"])
        self.assertEqual(ManifestActions.validate_actions(interactive), [])
        linear = Mapping.load_mapping("linear")["columns"]["actions"]
        self.assertEqual(
            sorted(linear), ["", "ghost", "hide", "highlight", "show"]
        )


class TestGhost(unittest.TestCase):
    """``ghost | DOOR``: a part made see-through for its span, to show what is behind it
    (technical illustration's ghosted view). Added: 2026-11-27"""

    def test_a_ghost_lasts_its_step_or_until_a_named_step(self):
        steps = _read(
            "A01,Explain,This is the filter.,,,ghost,DOOR,,,,,,,",
            ",,,,,highlight,FILTER,,,,,,,",
            ",,,,,ghost,PANEL,,,,,,until=A02,",
            "A02,Open,Open the door.,,,use,HANDLE,,A02,,,,,",
        )
        self.assertEqual(_issues(steps), [])
        says = [row["says"] for row in steps[0].rows]
        self.assertEqual(says[0], "DOOR is ghosted")
        self.assertEqual(says[2], "PANEL is ghosted until A02")

    def test_a_ghost_takes_no_take_in_a_task_and_its_span_is_held_to_the_sheet(self):
        """A task's ghost is the step's (it shows what the user is about to do), so it
        names no take; its span is a step the sheet has."""
        steps = _read(
            "A01,Explain,This is the filter.,,,ghost,DOOR,,A01,,,,until=Z99,",
            "A02,Open,Open the door.,,,use,HANDLE,,A02,,,,,",
        )
        text = " ".join(i for _, i in _issues(steps))
        self.assertIn("takes no Clip", text)
        self.assertIn("Z99", text)

    def test_a_linear_ghost_is_keyed_into_its_steps_shot_and_may_span_more(self):
        """A ghost lasts its own step by default, in a Linear sheet as in a task; its
        ``until`` may span later steps (the maintainer, 2026-11-27: "Ghosting can span
        shots but likely not the default"). One word, one declaration, in every template."""
        steps = _read(
            "A01,Open,The cover comes off.,,,ghost,ACCESS_COVER,,,,,,,",
            ",,,,,highlight,FILTER,,,,,,,",
            template="linear",
        )
        self.assertEqual(_issues(steps), [])
        self.assertEqual(
            [(o.name, o.behaviors) for o in steps[0].objects],
            [("ACCESS_COVER", ["ghost"]), ("FILTER", ["highlight"])],
        )
        steps = _read(
            "A01,Open,The cover comes off.,,,ghost,ACCESS_COVER,,,,,,until=A02,",
            "A02,Close,The cover goes back.,,,highlight,FILTER,,,,,,,",
            template="linear",
        )
        self.assertEqual(_issues(steps), [], "a span across steps is the row's to say")

    def test_a_look_whose_until_names_a_later_step_is_keyed_until_that_steps_shot_starts(self):
        """Revision 4.2, phase 4 (2026-11-27): a Linear ghost's ``until`` keys one dip across shots, from its shot's
        start to where the named step's shot starts (a span means "until that step starts" in every tool)."""
        from types import SimpleNamespace

        from pythontk.core_utils.engines.shots.manifest.behaviors import Behaviors

        a01, a02, a03 = (SimpleNamespace(name=n, start=s, end=e) for n, s, e in (("A01", 0, 100), ("A02", 110, 200), ("A03", 210, 300)))
        store = SimpleNamespace(shots=[a01, a02, a03], takes_of=lambda shot: [],
                                shot_by_name=lambda name: next((s for s in (a01, a02, a03) if s.name == name), None))
        self.assertEqual(Behaviors.look_span(a01, None, store, "A03"), (0.0, 210.0), "across A02, to A03's start")
        self.assertEqual(Behaviors.look_span(a01, None, store, "step"), (0.0, 100.0), "its own shot")
        self.assertEqual(Behaviors.look_span(a01, None, store, "Z99"), (0.0, 100.0), "no such shot: its own")
        self.assertEqual(Behaviors.look_span(a02, None, store, "A01"), (110.0, 200.0), "a step it is past: its own")

        from pythontk.core_utils.engines.shots.shot_model import ShotBlock

        keyed = []
        shot = ShotBlock(shot_id=0, name="A01", start=0.0, end=100.0, objects=["COVER"],
                         metadata={"behaviors": [{"name": "COVER", "behavior": "ghost", "settings": {"until": "A03"}}]})
        Behaviors.apply_to_shots([shot], lambda obj, behavior, start, end, **kw: keyed.append((behavior, start, end)) or [],
                                 exists_fn=lambda *a: True, has_keys_fn=lambda *a, **k: False, store=store)
        self.assertEqual(keyed, [("ghost", 0.0, 210.0)], "the build keys the one dip over the span")

    def test_its_behavior_keys_a_span_on_the_presence_channel(self):
        from pythontk.core_utils.engines.shots.manifest.behaviors import Behaviors

        self.assertEqual(Behaviors.effect_of("ghost"), "ghost")
        keyed = Behaviors.keyed("ghost")
        self.assertEqual(set(keyed["attributes"]["visibility"]), {"in", "out"})
        # A span keeps its own anchors beside an object's fades (never spread to one point).
        self.assertEqual(
            Behaviors.anchor_overrides(["show", "ghost", "hide"]),
            [0.0, None, 1.0],
        )
        self.assertEqual(Behaviors.key_window("ghost", 100, 300), (100.0, 300.0))
        self.assertEqual(Behaviors.label("ghost"), "Ghost")


class TestTheDeclarationIsRestatedAlike(unittest.TestCase):
    """The templates declare the format once; each starter and the authors'
    guide (``docs/reference/formats/build_sheets.md``) restate it, and each is held to it here."""

    GUIDE = os.path.join(_PKG_PARENT, "docs", "reference", "formats", "build_sheets.md")
    CELLS = {
        "Target": "target",
        "With": "with",
        "Clip": "clip",
        "Members": "members",
        "Label": "label",
        "To": "to",
    }
    MOMENTS = {
        "as the step starts": "start",
        "start": "start",
        "the user": "user",
        "as the step ends": "end",
        "end": "end",
        "never": "none",
    }

    @classmethod
    def _guide(cls) -> str:
        with open(cls.GUIDE, encoding="utf-8") as handle:
            return handle.read()

    @classmethod
    def _table(cls, *header: str) -> list:
        """The rows of the guide's table whose header begins with *header*, each its cells (a
        ``\\|`` in a cell is its own ``|``, as the guide's tables write a path)."""
        import re

        rows, inside = [], False
        for line in cls._guide().splitlines():
            line = line.strip()
            if not line.startswith("|"):
                if inside:
                    break
                continue
            cells = [
                cell.strip().replace("\\|", "|")
                for cell in re.split(r"(?<!\\)\|", line[1:-1])
            ]
            if not inside:
                inside = tuple(cells[: len(header)]) == header
            elif not set(line) <= set("|:- "):
                rows.append(cells)
        return rows

    @staticmethod
    def _header(template: str) -> list:
        with open(Mapping.starter_sheet(template), encoding="utf-8") as handle:
            return next(csv.reader(handle))

    def test_each_starter_uses_every_word_its_template_declares_and_reads_clean(self):
        for name in ("interactive", "linear"):
            with self.subTest(name):
                sheet = str(Mapping.starter_sheet(name))
                steps = Mapping.resolve(sheet, name=name)
                # Every word a sheet writes; one its steps make (made) is never written in Action.
                declared = {w for w, d in Mapping.load_mapping(name)["columns"]["actions"].items() if not d.get("made")}
                self.assertEqual(
                    {row.get("word", "") for step in steps for row in step.rows},
                    declared,
                )
                self.assertEqual(
                    _issues(steps) + [i for step in steps for i in step.sheet_issues()],
                    [],
                )
                self.assertEqual(
                    [
                        w
                        for step in steps
                        for row in step.rows
                        for w in row.get("warnings", ())
                    ],
                    [],
                )
                self.assertEqual(
                    Mapping.unmapped_columns(sheet, Mapping.load_mapping(name)), []
                )

    def test_the_guide_names_each_strict_templates_columns_as_its_starter_writes_them(
        self,
    ):
        rows = {
            row[0].strip("`"): row[2]
            for row in self._table("Template", "For", "Columns")
        }
        self.assertEqual(
            [c.strip() for c in rows["linear"].split(",")], self._header("linear")
        )
        added = rows["interactive"].split("plus", 1)[1].replace(" and ", ", ")
        self.assertEqual(
            set(self._header("linear")) | {c.strip() for c in added.split(",")},
            set(self._header("interactive")),
        )
        self.assertEqual(
            [row[0] for row in self._table("Column", "Row", "Holds")],
            self._header("interactive"),
            "the Columns table: every column a sheet in the format has, in the starter's order",
        )

    def test_the_guide_states_each_word_as_its_template_declares_it(self):
        import re

        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        named = re.compile(r"(\*\*)?\b(%s)\b" % "|".join(self.CELLS))
        group, stated = "", {}
        for grp, word, happens, cells, settings in self._table(
            "Group", "Word", "Happens"
        ):
            group = grp or group
            word = word.strip("`")
            found = named.findall(cells)
            stated[word] = {
                "group": None if group == "(none)" else group,
                "when": self.MOMENTS[happens],
                "cells": [self.CELLS[c] for _, c in found],
                "needs": [self.CELLS[c] for bold, c in found if bold],
                "settings": sorted(
                    re.findall(r"`(\w+)`", re.sub(r"\([^)]*\)", "", settings))
                ),
            }
            for name, said in re.findall(r"`(\w+)`\s*\(([^)]*)\)", settings):
                setting = actions[word]["settings"][name]
                if "choices" in setting:
                    self.assertEqual(
                        {c.strip() for c in said.split(",")},
                        set(setting["choices"]),
                        (word, name),
                    )
                self.assertEqual(
                    said == "required", bool(setting.get("required")), (word, name)
                )
        declared = {
            word: {
                "group": ManifestActions.group_of(d),
                "when": d.get("when"),
                "cells": list(d.get("cells") or ()),
                "needs": list(d.get("needs") or ()),
                "settings": sorted(d.get("settings") or {}),
            }
            for word, d in actions.items()
        }
        self.assertEqual(stated, declared)
        linear = re.search(
            r"The Linear template declares the \w+ the Shot Manifest keys[^)]*\)",
            self._guide(),
        ).group(0)
        self.assertEqual(
            set(re.findall(r"`(\w+)`", linear)),
            set(Mapping.load_mapping("linear")["columns"]["actions"]) - {""},
        )

    def test_each_word_falls_in_exactly_one_group_computed_from_its_primitives(self):
        """Revision 4.2 (decided 2026-11-27, two /challenge runs): a word's group is
        computed from where its primitives act, never declared, and every word of every
        template matches exactly one of the four (a row for people, none)."""
        expected = {
            "Placard": ["button", "answer", "picture", "list", "check", "placard"],
            "Interact": ["select", "grab", "return", "use"],
            "Hints": ["highlight", "point", "ghost"],
            "Scene": ["show", "hide", "set", "play", "travel", "voice", "advance"],
        }
        for template in ("interactive", "linear"):
            actions = Mapping.load_mapping(template)["columns"]["actions"]
            self.assertNotIn("family", {k for d in actions.values() for k in d}, "the group is never declared")
            for word, declared in actions.items():
                group = ManifestActions.group_of(declared)
                if word == "":
                    self.assertIsNone(group, word)
                else:
                    self.assertIn(word, expected[group], (template, word, group))
        found = {}
        for word, declared in Mapping.load_mapping("interactive")["columns"]["actions"].items():
            group = ManifestActions.group_of(declared)
            if group:
                found.setdefault(group, set()).add(word)
        self.assertEqual(found, {g: set(w) for g, w in expected.items()})
        self.assertEqual([g for g, _, _ in ManifestActions.GROUPS], list(expected))
        with self.assertRaises(ValueError):
            ManifestActions.group_of({"acts": {"trigger": "start"}})  # acts on nothing it shows or changes: no group
        with self.assertRaises(ValueError):
            ManifestActions.group_of({"acts": {"look": "hologram"}})  # a kind no table knows

    def test_every_block_is_one_mechanism_and_every_child_is_declared_under_it(self):
        """Revision 5 (the user's OK, 2026-11-29): a building block is one mechanism named for what it
        does; a specific behavior is a child, the block with settings, declared in its file. Each
        child sets only what its block takes (a choice among its choices), each name is its
        block's alone, and no child's name, nor any name people use, is accepted as a word."""
        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        self.assertEqual(ManifestActions.validate_actions(actions), [])
        self.assertEqual(set(actions) - {""}, set(ManifestActions.built_in()), "the template takes every word file")
        for word, declared in actions.items():
            for child in ManifestActions.children(declared):
                with self.subTest(word=word, child=child["name"]):
                    self.assertTrue(child.get("settings") or child.get("cells"), "a child is its block with settings")
                    self.assertTrue(set(child.get("settings") or {}) <= set(declared.get("settings") or {}))
                    self.assertTrue(set(child.get("cells") or {}) <= set(declared.get("cells") or ()))
                    named = ManifestActions.word(child["name"])
                    if named not in actions:
                        said = [t for _c, t in _issues(_read("A01,Do,Do it.,,,%s,KEY,,,,,,," % named))]
                        self.assertTrue(any("is no word: it is" in t and word in t for t in said), said)
        hit = ManifestActions.find("press and hold")
        self.assertEqual([(b, c["name"]) for b, c in hit], [("use", "hold")])
        said = [t for _c, t in _issues(_read("A01,Do,Do it.,,,press_and_hold,KEY,,,,,,,"))]
        self.assertTrue(any("write use, and trigger=hold in Settings" in t for t in said), said)

    def test_each_old_name_converts_to_one_block_and_names_read_as_one_thing(self):
        """The migration map is each word file's ``former`` (revision 5): an old name converts to
        one block, none is a word of today, and a name that is one block's former word finds no
        other block."""
        former = ManifestActions.former()
        self.assertEqual(
            {k: v for k, v in former.items() if k != "note"},
            {"arrow": "point", "indicate": "point", "take": "grab", "tick": "check", "pip": "picture",
             "display": "picture", "checklist": "list", "fade_in": "show", "fade_out": "hide", "teleport": "travel"},
        )
        self.assertEqual(former["note"], "", "a note is no word: its text goes in Notes")
        errors = ManifestActions.validate_actions(
            {"point": {"former": ["arrow"]}, "travel": {"former": ["arrow"]}, "show": {"aka": ["point"]}}
        )
        self.assertTrue(any("'arrow' is also 'point'" in e for e in errors), errors)
        self.assertTrue(any("search word 'point' is a word" in e for e in errors), errors)
        self.assertEqual(
            ManifestActions.validate_actions({"use": {"settings": {"trigger": {"choices": ["select"]}},
                                                     "children": [{"name": "x", "title": "X", "settings": {"trigger": "hold"}}]}}),
            ["'use': its child 'x' sets trigger=hold, not one of ['select']"],
        )

    def test_a_chip_says_its_block_and_what_makes_it_that_child(self):
        """Revision 5: a chip is its block and the child it is (``Use hold``), then its label and where it
        goes (``Button 'YES' -> B05``); a row of the block as declared is its block alone."""
        self.assertEqual(ManifestActions.chip("use", settings={"trigger": "hold"}), "Use hold")
        self.assertEqual(ManifestActions.chip("highlight", settings={"mark": "ring"}), "Highlight ring")
        self.assertEqual(ManifestActions.chip("button", cells={"label": "YES", "to": "B05"}), "Button 'YES' \u2192 B05")
        self.assertEqual(ManifestActions.chip("show", settings={"fade": "0.0"}), "Show at once", "a number as written")
        self.assertEqual(ManifestActions.chip("use", settings={"trigger": "hold", "hold": "2"}), "Use timed hold",
                         "the child that says more wins")
        self.assertEqual(ManifestActions.chip("point"), "Point")
        # The take a row plays is said right after its block: which clip a row sets off is never left to a tooltip.
        self.assertEqual(ManifestActions.chip("use", cells={"clip": "A01_1"}), "Use A01_1")
        self.assertEqual(ManifestActions.chip("use", settings={"trigger": "hold"}, cells={"clip": "A07"}), "Use A07 hold")
        self.assertEqual(ManifestActions.chip("play", settings={"after": "B06_1"}, cells={"clip": "B06_2"}), "Play B06_2 after")
        self.assertEqual(ManifestActions.chip("use", cells={"clip": "  "}), "Use", "an empty Clip cell says nothing")
        # A word whose Clip only times its row (it shows during that take) plays nothing: its chip names no take.
        for word in ("show", "highlight", "hide"):
            self.assertEqual(ManifestActions.chip(word, cells={"clip": "A01_1"}), word.title(), word)
        self.assertEqual(ManifestActions.chip("highlight", settings={"mark": "ring"}, cells={"clip": "A01_1"}), "Highlight ring")
        # Several children: each named in the block's order, between commas (a name may be two words).
        self.assertEqual(
            ManifestActions.chip("ghost", settings={"opacity": "0.3", "edge": "0.8", "inside": "off"}),
            "Ghost opacity, framed, shell",
        )
        self.assertEqual(ManifestActions.chip("travel", settings={"when": "end", "ring": "B05_1"}), "Travel after next, ring")
        self.assertEqual(
            ManifestActions.chip("use", settings={"trigger": "hold", "hold": "2", "release": "rewind"}),
            "Use timed hold, rewinds",
            "the child another says more of drops out first",
        )
        self.assertEqual(
            ManifestActions.chip("highlight", settings={"mark": "ring", "style": "steady"}, cells={"to": "B05"}),
            "Highlight ring, steady → B05",
        )
        self.assertEqual([n for n, _c in ManifestActions.find("even")], ["ghost"], "a child's former name still finds it")
        self.assertTrue(ManifestActions.ready_made({"settings": {"fade": "0"}}))
        self.assertFalse(ManifestActions.ready_made({"cells": {"to": ""}}), "a step to go to is the row's")

    def test_a_near_use_names_the_part_it_brings_in_with(self):
        """Revision 4.2: a variant may need a cell its word does not (``needs_if``): a
        ``use trigger=near`` brings its With to its Target (the slot), so it names it."""
        said = [text for _cell, text in _issues(_read("A01,Fit,Fit it.,,,use,SLOT,,A01,,,,trigger=near,"))]
        self.assertTrue(any("trigger=near needs its With" in t for t in said), said)
        said = [text for _cell, text in _issues(_read("A01,Fit,Fit it.,,,use,SLOT,PART,A01,,,,trigger=near,"))]
        self.assertFalse(any("needs its With" in t for t in said), said)
        said = [text for _cell, text in _issues(_read("A01,Turn,Turn it.,,,use,BOLT,,A01,,,,,"))]
        self.assertFalse(any("needs its With" in t for t in said), "a select needs no tool")

    def test_an_old_word_is_migrated_once_and_a_sheet_that_still_writes_it_is_told_its_fix(self):
        """One name per block: its forms named for what the block does (``arrow`` and
        ``indicate`` are ``point``, ``display`` and the older ``pip`` are ``picture``, a fade is
        ``show`` or ``hide``, ``take`` is ``grab``, ``tick`` is ``check``), and a ``note`` row is a
        comment that goes in Notes. The migration map is each word file's ``former``, read by the
        converter, never as a synonym a sheet may write."""
        rows = [
            {"Step": "A01", "Action": "", "Notes": ""},
            {"Step": "", "Action": "note", "Target": "", "Notes": "The unit faces the user"},
            {"Step": "", "Action": "arrow", "Target": "KEY", "Notes": ""},
            {"Step": "", "Action": "pip", "Target": "LAMP", "Notes": "old sentence"},
            {"Step": "", "Action": "note", "Target": "", "Notes": "After the lamp"},
            {"Step": "", "Action": "fade_out", "Target": "LID", "Notes": ""},
            {"Step": "B01", "Action": "", "Notes": ""},
        ]
        out = ManifestActions.migrate(rows)
        self.assertEqual(
            [(r["Step"], r["Action"], r.get("Target", ""), r["Notes"]) for r in out],
            [("A01", "", "", ""), ("", "point", "KEY", "The unit faces the user"),
             ("", "picture", "LAMP", "old sentence; After the lamp"), ("", "hide", "LID", ""), ("B01", "", "", "")],
            "a note before the step's first action joins it; one after an action joins that one",
        )
        self.assertEqual(rows[2]["Action"], "arrow", "the input is left as it was")
        for word in ("point", "grab", "check"):
            self.assertNotIn(word, ManifestActions.former(), "a word of today is no former name")
        said = [text for _cell, text in _issues(_read("A01,Open,Open it.,,,arrow,KEY,,,,,,,"))]
        self.assertTrue(any("'arrow' is now 'point'" in t for t in said), said)
        said = [text for _cell, text in _issues(_read("A01,Open,Open it.,,,tick,,,,,Open it,,,"))]
        self.assertTrue(any("'tick' is now 'check'" in t for t in said), said)

    def test_notes_are_carried_for_people_and_an_edit_changes_them(self):
        """Revision 4.2: a comment is the Notes column, never a word and never read; both
        manifests show it (a step's own and its rows' that name no object; an object's
        rows'), and a Local Edit changes it, the sheet's own kept beside."""
        from pythontk import ManifestEdits

        steps = _read(
            "A01,Open,Open it.,,,,,,,,,,,The unit faces the user.",
            ",,,,,highlight,DOOR,,,,,,,The old sentence",
            ",,,,,button,,,,,Next,next,,Goes on",
        )
        self.assertEqual(steps[0].notes, "The unit faces the user.; Goes on")
        self.assertEqual([(o.name, o.notes) for o in steps[0].objects], [("DOOR", "The old sentence")])
        self.assertEqual(_issues(steps), [], "a step row's Notes are never read as a row")
        edits = ManifestEdits()
        edits.set_step("A01", "notes", "Mine", sheet=steps[0].notes)
        edits.set_object("A01", "DOOR", "notes", "The door, mine", sheet="The old sentence")
        edited = edits.apply(steps)
        self.assertEqual((edited[0].notes, edited[0].sheet["notes"]), ("Mine", "The unit faces the user.; Goes on"))
        self.assertEqual((edited[0].objects[0].notes, edited[0].objects[0].sheet["notes"]), ("The door, mine", "The old sentence"))

    def test_a_steps_description_is_its_own_column_and_notes_stay_notes(self):
        """A step row's Description is the step's description (the shot's, for people); its Notes
        are production notes; neither is read as a row. A step that writes no Description says its
        rows back; the old sheets' Step Contents heads the same column."""
        for head in ("Description", "Step Contents"):
            fd, path = tempfile.mkstemp(suffix=".csv")
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["Step", "Step Name", head, "Action", "Target", "Settings", "Notes"])
                writer.writerow(["A01", "Open", "The user opens the red door.", "", "", "", "Model the hinge"])
                writer.writerow(["", "", "", "highlight", "DOOR", "", "Ring it"])
                writer.writerow(["B01", "Close", "", "", "", "", ""])
                writer.writerow(["", "", "", "highlight", "LID", "", ""])
            try:
                steps = Mapping.resolve(path, name="interactive")
            finally:
                os.remove(path)
            self.assertEqual(
                [(s.step_id, s.description, s.notes) for s in steps],
                [("A01", "The user opens the red door.", "Model the hinge"), ("B01", "LID is highlighted", "")],
                head,
            )
            self.assertEqual([(o.name, o.notes) for o in steps[0].objects], [("DOOR", "Ring it")], head)
            self.assertEqual(_issues(steps), [], head)

    def test_every_built_in_template_reads_notes_apart_from_the_description(self):
        """The user (2026-12-01): the default mappings support the final design: a sheet of sentences under the tolerant
        template keeps its Notes for people, never in its description or its prose read for behaviors."""
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["Step", "Step Name", "Step Contents", "Asset Names", "Notes"])
            writer.writerow(["A01", "Open", "Open the door", "DOOR", "Film the hinge"])
            writer.writerow(["", "", "Highlight the lid", "LID", "Gold"])
        try:
            steps = Mapping.resolve(path, name="default")
        finally:
            os.remove(path)
        self.assertEqual((steps[0].notes, steps[0].pass_through["step_name"]), ("Film the hinge; Gold", "Open"))
        self.assertNotIn("Film", steps[0].description)
        for name in ("default", "interactive", "linear"):
            columns = Mapping.load_mapping(name)["columns"]
            self.assertEqual(columns["notes"], ["Notes"], name)
            self.assertNotIn("Notes", columns["description"], name)
            self.assertEqual(columns["metadata_pass"]["step_name"], ["Step Name"], name)

    def test_a_menu_lists_its_words_in_the_groups_in_their_order(self):
        """Both manifests list words a section a group, in one order; a behavior no sheet
        writes (the Shot Manifest's audio ``set_clip``) comes last, in none."""
        self.assertEqual(
            ManifestActions.in_groups(["hide", "highlight", "set_clip", "ghost", "button", "use"]),
            [("Placard", ["button"]), ("Interact", ["use"]), ("Hints", ["highlight", "ghost"]),
             ("Scene", ["hide"]), (None, ["set_clip"])],
        )
        self.assertEqual(ManifestActions.group_named("picture"), "Placard")
        self.assertIsNone(ManifestActions.group_named("arrow"), "an old name has no file: no group")

    def test_the_guide_files_each_setting_under_its_one_part(self):
        import re

        filed = {}
        for part, said in self._table("Part", "Its settings"):
            for name in re.findall(r"`(\w+)`", re.sub(r"\([^)]*\)", "", said)):
                filed[name] = part.lower()
        declared = {
            name: setting["primitive"]
            for name, setting in Mapping.load_mapping("interactive")["columns"]["settings"].items()
        }
        self.assertEqual(
            filed,
            declared,
            "each declared setting under the part its template declares, and no other",
        )


class TestRowsReadByCells(unittest.TestCase):
    def test_a_row_is_read_by_its_cells_and_never_by_its_notes(self):
        steps = _read(
            "A01,Open,Open it.,,,use,DOOR,KEY,A01,,,,,The door fades in and is highlighted",
        )
        row = steps[0].rows[0]
        self.assertEqual(
            (row["word"], row["assets"], row["with"], row["clip"]),
            ("use", ["DOOR"], ["KEY"], "A01"),
        )
        self.assertTrue(row["take"])
        self.assertEqual(row["issues"], [])
        # The notes name a fade and a highlight: neither is read.
        self.assertEqual(
            [(o.name, o.behaviors) for o in steps[0].objects],
            [("DOOR", []), ("KEY", [])],
        )
        self.assertEqual(
            steps[0].description, "Selecting DOOR with KEY in hand plays A01"
        )

    def test_each_issue_names_its_cell_and_its_fix(self):
        steps = _read(
            "A01,Open,Open it.,,,hilight,DOOR,,,,,,,",
            ",,,,,use,DOOR,,,,,B09,trigger=slow; speed=2,",
            ",,,,,button,DOOR,,,,Next,B09,,",
            ",,,,,,DOOR,,,,Next,,,",
            ",,,,,set,LAMP,,,,,,,",
        )
        found = {(header, text.split(":")[0]) for header, text in _issues(steps)}
        self.assertIn(("Action", "'hilight' is no action of this template"), found)
        self.assertIn(("Clip", "use needs its Clip"), found)
        self.assertIn(("To", "use takes no To"), found)
        self.assertIn(("Settings", "'slow' is no trigger"), found)
        self.assertIn(("Settings", "use has no setting 'speed'"), found)
        self.assertIn(("Target", "button takes no Target"), found)
        self.assertIn(("To", "the sheet has no step B09"), found)
        self.assertIn(
            ("Action", "the row fills Target and Label and names no action"), found
        )
        self.assertIn(("Settings", "set needs its state"), found)

    def test_a_settings_value_is_held_to_its_type(self):
        steps = _read(
            "A01,Open,Open it.,,,use,DOOR,,A01,,,,hold=long,",
            ",,,,,highlight,DOOR,,,,,,color=bluish,",
            ",,,,,hide,DOOR,,,,,,fade=-1,",
            ",,,,,picture,DOOR,,,,,,until=Z99,",
            ",,,,,picture,LID,,,,,,until=step,",
            ",,,,,highlight,LID,,,,,,color=#3399FF; style=steady,",
        )
        texts = [text for _, text in _issues(steps)]
        self.assertEqual(len(texts), 4)
        self.assertTrue(any("takes a number" in t for t in texts))
        self.assertTrue(any("#RRGGBB" in t for t in texts))
        self.assertTrue(any("is at least 0" in t for t in texts))
        self.assertTrue(any("the sheet has no step Z99" in t for t in texts))

    def test_a_count_is_a_whole_number(self):
        """``pulses`` is an integer setting: a reader that parses it as one drops a 2.5
        passed as a number, the sheet's check none the wiser."""
        steps = _read(
            "A01,Open,Open it.,,,highlight,DOOR,,,,,,pulses=2.5,",
            ",,,,,highlight,LID,,,,,,pulses=-2,",
            ",,,,,highlight,KEY,,,,,,pulses=3,",
            ",,,,,highlight,BOLT,,,,,,pulses=-1,",
            ",,,,,highlight,PIN,,,,,,pulses=+2,",
        )
        texts = [text for _, text in _issues(steps)]
        self.assertEqual(len(texts), 2, texts)
        self.assertTrue(any("pulses takes a whole number, not '2.5'" in t for t in texts), texts)
        self.assertTrue(any("pulses is at least -1, not -2" in t for t in texts), texts)

    def test_a_choice_goes_to_a_step_the_sheet_has_or_a_destination(self):
        steps = _read(
            "B03,Ask,Did it light?,,,button,,,,,YES,B04,,",
            ",,,,,button,,,,,NO,B03.5,,",
            ",,,,,button,,,,,Skip,Next,,",
            "B03.5,Wrong,Try again.,,,button,,,,,Try Again,retry,,",
            "B04,Done,Well done.,,,button,,,,,Exit,exit,,",
        )
        self.assertEqual(
            _issues(steps), [("To", "'Next' is written in lower case: write next")]
        )
        self.assertEqual(
            steps[0].description.split("; ")[1], "Selecting 'NO' goes to step B03.5"
        )
        self.assertEqual(steps[2].description, "Selecting 'Exit' ends the task")

    def test_a_take_is_one_rows_and_an_effect_names_a_take_its_step_plays(self):
        steps = _read(
            "A01,Unlock,Unlock both.,,,use,LATCH_UPPER,KEY,A01_1,,,,,",
            ",,,,,use,LATCH_LOWER,KEY,A01_1,,,,,",
            ",,,,,hide,BOLT,,A01_9,,,,,",
            ",,,,,play,,,B07,LID,,,after=A01_7,",
        )
        texts = [text.split(":")[0] for _, text in _issues(steps)]
        self.assertIn("the take A01_1 is played by an earlier row of the step", texts)
        self.assertIn("no row of the step plays a take A01_9", texts)
        self.assertIn(
            "after names the take A01_7, which no other row of the step plays", texts
        )
        warnings = [w for row in steps[0].rows for w in row["warnings"]]
        self.assertEqual(
            len(warnings), 1
        )  # B07 is not named for A01: said, not refused (another tool's take)
        self.assertIn("not named for its step", warnings[0][1])

    def test_a_take_is_named_for_its_step_by_its_id_alone_or_its_id_and_a_number(self):
        """Bug: the warning held a take only to starting with its step's ID,
        so ``A01B`` -- the step the format adds after A01 -- passed as A01's
        own, though the message says A01 or A01_<n>.
        Fixed: 2026-11-26"""
        steps = _read(
            "A01,Open,Open it.,,,use,DOOR,,A01,,,,,",
            ",,,,,use,LID,,A01_2,,,,,",
            ",,,,,use,LATCH,,A01B,,,,,",
            ",,,,,use,BOLT,,A01_X,,,,,",
        )
        warned = [w[1].split(":")[0] for row in steps[0].rows for w in row["warnings"]]
        self.assertEqual(
            warned,
            [
                "the take A01B is not named for its step",
                "the take A01_X is not named for its step",
            ],
        )

    def test_the_audio_column_is_the_clip_file_never_the_narration(self):
        """Bug: both strict templates listed Audio among the narration's
        headers as well as the clip file's, so a sheet with no Voice column
        read ``Audio=a01_open.wav`` as the step's voice line too (narration
        would speak the file's name).
        Fixed: 2026-11-26"""
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(
                "Step,Step Name,Audio,Action,Target\nA01,Open,a01_open.wav,,\n,,,highlight,LID\n"
            )
        try:
            for template in ("interactive", "linear"):
                with self.subTest(template):
                    (step,) = Mapping.resolve(path, name=template)
                    self.assertEqual(
                        (step.audio, step.pass_through.get("audio_file")),
                        ("", "a01_open.wav"),
                    )
        finally:
            os.remove(path)

    def test_a_steps_row_is_the_step_alone(self):
        steps = _read(
            "B03,Ask,Did it light?,,,,,,,,,,,",
            ",,,,,button,,,,,YES,B04,,",
            ",,,,,button,,,,,NO,B03A,,",
            "B03A,Wrong,Try again.,,,,,,,,,B03,,",
            "B04,Done,Well done.,,,,,,,,,exit,dwell=3,",
            "B05,Late,One more.,,,highlight,DOOR,,,,,Z99,,",
            as_written=True,
        )
        by_id = {s.step_id: s for s in steps}
        # A step added later is spelled as every tool spells it, and goes back by itself, with no button.
        self.assertEqual(
            (by_id["B03A"].to, by_id["B03A"].rows, by_id["B03A"].issues),
            ("B03", [], []),
        )
        self.assertEqual(by_id["B03"].to, "")
        self.assertEqual(by_id["B04"].to, "exit")
        self.assertEqual(
            [text for _, text in by_id["B04"].issues],
            ["a step has no setting 'dwell': clear it (it has none)"],
        )
        # An action on a step's own row is read, and said to belong on the row below.
        row = by_id["B05"].rows[0]
        self.assertEqual(row["word"], "highlight")
        self.assertIn(
            (
                "Action",
                "a step's row holds no action: write this one on the row below it",
            ),
            row["issues"],
        )

    def test_a_step_going_to_no_step_and_a_teleport_naming_nothing_are_said(self):
        steps = _read(
            "A01,Go,Step up.,,,,,,,,,Z99,,",
            ",,,,,travel,,,,,,,,",
            ",,,,,travel,,,,,,,where=VIEW_FRONT,",
            as_written=True,
        )
        self.assertEqual([header for header, _ in steps[0].issues], ["To"])
        self.assertEqual(
            [i for row in steps[0].rows for i in row["issues"]],
            [("Target", "travel needs its Target or its where: fill one of them")],
        )

    def test_where_names_the_object_a_placing_row_happens_at_and_with_is_the_tool_alone(
        self,
    ):
        # 2026-11-25, the maintainer: "the same field acting differently by object type is probably bad design".
        # Target is what a row is about for every word; `where` is the object where it happens; With, the tool.
        steps = _read(
            "A01,Go,Step up.,,,,,,,,,,,",
            ",,,,,travel,CABINET,,,,,,where=VIEW_FRONT,",
            ",,,,,point,KEY,,,,,,where=KEY_ARROW,",
            ",,,,,travel,CABINET,VIEW_BACK,,,,,,",
            ",,,,,picture,LAMP,,,,,,where=two words,",
            as_written=True,
        )
        issues = [row["issues"] for row in steps[0].rows]
        self.assertEqual(
            issues[0] + issues[1], [], "Target and where, each its own meaning"
        )
        self.assertEqual(
            issues[2],
            [("With", "travel takes no With: clear it")],
            "With is no place",
        )
        self.assertEqual(
            issues[3],
            [
                (
                    "Settings",
                    "where names one object, as the scene spells it, not 'two words': "
                    "write its name alone, or the end of its path that tells it apart "
                    "where two share it",
                )
            ],
        )
        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        self.assertEqual(
            {w: d.get("places") for w, d in actions.items() if d.get("places")},
            {"travel": "stand", "point": "point", "picture": "view"},
        )

    def test_every_issue_ends_in_its_fix_after_its_one_last_colon(self):
        """A reader splits an issue into its reason and its fix at the last colon. Messages with none
        gave an empty fix, and "(it has: a, b)" was cut in two there. Added: 2026-11-25"""
        steps = _read(
            "A01,Open,Open it.,,,hilight,DOOR,,,,,,,",
            ",,,,,use,,,,,,,trigger=slow; speed=2,",
            ",,,,,button,,,,,,,,",
            ",,,,,play,,,,,,,after=A01_7,",
            ",,,,,highlight,DOOR,,,,Look,,color=red; fade,",
            ",,,,,hide,DOOR,,,,,,fade=fast,",
            ",,,,,show,DOOR,,,,,,fade=-2,",
            ",,,,,picture,DOOR,,,,,,until=Z99; where=two words,",
            ",,,,,travel,,,,,,,,",
            ",,,,,set,LAMP,,,,,,,",
            ",,,,,button,,,,,Go,Next,,",
            "A02,Close,Close it.,,,,,,,,,Z98,dwell=3,",
            as_written=True,
        )
        found = _issues(steps) + [i for step in steps for i in step.issues]
        self.assertGreater(len(found), 15)
        for header, text in found:
            reason, colon, fix = text.rpartition(": ")
            self.assertTrue(colon and fix.strip(), "no fix: %s" % text)
            self.assertEqual(
                reason.count("("), reason.count(")"), "cut inside a bracket: %s" % text
            )
        texts = [text for _, text in found]
        self.assertIn(
            "use needs its Target: write the part it is about, by its scene name", texts
        )
        self.assertIn(
            "use has no setting 'speed': clear it, or write one of after, hold, release, trigger", texts
        )

    def test_two_settings_split_by_a_comma_are_said_as_that(self):
        """``trigger=hold, hold=2`` read as one value and said "'hold, hold=2' is no trigger". Added: 2026-11-25"""
        steps = _read('A01,Open,Open it.,,,use,DOOR,,A01,,,,"trigger=hold, hold=2",')
        self.assertEqual(
            _issues(steps),
            [
                (
                    "Settings",
                    "'trigger=hold, hold=2' holds two settings: write a ; between "
                    "them, not a comma",
                )
            ],
        )
        # A reply is free text: a comma and an equals sign in it are its own.
        steps = _read(
            'Q01,Ask,Which?,,,button,,,,,Two,retry,"reply=No, 2+2=4",',
            ",,,,,button,,,,,Four,next,,",
        )
        self.assertEqual(_issues(steps), [])

    def test_two_rows_of_a_word_share_no_cell_the_word_declares_distinct(self):
        """Two YES buttons going to different steps, and two answers taking any other value, read
        with no issue: which one a press chose was undefined. Added: 2026-11-25"""
        steps = _read(
            "B03,Ask,Did it light?,,,button,,,,,YES,B04,,",
            ",,,,,button,,,,,yes,B03,,",
            ",,,,,answer,,,,,*,B04,,",
            ",,,,,answer,,,,,*,B03,,",
            ",,,,,answer,,,,,11,B04,,",
            "B04,Done,Well done.,,,button,,,,,Exit,exit,,",
        )
        self.assertEqual(
            _issues(steps),
            [
                (
                    "Label",
                    "another button row of the step has the Label 'yes': give each its own",
                ),
                (
                    "Label",
                    "another answer row of the step has the Label '*': give each its own",
                ),
            ],
        )

    def test_a_steps_own_rows_are_made_from_its_cells_and_its_rows(self):
        """The maintainer (2026-11-30, revision 7): "no behind the scenes magic that can't be
        adjusted". A step's page, narration and going on were built with no row behind them, so
        nothing on its line could be clicked or set. The reader makes them rows of their own:
        ``placard`` where the step's Placard cell is filled, a row of it is triggered from the
        placard (a button, an answer) or a list is up over it; ``voice`` where its Voice or
        Audio cell is filled; ``advance`` where no row of it is triggered from the placard.
        Added: 2026-11-30"""
        steps = _read(
            "S01,Intro,Welcome.,Read this,,button,,,,,Begin,next,,",
            "S02,Look,Look at the lamp.,,,highlight,LAMP,,,,,,,",
            'S03,List,Check both.,,,list,,,,,"Lamp\nDoor",,,',
            "S04,Lamp,The lamp.,,,check,,,,,Lamp,,,",
            "S05,Door,,,,check,,,,,Door,,,",
            "S06,After,Done.,,,highlight,LAMP,,,,,,,",
        )
        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        made = ManifestActions.step_rows(steps, actions)
        self.assertEqual(
            {sid: [(r["word"], r.get("placard", "")) for r in rows] for sid, rows in made.items()},
            {
                "S01": [("placard", "Read this"), ("voice", "")],
                "S02": [("voice", ""), ("advance", "")],
                "S03": [("placard", ""), ("voice", ""), ("advance", "")],
                "S04": [("placard", ""), ("voice", ""), ("advance", "")],
                "S05": [("placard", ""), ("advance", "")],
                "S06": [("voice", ""), ("advance", "")],
            },
            "a list is up over S03 through S05, the step of its last check; S05 has no Voice",
        )
        every = ManifestActions.step_rows(steps, actions, every_page=True)
        self.assertTrue(all(rows[0]["word"] == "placard" for rows in every.values()), "a page on every step, where the course asks")
        self.assertEqual(ManifestActions.chip("advance", actions["advance"], {}, {"to": "B05"}), "Advance → B05")

        written = _read("S01,Intro,Welcome.,,,placard,,,,,Read this,,,")
        self.assertEqual(
            _issues(written),
            [
                (
                    "Action",
                    "'placard' is made from its step, never written in Action: write its words in the step's Placard cell",
                )
            ],
        )

    def test_a_clash_is_found_whatever_the_order_of_a_steps_rows(self):
        """The release review (2026-12-01): a row naming two objects registered only those up to
        its first clash, so a later row's clash on its second object read clean. Added: 2026-12-01"""
        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        for order in (["DOOR"], ["DOOR", "LID"], ["LID"]), (["LID"], ["DOOR", "LID"], ["DOOR"]):
            rows = [{"word": "highlight", "assets": list(a), "settings": {}} for a in order]  # a row naming two (its Members)
            flagged = [i for i, _issue, _warn in ManifestActions.check_step(rows, actions, {}, "C01", ["C01"])]
            self.assertEqual(flagged, [1, 2], order)

    def test_a_row_is_its_object_its_block_and_its_blocks_key_and_no_two_share_one(self):
        """The maintainer (2026-11-30), on a Fable run's proposal: "Adopt it". A row is told from
        its step's others by its object, its block and the values of what its block declares
        ``distinct``; a block that declares nothing is one to an object in a step. Two arrows at one
        part from two sides (each its own ``where``) and one handle used twice in turn (``after``)
        read clean; two highlights of one door, two arrows at one spot and two uses of one handle
        at once did read with nothing said. Added: 2026-11-30"""
        steps = _read(
            "B02,Pump,Pump the handle.,,,use,HANDLE,,B02_1,,,,,",
            ",,,,,use,HANDLE,,B02_2,,,,after=B02_1,",
            ",,,,,point,VALVE,,,,,,where=VALVE_BACK,",
            ",,,,,point,VALVE,,,,,,where=VALVE_FRONT,",
            ",,,,,highlight,DOOR,,,,,,,",
            ",,,,,highlight,DOOR,,,,,,mark=ring,",
            ",,,,,highlight,LID,,,,,,,",
            ",,,,,point,LAMP,,,,,,where=LAMP_TIP,",
            ",,,,,point,LAMP,,,,,,where=lamp_tip,",
            "B03,Twice,Use it.,,,use,LEVER,,B03_1,,,,,",
            ",,,,,use,LEVER,,B03_2,,,,,",
            ",,,,,list,,,,,,,,",
            ",,,,,list,,,,,,,,",
        )
        self.assertEqual(
            _issues(steps),
            [
                (
                    "Action",
                    "DOOR has an earlier highlight row in this step, and a highlight is one to an "
                    "object in a step: keep one row and write its settings there, or move this one "
                    "to a later step",
                ),
                (
                    "Settings",
                    "another point row of the step at LAMP has the same Where 'lamp_tip': give "
                    "this one its own (where=<name>)",
                ),
                (
                    "Settings",
                    "another use row of the step at LEVER has no After either: give this one its "
                    "own (after=<take>)",
                ),
                (
                    "Action",
                    "the step has an earlier list row, and a list is one to a step: keep one row "
                    "and write its settings there, or move this one to a later step",
                ),
            ],
        )
        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        self.assertEqual(
            {w: d["distinct"] for w, d in actions.items() if d.get("distinct")},
            {
                "answer": ["label"],
                "button": ["label"],
                "check": ["label"],
                "picture": ["where", "image", "video"],
                "play": ["clip"],
                "point": ["where"],
                "travel": ["where"],
                "use": ["after"],
            },
        )

    def test_a_chip_says_its_rows_key(self):
        """A chip tells two rows of one block on a line apart by their key: ``Point VALVE_BACK``,
        ``Use B02_2 after B02_1``. Added: 2026-11-30"""
        self.assertEqual(
            ManifestActions.chip("point", settings={"where": "VALVE_BACK"}, cells={}),
            "Point VALVE_BACK",
        )
        self.assertEqual(
            ManifestActions.chip("use", settings={"after": "B02_1"}, cells={"clip": "B02_2"}),
            "Use B02_2 after B02_1",
        )
        self.assertEqual(
            ManifestActions.chip("play", settings={"after": "S01_1"}, cells={"clip": "S01_2"}),
            "Play S01_2 after",
            "play's key is its take, said already; its after stays a child",
        )
        self.assertEqual(ManifestActions.chip("point", settings={}, cells={}), "Point")

    def test_a_span_that_names_a_step_the_sheet_is_past_is_a_warning(self):
        """``until=A01`` on a row of B03 read with nothing said: the picture then never left. Added: 2026-11-25"""
        steps = _read(
            "A01,Open,Open it.,,,picture,DOOR,,,,,,until=A02,",
            "A02,Look,Look at it.,,,picture,DOOR,,,,,,until=A01,",
            ",,,,,picture,LID,,,,,,until=A02,",
            ",,,,,picture,LAMP,,,,,,until=step,",
        )
        self.assertEqual(_issues(steps), [])
        warned = [
            (row["assets"], text)
            for step in steps
            for row in step.rows
            for _, text in row["warnings"]
        ]
        self.assertEqual([names for names, _ in warned], [["DOOR"], ["LID"]])
        self.assertIn(
            "so what the row shows stays: name a later step, or step", warned[0][1]
        )

    def test_a_span_left_empty_is_its_words_default_and_done_ends_only_what_another_word_completes(self):
        """Revision 4.2 (2026-11-27): a display lasts its step, a checklist until it is done (through the step of its
        last ``check``), declared in their word files; ``until=done`` on a word nothing completes never ends."""
        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        self.assertEqual(
            (actions["picture"]["settings"]["until"]["default"], actions["list"]["settings"]["until"]["default"],
             actions["list"]["done_by"]),
            (ManifestActions.SPAN_STEP, ManifestActions.SPAN_DONE, "check"),
        )
        steps = _read(
            "A01,List,Do it.,,,list,,,,,Open it,,until=done,",
            ",,,,,picture,DOOR,,,,,,until=done,",
            "A02,One,Open it.,,,check,,,,,Open it,,,",
        )
        said = [text for step in steps for row in step.rows for _, text in row["issues"]]
        self.assertEqual(said, ["nothing completes a picture row, so until=done never ends: write a step's ID, or step"])

    def test_a_look_that_names_no_take_is_its_steps_and_only_a_sheet_played_through_keys_it(
        self,
    ):
        """A task built from the Interactive starter with its looks keyed: the new filter the user
        is asked to take stayed hidden, its fade-in keyed into a take that plays only once they
        bring it to its slot. A look with no Clip happens at its step's moment, which in an
        interactive sheet is the task's to run; one that names its take rides it. Added: 2026-11-25"""
        rows = (
            "B02,Fit,Fit the new filter.,,,show,NEW_FILTER,,,,,,,",
            ",,,,,use,SLOT,NEW_FILTER,B02,,,,,",
            ",,,,,hide,OLD_FILTER,,B02,,,,,",
            ",,,,,highlight,SLOT,,,,,,,",
        )
        held = {o.name: o.behaviors for o in _read(*rows)[0].objects}
        self.assertEqual(
            held,
            {"NEW_FILTER": [], "SLOT": [], "OLD_FILTER": ["hide"]},
            "interactive: the look that names its take is keyed; the step's own are members, nothing keyed",
        )
        linear = _read(
            "B02,Fit,Fit the new filter.,,,show,NEW_FILTER,,,,,,,",
            ",,,,,highlight,SLOT,,,,,,,",
            template="linear",
        )
        self.assertEqual(
            {o.name: o.behaviors for o in linear[0].objects},
            {"NEW_FILTER": ["show"], "SLOT": ["highlight"]},
            "linear: the step is its shot, played through",
        )
        self.assertEqual(
            (
                Mapping.load_mapping("interactive")["columns"]["step_looks"],
                Mapping.load_mapping("linear")["columns"].get("step_looks", "key"),
            ),
            ("leave", "key"),
        )

    def test_a_look_of_its_own_leaves_the_row_to_the_tool_that_runs_the_steps(self):
        """Bug: the Shot Manifest keyed ``fade_in | DOOR | fade=2`` with the scene's recipe fade
        and a highlight's ``color`` and ``style`` with the recipe's pulse, silent of the row's own:
        the delivery carried a look the sheet did not ask for, and the tool that runs the steps,
        seeing it built, left it so.
        Fixed: 2026-11-27 (a row naming a look of its own is listed, not keyed, here)."""
        rows = (
            "B02,Fit,Fit the new filter.,,,show,NEW_FILTER,,B02,,,,fade=2,",
            ",,,,,hide,OLD_FILTER,,B02,,,,,",
            ",,,,,highlight,SLOT,,B02,,,,color=#FF0000; style=steady,",
            ",,,,,highlight,LID,,B02,,,,style=pulse,",  # its word's default (2026-11-28: every highlight pulses, as the recipe's does)
        )
        steps = _read(*rows)
        self.assertEqual(
            {o.name: o.behaviors for o in steps[0].objects},
            {"NEW_FILTER": [], "OLD_FILTER": ["hide"], "SLOT": [], "LID": ["highlight"]},
            "interactive: listed, so the take's shot holds them; keyed only as the recipe has the look",
        )
        self.assertEqual([(row["looks"], row["left"]) for row in steps[0].rows],
                         [(["fade"], True), ([], False), (["color", "style"], True), ([], False)],
                         "a setting written at its word's default is no look of its own")

        linear = _read(*(row.replace(",B02,", ",,") for row in rows), template="linear")
        self.assertEqual(
            {o.name: o.behaviors for o in linear[0].objects},
            {"NEW_FILTER": ["show"], "OLD_FILTER": ["hide"], "SLOT": ["highlight"], "LID": ["highlight"]},
            "linear: no tool runs the steps after this one, so it keys every look, as the recipe has it",
        )
        self.assertEqual([(row["looks"], row["left"]) for row in linear[0].rows],
                         [(["fade"], False), ([], False), (["color", "style"], False), ([], False)],
                         "what it does not key is named, for the panel to say")

    def test_every_setting_a_keyed_word_declares_is_keyed_here_or_leaves_its_row(self):
        """The Shot Manifest's twin of the spec test a reader that runs the steps keeps: a keyed word's setting the Shot
        Manifest does not key (none, today: its looks are the scene's recipe) never goes
        silent -- a row giving it is left whole to the tool that runs the steps.  A setting a
        keyed word gains lands here."""
        from pythontk.core_utils.engines.shots.manifest.behaviors import Behaviors

        actions = Mapping.load_mapping("interactive")["columns"]["actions"]
        keyed = [w for w in actions if w in set(Behaviors.list_behaviors())]
        self.assertTrue(keyed, "the template has words this host keys")
        for word in keyed:
            for name, setting in (actions[word].get("settings") or {}).items():
                kind = (setting or {}).get("type")
                value = "7" if kind in ("number", "integer") else "#123456" if kind == "color" else "x7"
                with self.subTest(word=word, setting=name):
                    steps = _read(f"B02,Fit,Fit.,,,{word},PART,,B02,,,,{name}={value},")
                    self.assertEqual((steps[0].rows[0]["looks"], steps[0].rows[0]["left"]), ([name], True))
                    self.assertEqual([o.behaviors for o in steps[0].objects], [[]])

    def test_a_row_with_no_action_is_read_as_before(self):
        # The cell format is per row: a sheet's older rows keep their sentence's behaviors.
        steps = _read("A01,Open,Open it.,,,,DOOR,,,,,,,The door fades in")
        self.assertNotIn("cells", steps[0].rows[0])
        self.assertEqual(
            [(o.name, o.behaviors) for o in steps[0].objects], [("DOOR", ["show"])]
        )


class TestRowsNoStepReads(unittest.TestCase):
    """A row the reader cannot give to a step is said, with the sheet's own row number, never dropped."""

    def test_a_second_step_of_one_id_is_said_at_the_first(self):
        """The second step and its rows were dropped with a log line alone, and the check passed. Added: 2026-11-25"""
        steps = _read(
            "A01,Open,Open it.,,,,,,,,,,,",
            ",,,,,highlight,DOOR,,,,,,,",
            "A01,Close,Close it.,,,,,,,,,,,",
            ",,,,,highlight,LID,,,,,,,",
            "A02,Done,Done.,,,,,,,,,,,",
            as_written=True,
        )
        self.assertEqual([s.step_id for s in steps], ["A01", "A02"])
        self.assertEqual(
            steps[0].issues,
            [
                (
                    "Step",
                    "sheet row 4 is step A01 too, so it and the rows under it are not "
                    "read: give that step its own ID",
                )
            ],
        )
        self.assertEqual(
            [row["assets"] for row in steps[0].rows],
            [["DOOR"]],
            "the second step's rows are not the first's",
        )

    def test_a_step_cell_that_is_no_step_and_no_section_is_said_and_its_rows_join_no_step(
        self,
    ):
        """``a02`` (lower case), ``A 02`` and ``Section C - Close`` read as rows of the step above: their
        actions were built into it and nothing was said. Added: 2026-11-25"""
        for written in ("a02", "A 02", "A-02", "Section C - Close"):
            steps = _read(
                "A01,Open,Open it.,,,,,,,,,,,",
                ",,,,,highlight,DOOR,,,,,,,",
                "%s,Close,Close it.,,,,,,,,,,," % written,
                ",,,,,highlight,LID,,,,,,,",
                "A03,Done,Done.,,,,,,,,,,,",
                as_written=True,
            )
            self.assertEqual([s.step_id for s in steps], ["A01", "A03"], written)
            self.assertEqual(
                [row["assets"] for row in steps[0].rows], [["DOOR"]], written
            )
            self.assertEqual(
                steps[0].issues,
                [
                    (
                        "Step",
                        "sheet row 4: '%s' is no step ID and no section, so it and the "
                        "rows under it are not read: write a step's ID (A02, IN_01, "
                        "B03A), or a section as SECTION C, a colon, its title"
                        % written,
                    )
                ],
                written,
            )

    def test_an_action_row_above_its_sections_first_step_is_said_at_that_step(self):
        steps = _read(
            ",,,,,highlight,DOOR,,,,,,,",
            "SECTION A: Open",
            ",,,,,highlight,LID,,,,,,,",
            "A01,Open,Open it.,,,,,,,,,,,",
            as_written=True,
        )
        self.assertEqual(
            steps[0].issues,
            [
                (
                    "Action",
                    "sheet row %d: the row stands above its section's first step, so no step reads it: move it "
                    "under its step" % n,
                )
                for n in (2, 4)
            ],
        )

    def test_a_column_the_rows_need_and_the_sheet_lacks_is_said_once(self):
        """A sheet with no Clip column said "use needs its Clip" on every row that plays a take. Added: 2026-11-25"""
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(
                "Step,Step Name,Voice,Action,Target,With,Label,To,Settings\n"
                "A01,Open,Open it.,,,,,,\n,,,use,DOOR,,,,\n,,,use,LID,,,,\n"
                "A02,Close,Close it.,,,,,,\n,,,play,,,,,\n"
            )
        try:
            steps = Mapping.resolve(path, name="interactive")
        finally:
            os.remove(path)
        self.assertEqual(_issues(steps), [])
        self.assertEqual(
            [i for step in steps for i in step.issues],
            [
                (
                    "Action",
                    "the sheet has no Clip column, which play and use need: add the column",
                ),
                (
                    "Action",
                    "the sheet has no Members column, which play needs: add the column",
                ),
            ],
        )


class TestSentences(unittest.TestCase):
    ACTIONS = Mapping.load_mapping("interactive")["columns"]["actions"]

    def _say(self, **row):
        row.setdefault("settings", {})
        return ManifestActions.sentence(row, self.ACTIONS)

    def test_a_row_reads_back_as_the_sentence_its_cells_mean(self):
        self.assertEqual(
            self._say(word="use", assets=["LATCH"], **{"with": ["KEY"]}, clip="A01"),
            "Selecting LATCH with KEY in hand plays A01",
        )
        self.assertEqual(
            self._say(word="use", assets=["DOOR"], clip="A02"),
            "Selecting DOOR plays A02",
        )
        self.assertEqual(
            self._say(
                word="use", assets=["BUTTON"], clip="A07", settings={"trigger": "hold"}
            ),
            "Holding BUTTON plays A07",
        )
        self.assertEqual(
            self._say(word="highlight", assets=["A", "B", "C"]),
            "A, B and C is highlighted",
        )
        self.assertEqual(
            self._say(word="answer", label="*", to="C10.5"),
            "Entering anything else goes to step C10.5",
        )
        self.assertEqual(
            self._say(word="picture", assets=["LAMP"], settings={"until": "B07"}),
            "A picture shows LAMP, until B07",
        )
        self.assertEqual(
            self._say(word="picture", settings={"video": "intro.mp4"}, label="The old part"),
            "A picture shows the video intro.mp4, captioned 'The old part'",
        )
        self.assertEqual(
            self._say(
                word="travel", assets=["CABINET"], settings={"where": "VIEW_FRONT"}
            ),
            "The user is brought to VIEW_FRONT",
        )
        self.assertEqual(
            self._say(word="travel", assets=["CABINET"]),
            "The user is brought to face CABINET",
        )
        self.assertEqual(self._say(word="nothing"), "")


class TestShots(unittest.TestCase):
    ROWS = (
        "A01,Unlock,Unlock both latches.,,,highlight,LATCHES,,,,,,,",
        ",,,,,grab,KEY,,,,,,,",
        ",,,,,use,LATCH_UPPER,KEY,A01_1,,,,,",
        ",,,,,use,LATCH_LOWER,KEY,A01_2,,,,,",
        "A02,Open,Open the door.,,,highlight,DOOR,,,,,,,",
        ",,,,,use,HANDLE,,A02,HANDLE\nDOOR,,,,",
        "B01,Remove,Remove the bolt.,,,use,BOLT,WRENCH,B01_1,,,,,",
        ",,,,,hide,BOLT,,B01_1,,,,,",
        ",,,,,play,,,B01_2,LID,,,after=B01_1,",
        "B02,Ask,Ready?,,,button,,,,,Next,next,,",
    )

    def _steps(self, **options):
        rows = tuple(r.replace("HANDLE\nDOOR", '"HANDLE\nDOOR"') for r in self.ROWS)
        return _read(*rows, **options)

    def test_a_step_is_one_shot_and_names_the_takes_its_rows_play(self):
        # The maintainer (2026-11-25): a shot is its step's, named A01, never split into parts; its
        # either-order actions each still play a take of their own, inside it.
        steps = self._steps()
        self.assertEqual(_issues(steps), [])
        self.assertEqual(
            [(s.step_id, s.animated, s.takes) for s in steps],
            [
                ("A01", True, ["A01_1", "A01_2"]),
                ("A02", True, ["A02"]),
                ("B01", True, ["B01_1", "B01_2"]),
                ("B02", True, []),
            ],
        )
        # A step with no row under it but its own plays none either (a production sheet: five such steps shipped
        # their narration's shot as a take of nothing).
        bare = _read(
            "A01,Welcome,Welcome.,,,,,,,,,,,", "A02,Open,Open it.,,,use,DOOR,,A02,,,,,"
        )
        self.assertEqual(
            [(s.step_id, s.takes) for s in bare], [("A01", []), ("A02", ["A02"])]
        )
        by_id = {s.step_id: s for s in steps}
        # What its takes animate, and what a build keys on it, are the step's shot's: a look that names its take
        # (B01's fade) is keyed into it; one that names none (A01's highlight) is its step's, the task's to build.
        self.assertEqual(
            [(o.name, o.behaviors) for o in by_id["A01"].objects],
            [("LATCHES", []), ("LATCH_UPPER", []), ("KEY", []), ("LATCH_LOWER", [])],
        )
        self.assertEqual(
            [(o.name, o.behaviors) for o in by_id["B01"].objects],
            [("BOLT", ["hide"]), ("WRENCH", []), ("LID", [])],
        )

    def test_a_look_that_names_its_take_carries_it_to_its_shot(self):
        # The format: "a look that names a take is keyed into it". With several takes in a step the take is not the
        # shot, so the build is handed the take each such look names (B01's fade: B01_1), and none for the others.
        from pythontk.core_utils.engines.shots.manifest.manifest_engine import ShotManifest

        by_id = {s.step_id: s for s in self._steps()}
        self.assertEqual(by_id["B01"].look_takes, {("BOLT", "hide"): "B01_1"})
        self.assertEqual(by_id["A01"].look_takes, {})
        entries = ShotManifest._STEP_FIELDS["behaviors"](by_id["B01"])
        self.assertEqual([(e["name"], e["behavior"], e.get("take")) for e in entries], [("BOLT", "hide", "B01_1")])

    def test_a_steps_narration_is_its_own_whether_or_not_it_plays_a_take(self):
        by_id = {s.step_id: s for s in self._steps(audio="derive")}

        def clips(step_id):
            return [o.name for o in by_id[step_id].objects if o.kind == "audio"]

        self.assertEqual(clips("A01"), ["A01_UnlockBothLatches"])
        self.assertEqual(clips("A02"), ["A02_OpenTheDoor"])
        self.assertEqual(
            clips("B02"),
            ["B02_Ready"],
            "a step that only speaks has its shot to hold it",
        )

    def test_the_shots_option_leaves_a_step_that_plays_no_take_without_a_shot(self):
        by_id = {s.step_id: s for s in self._steps(shots="clip")}
        self.assertEqual(
            [(i, s.animated) for i, s in by_id.items()],
            [("A01", True), ("A02", True), ("B01", True), ("B02", False)],
        )

    def test_a_linear_sheet_makes_every_step_a_shot_of_its_rows_targets(self):
        steps = _read(
            "A01,Open,The cover comes off.,,,hide,COVER_BOLT,,,,,,,",
            ",,,,,,ACCESS_COVER,,,,,,,",
            ",,,,,highlight,FILTER,,,,,,style=steady,",
            template="linear",
        )
        self.assertEqual(_issues(steps), [])
        self.assertTrue(steps[0].animated)
        self.assertEqual(
            [(o.name, o.behaviors) for o in steps[0].objects],
            [
                ("COVER_BOLT", ["hide"]),
                ("ACCESS_COVER", []),
                ("FILTER", ["highlight"]),
            ],
        )
        self.assertIsNone(
            steps[0].takes,
            "a template with no word that plays a take: the shot is its own",
        )

    def test_a_linear_sheet_of_sentences_still_reads_its_sentences(self):
        # Linear says what a row with no Action is, but only a sheet with an Action column is in cells.
        fd, path = tempfile.mkstemp(suffix=".csv")
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(
                "Step,Step Contents,Asset Names\nA01,The bolts fade out.,COVER_BOLT\n"
            )
        try:
            steps = Mapping.resolve(path, name="linear")
        finally:
            os.remove(path)
        self.assertEqual(
            [(o.name, o.behaviors) for o in steps[0].objects],
            [("COVER_BOLT", ["hide"])],
        )
        self.assertNotIn("cells", steps[0].rows[0])
        self.assertIsNone(steps[0].takes)


class TestBuiltFromCells(unittest.TestCase):
    """The sheet's cells built into shots by the host-free engine, as a shot builder reads it."""

    def _steps(self, *rows, **options):
        path = _sheet(*rows)
        try:
            return Mapping.resolve(path, name="interactive", options=options or None)
        finally:
            os.remove(path)

    def _build(self, store, *rows, **options):
        from pythontk.core_utils.engines.shots.manifest.manifest_engine import (
            ShotManifest,
        )

        steps = self._steps(*rows, **options)
        actions, _, _ = ShotManifest(store).sync(steps, initial_shot_length=100)
        return steps, actions

    def test_a_build_makes_a_shot_per_step_holding_its_takes(self):
        from pythontk.core_utils.engines.shots.manifest.manifest_engine import (
            ShotManifest,
        )
        from pythontk.core_utils.engines.shots.shot_model import ShotStore

        store = ShotStore()
        steps, actions = self._build(store, *TestShots.ROWS)
        self.assertEqual(
            [s.name for s in store.sorted_shots()], ["A01", "A02", "B01", "B02"]
        )
        self.assertEqual(set(actions.values()), {"created"})
        by_name = {s.name: s for s in store.sorted_shots()}
        a01, a02 = by_name["A01"], by_name["A02"]
        # Two takes share their step's shot, in row order, until someone says where each runs; one is the whole shot.
        mid = store.snap((a01.start + a01.end) / 2)
        self.assertEqual(
            store.takes_of(a01), [("A01_1", a01.start, mid), ("A01_2", mid, a01.end)]
        )
        self.assertEqual(store.takes_of(a02), [("A02", a02.start, a02.end)])
        self.assertEqual(
            store.takes_of(by_name["B02"]), [], "a step that only speaks plays none"
        )
        ShotStore.set_active(store)
        self.addCleanup(ShotStore.clear_active)
        self.assertEqual(
            [t["name"] for t in ShotStore.declared_takes()],
            ["A01_1", "A01_2", "A02", "B01_1", "B01_2"],
        )
        # Assessed, nothing is left to record; built again from the same sheet, nothing changes.
        self.assertFalse(
            [
                s.step_id
                for s in ShotManifest(store).assess(steps)
                if "takes" in s.updates
            ]
        )
        _, again = self._build(store, *TestShots.ROWS)
        self.assertFalse(
            [k for k, v in again.items() if v in ("created", "patched")], again
        )

    def test_a_take_someone_placed_keeps_its_span_and_a_new_one_takes_the_room_after_it(
        self,
    ):
        from pythontk.core_utils.engines.shots.manifest.manifest_engine import (
            ShotManifest,
        )
        from pythontk.core_utils.engines.shots.shot_model import ShotStore

        store = ShotStore()
        one = ("A05,Open,Open it.,,,use,DOOR,,A05,,,,,",)
        self._build(store, *one)
        shot = store.shot_by_name("A05")
        store.set_takes(
            shot.shot_id, [("A05", shot.start, shot.start + 40)]
        )  # an artist's
        two = one + (",,,,,use,LID,,A05_2,,,,,",)
        self.assertIn(
            "takes",
            ShotManifest(store).assess(self._steps(*two))[0].updates,
            "said before a build",
        )
        self._build(store, *two)
        self.assertEqual(
            [s.name for s in store.sorted_shots()],
            ["A05"],
            "no shot is made for a take",
        )
        self.assertEqual(
            store.takes_of(shot),
            [
                ("A05", shot.start, shot.start + 40),
                ("A05_2", shot.start + 40, shot.end),
            ],
        )
        self._build(store, *one)
        self.assertEqual(
            store.takes_of(shot),
            [("A05", shot.start, shot.start + 40)],
            "a take the sheet dropped goes",
        )

    def test_takes_cut_as_shots_of_their_own_are_joined_into_their_steps_shot(self):
        from pythontk.core_utils.engines.shots.manifest.manifest_engine import (
            ShotManifest,
        )
        from pythontk.core_utils.engines.shots.shot_model import ShotStore

        # As a scene made before stands: the step's shot cut in two by hand and renamed, the first
        # half still bound to the step.
        store = ShotStore()
        first = store.define_shot(
            "A01_1", 1, 40, objects=["LATCH_UPPER", "KEY"], metadata={"step": "A01"}
        )
        store.define_shot("A01_2", 50, 90, objects=["LATCH_LOWER", "KEY"])
        store.define_shot("A02", 100, 160, objects=["HANDLE"])
        steps = self._steps(*TestShots.ROWS[:6])
        manifest = ShotManifest(store)
        pairing = manifest.pair(steps)
        self.assertEqual(
            {sid: shot.name for sid, shot in pairing.shots.items()},
            {"A01": "A01_1", "A02": "A02"},
        )
        self.assertEqual(
            pairing.links,
            {store.shot_by_name("A01_2").shot_id: "A01"},
            "its other take is the step's too",
        )
        self.assertIn(
            "takes", {s.step_id: s for s in manifest.assess(steps)}["A01"].updates
        )

        # Built as a panel builds: each paired step's range read first, as its shot stands (the first part's).
        from pythontk.core_utils.engines.shots.manifest.range_resolver import (
            RangeResolver,
        )

        ranges = RangeResolver.incremental_ranges(
            steps, {sid: (s.start, s.end) for sid, s in pairing.shots.items()}
        )
        manifest.sync(
            steps,
            ranges=ranges,
            initial_shot_length=100,
            remove_missing=False,
            zero_duration_fallback=True,
        )
        self.assertEqual([s.name for s in store.sorted_shots()], ["A01", "A02"])
        joined = store.shot_by_name("A01")
        self.assertEqual(joined.shot_id, first.shot_id, "the step's shot, kept")
        self.assertEqual((joined.start, joined.end), (1, 90))
        self.assertEqual(
            store.takes_of(joined),
            [("A01_1", 1, 40), ("A01_2", 50, 90)],
            "each where it was cut",
        )
        self.assertTrue({"KEY", "LATCH_LOWER", "LATCH_UPPER"} <= set(joined.objects))
        a02 = store.shot_by_name("A02")
        self.assertEqual(store.takes_of(a02), [("A02", a02.start, a02.end)])

    def test_takes_with_another_shot_between_them_are_left_and_said(self):
        from pythontk.core_utils.engines.shots.manifest.manifest_engine import (
            ShotManifest,
        )
        from pythontk.core_utils.engines.shots.shot_model import ShotStore

        store = ShotStore()
        store.define_shot("A01_1", 1, 40)
        store.define_shot("Other", 50, 90)
        store.define_shot("A01_2", 100, 140)
        steps = self._steps(*TestShots.ROWS[:4])
        with self.assertLogs("pythontk", level="WARNING") as logged:
            ShotManifest(store).sync(
                steps, initial_shot_length=100, remove_missing=False
            )
        self.assertTrue(
            any("A01" in line and "Other" in line for line in logged.output),
            logged.output,
        )
        self.assertEqual(
            [s.name for s in store.sorted_shots()],
            ["A01_1", "Other", "A01_2"],
            "nothing joined across it",
        )

    def test_the_shots_option_decides_which_steps_get_a_shot(self):
        from pythontk.core_utils.engines.shots.shot_model import ShotStore

        for rule, names in (("clip", ["A01"]), ("every", ["A01", "B02"])):
            store = ShotStore()
            self._build(store, *TestShots.ROWS[:4], TestShots.ROWS[-1], shots=rule)
            self.assertEqual([s.name for s in store.sorted_shots()], names, rule)


if __name__ == "__main__":
    unittest.main()

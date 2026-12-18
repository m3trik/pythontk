# !/usr/bin/python
# coding=utf-8
"""Tests for the sidecar (``core_utils/sidecar``): a document of one's own at
its payload's head, read and written by a template its caller gives.

The templates here are made up; a real caller's has its own tests. The only
I/O is real files in a temp dir.
"""

import ast
import glob
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk
from pythontk.core_utils.sidecar.sidecar import Sidecar
from pythontk.core_utils.sidecar.sidecar_section import SidecarSection
from pythontk.core_utils.sidecar.sidecar_spec import SidecarSpec

PACKAGE = os.path.dirname(os.path.dirname(os.path.abspath(ptk.__file__)))

#: A caller's template: two sections of its own and one another adds.
NOTES = SidecarSpec(
    "notes",
    sections=(
        SidecarSection("pins", "notes"),
        SidecarSection("marks", "notes", version=3, oldest=2, release="notes 1.2"),
        SidecarSection("stamps", "stamper", words={"forms": ["round", "square"]}),
    ),
    version=2,
    oldest=2,
    release="notes 1.4",
)


class _Case(unittest.TestCase):
    def setUp(self):
        self._tmp = ptk.TempArtifacts("test_sidecar", policy="scoped")
        self.payload = os.path.join(self._tmp.dir_path(), "payload.bin")

    def tearDown(self):
        self._tmp.cleanup()

    def beside(self, data, spec=NOTES):
        with open(Sidecar.path_for(self.payload, spec), "w", encoding="utf-8") as fh:
            json.dump(data, fh)


class TestTheSidecarKnowsNoCaller(unittest.TestCase):
    """The sidecar is a vehicle: a caller gives it a template and calls it,
    and nothing of the caller is in it. Added: 2026-12-15"""

    def test_it_names_none_of_the_modules_that_use_it(self):
        own = os.path.join(PACKAGE, "pythontk", "core_utils", "sidecar")
        users = {}
        for path in glob.glob(os.path.join(PACKAGE, "pythontk", "**", "*.py"), recursive=True):
            if os.path.dirname(path) == own or os.path.basename(path) == "__init__.py":
                continue  # its own, and the package's lazy map, which only registers it
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
            if "core_utils.sidecar" not in text:
                continue
            names = {os.path.splitext(os.path.basename(path))[0]}
            names |= {n.name for n in ast.parse(text).body if isinstance(n, ast.ClassDef)}
            users[path] = {n.strip("_") for n in names if len(n.strip("_")) > 3}
        self.assertTrue(users, "no module uses the sidecar: this check would hold nothing")
        source = "\n".join(open(p, encoding="utf-8").read() for p in glob.glob(os.path.join(own, "*.py")))
        # A class is named as it is spelled: one called by a common word ("Payload")
        # is not named by that word in a sentence.
        named = sorted(
            {
                (os.path.basename(path), name)
                for path, names in users.items()
                for name in names
                if (name in source if name[0].isupper() else name.lower() in source.lower())
            }
        )
        self.assertEqual(named, [], "the sidecar names a module that uses it, or one of its classes")

    def test_no_caller_subclasses_it(self):
        self.assertEqual([c.__name__ for c in Sidecar.__subclasses__()], [])


class TestTemplate(unittest.TestCase):
    """A template is data: a key, versions and the sections it declares."""

    def test_a_document_given_no_template_is_free(self):
        self.assertEqual((Sidecar.FREE.key, Sidecar.FREE.suffix), ("sidecar", ".sidecar.json"))
        self.assertEqual(Sidecar.FREE.sections, ())
        self.assertIs(Sidecar({}).spec, Sidecar.FREE)

    def test_its_names_follow_its_key(self):
        self.assertEqual(NOTES.suffix, ".notes.json", "a document lies beside under its own name")
        self.assertEqual(NOTES.title, "The 'notes' sidecar")
        self.assertEqual(SidecarSpec("x", suffix=".y.json", title="The x").suffix, ".y.json")

    def test_sections_by_owner_and_by_name(self):
        self.assertEqual([s.name for s in NOTES.declared()], ["pins", "marks", "stamps"])
        self.assertEqual([s.name for s in NOTES.declared("stamper")], ["stamps"])
        self.assertEqual(NOTES.section("marks").version, 3)
        self.assertIsNone(NOTES.section("nope"))

    def test_a_section_starts_at_version_1_and_reads_from_its_own(self):
        pins = NOTES.section("pins")
        self.assertEqual((pins.version, pins.oldest, pins.release), (1, 1, ""))
        self.assertTrue(pins.reads(1))
        for stated in (0, 2, "1", 1.0, True, None):
            self.assertFalse(pins.reads(stated), repr(stated))

    def test_a_section_or_template_that_reads_past_its_version_is_refused(self):
        for bad in ({"version": 0}, {"version": 2, "oldest": 3}, {"version": True}):
            with self.assertRaises(ValueError, msg=repr(bad)):
                SidecarSection("x", "tool", **bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                SidecarSpec("x", **bad)
        for name in ("", None):
            with self.assertRaises(ValueError):
                SidecarSection(name, "tool")
            with self.assertRaises(ValueError):
                SidecarSpec(name)

    def test_a_word_declared_twice_is_refused(self):
        with self.assertRaises(ValueError):
            SidecarSpec("x", sections=(SidecarSection("a", "one"), SidecarSection("a", "two")))

    def test_a_document_key_is_no_section(self):
        for word in (Sidecar.VERSION_KEY, Sidecar.VERSIONS_KEY):
            with self.assertRaises(ValueError):
                SidecarSpec("x", sections=(SidecarSection(word, "one"),))

    def test_stamp_is_each_declared_sections_version(self):
        self.assertEqual(NOTES.stamp(), {"pins": 1, "marks": 3, "stamps": 1})
        self.assertEqual(NOTES.stamp(["marks", "elsewhere"]), {"marks": 3})

    def test_a_template_made_at_run_time_serves_as_well(self):
        spec = SidecarSpec("scratch", sections=[SidecarSection("rows", "me")])
        self.assertEqual(spec.sections, (SidecarSection("rows", "me"),))
        self.assertEqual(dict(Sidecar.build(spec, rows=[1])), {"version": 1, "versions": {"rows": 1}, "rows": [1]})


class TestWriting(_Case):
    """A writer states the version of the document and of each section it carries."""

    def test_build_states_the_versions_of_what_it_carries(self):
        notes = Sidecar.build(NOTES, pins=[1], marks=None, loose={"a": 1})
        self.assertEqual(notes.version, 2)
        self.assertEqual(notes[Sidecar.VERSIONS_KEY], {"pins": 1}, "an undeclared section is carried unversioned")
        self.assertEqual(notes["loose"], {"a": 1})
        self.assertNotIn("marks", notes)
        self.assertIs(notes.spec, NOTES)

    def test_it_lies_beside_a_payload_that_cannot_hold_it_and_reads_back(self):
        path = Sidecar.build(NOTES, pins=[1]).write(self.payload)
        self.assertEqual(path, self.payload + ".notes.json")
        self.assertEqual(Sidecar.read(self.payload, NOTES)["pins"], [1])
        self.assertEqual(Sidecar.read(path, NOTES)["pins"], [1], "either path names the payload")
        self.assertFalse(Sidecar.read(self.payload).present, "another template's file is not this one's")

    def test_fold_states_them_for_a_bare_producer(self):
        """A producer without this package (a child script) writes the
        sections alone; its parent, the same release, states their versions."""
        self.beside({"version": 2, "pins": [1], "stamps": {"s": "round"}})
        folded = Sidecar.fold(self.payload, NOTES)
        self.assertEqual(folded[Sidecar.VERSIONS_KEY], {"pins": 1, "stamps": 1})
        self.assertIsNone(Sidecar.read(self.payload, NOTES).refused)

    def test_fold_keeps_the_versions_a_document_states(self):
        self.beside({"version": 2, "marks": [1], "versions": {"marks": 2}})
        self.assertEqual(Sidecar.fold(self.payload, NOTES)[Sidecar.VERSIONS_KEY], {"marks": 2})

    def test_of_keeps_a_document_of_its_template_and_reads_the_rest_by_it(self):
        notes = Sidecar.build(NOTES, pins=[1])
        self.assertIs(Sidecar.of(notes, NOTES), notes)
        self.assertIs(Sidecar.of({"pins": [2]}, NOTES).spec, NOTES)
        self.assertFalse(Sidecar.of(None, NOTES).present)


class TestSectionVersions(_Case):
    """A reader reads each section it carries at a version it knows, and
    refuses the document for one it does not, naming that section and the
    side that changes: it never reads one in a shape it does not know."""

    def test_each_section_in_its_range_is_read(self):
        self.beside({"version": 2, "marks": [1], "pins": [2], "versions": {"marks": 2, "pins": 1}})
        notes = Sidecar.read(self.payload, NOTES)
        self.assertIsNone(notes.refused)
        self.assertEqual((notes["marks"], notes["pins"]), ([1], [2]))

    def test_a_newer_section_refuses_the_document_and_says_update_this_side(self):
        self.beside({"version": 2, "marks": [1], "pins": [2], "versions": {"marks": 4, "pins": 1}})
        notes = Sidecar.read(self.payload, NOTES)
        self.assertTrue(notes.unreadable)
        self.assertFalse(notes.carries("pins"), "a document refused carries no section")
        self.assertIn("The 'marks' section of the 'notes' sidecar is version 4", notes.refused)
        self.assertIn("versions 2 to 3", notes.refused)
        self.assertIn("update the toolkit on this side", notes.refused)

    def test_an_older_section_names_the_release_that_writes_this(self):
        self.beside({"version": 2, "marks": [1], "versions": {"marks": 1}})
        refused = Sidecar.read(self.payload, NOTES).refused
        self.assertIn("sent by an older toolkit", refused)
        self.assertIn("notes 1.2 or later", refused, "the section's own release")
        self.beside({"version": 2, "pins": [1], "versions": {"pins": 0}})
        self.assertIn("notes 1.4 or later", Sidecar.read(self.payload, NOTES).refused, "else the document's")

    def test_every_refused_section_is_named(self):
        self.beside({"version": 2, "marks": [1], "pins": [1], "versions": {"marks": 9, "pins": 9}})
        refused = Sidecar.read(self.payload, NOTES).refused
        self.assertIn("'marks'", refused)
        self.assertIn("'pins'", refused)

    def test_a_section_the_template_does_not_declare_is_left_to_its_writer(self):
        self.beside({"version": 2, "loose": [1], "versions": {"loose": 9}})
        notes = Sidecar.read(self.payload, NOTES)
        self.assertIsNone(notes.refused)
        self.assertEqual(notes["loose"], [1])

    def test_a_section_that_states_no_version_is_read(self):
        self.beside({"version": 2, "marks": [1]})
        self.assertIsNone(Sidecar.read(self.payload, NOTES).refused)

    def test_a_template_that_names_no_release_asks_only_to_write_it_again(self):
        refused = Sidecar({"version": 1}, SidecarSpec("bare", version=2, oldest=2)).refused
        self.assertTrue(refused.endswith("it was sent by an older toolkit; write it again."), refused)

    def test_the_documents_own_version_still_refuses_first(self):
        self.beside({"version": 1, "pins": [1], "versions": {"pins": 1}})
        refused = Sidecar.read(self.payload, NOTES).refused
        self.assertIn("The 'notes' sidecar is version 1", refused)
        self.assertIn("notes 1.4 or later", refused)


if __name__ == "__main__":
    unittest.main()

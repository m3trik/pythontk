# !/usr/bin/python
# coding=utf-8
"""Tests for the hand-off manifest (``core_utils/handoff/manifest.py``) and its
replay plan (``core_utils/handoff/manifest_plan.py``).

The only I/O is real payloads and sidecars in a temp dir, so the read rules
(inside / beside / absent / malformed / not-an-object) are exercised against
real files rather than a stubbed ``open``.
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.handoff.manifest_plan import ManifestPlan


class _SidecarCase(unittest.TestCase):
    """A temp dir holding a payload's sidecar."""

    def setUp(self):
        self._tmp = ptk.TempArtifacts("test_handoff_manifest", policy="scoped")
        self.dir = self._tmp.dir_path()
        self.payload = os.path.join(self.dir, "payload.fbx")

    def tearDown(self):
        self._tmp.cleanup()

    def write_sidecar(self, data, *, raw=None):
        """Write *data* (or *raw* text) as the payload's sidecar; return its path."""
        path = self.payload + HandoffManifest.SUFFIX
        with open(path, "w", encoding="utf-8") as fh:
            if raw is not None:
                fh.write(raw)
            else:
                json.dump(data, fh)
        return path


class TestPathRules(unittest.TestCase):
    """The suffix is the whole naming rule, and applying it twice is a no-op."""

    def test_path_for_appends_the_suffix(self):
        self.assertEqual(
            HandoffManifest.path_for("C:/tmp/scene.fbx"),
            "C:/tmp/scene.fbx" + HandoffManifest.SUFFIX,
        )

    def test_path_for_is_idempotent(self):
        once = HandoffManifest.path_for("C:/tmp/scene.usd")
        self.assertEqual(HandoffManifest.path_for(once), once)

    def test_payload_path_is_the_inverse(self):
        m = HandoffManifest.read("C:/tmp/missing.fbx")
        self.assertEqual(m.payload_path, "C:/tmp/missing.fbx")

    def test_payload_path_is_none_when_built_in_memory(self):
        self.assertIsNone(HandoffManifest.build(scene={}).payload_path)


class TestKeyChannels(unittest.TestCase):
    """A ``keys`` channel names its family and axis in one vocabulary both
    hosts read: a quaternion's parts are its turn's, after the three axes."""

    def test_each_channel_is_its_family_and_axis(self):
        self.assertEqual(HandoffManifest.key_channel("translateX"), ("translate", 0))
        self.assertEqual(HandoffManifest.key_channel("scaleZ"), ("scale", 2))
        self.assertEqual(HandoffManifest.key_channel("quaternionW"), ("rotate", 3))
        self.assertEqual(HandoffManifest.key_channel("quaternionZ"), ("rotate", 6))

    def test_a_name_outside_the_vocabulary_is_none(self):
        for name in ("visibility", "rotateW", "translate", "translateXY", "glow"):
            self.assertIsNone(HandoffManifest.key_channel(name), name)


class TestReading(_SidecarCase):
    """Reading is tolerant: a damaged sidecar never costs a landed payload."""

    def test_reads_the_sections(self):
        self.write_sidecar({"version": HandoffManifest.VERSION, "materials": [{"name": "M"}]})
        m = HandoffManifest.read(self.payload)
        self.assertEqual(m.version, HandoffManifest.VERSION)
        self.assertEqual(m.get(HandoffManifest.MATERIALS), [{"name": "M"}])

    def test_accepts_the_sidecar_path_as_well_as_the_payload(self):
        path = self.write_sidecar({"scene": {"fps": 24}})
        self.assertEqual(
            HandoffManifest.read(path).get("scene"),
            HandoffManifest.read(self.payload).get("scene"),
        )

    def test_absent_sidecar_is_empty_and_not_a_failure(self):
        m = HandoffManifest.read(self.payload)
        self.assertEqual(dict(m), {})
        self.assertFalse(
            m.unreadable, "an absent sidecar is a producer with nothing to say"
        )

    def test_malformed_json_is_empty_and_says_so(self):
        self.write_sidecar(None, raw="{not json")
        m = HandoffManifest.read(self.payload)
        self.assertEqual(dict(m), {})
        self.assertTrue(m.unreadable)

    def test_a_json_list_carries_no_section(self):
        self.write_sidecar([1, 2, 3])
        m = HandoffManifest.read(self.payload)
        self.assertEqual(dict(m), {})
        self.assertFalse(m.unreadable, "readable, just not a document with sections")

    def test_a_null_sidecar_is_readable_and_empty(self):
        self.write_sidecar(None)
        m = HandoffManifest.read(self.payload)
        self.assertEqual(dict(m), {})
        self.assertFalse(
            m.unreadable, "the sentinel must not confuse null with a failure"
        )

    def test_write_is_atomic(self):
        # An unencodable value must leave the previous sidecar intact rather
        # than truncating it: a half-written manifest reads as "no sections",
        # which would silently drop every bit of fidelity the producer sent.
        HandoffManifest.build(scene={"fps": 24}).write(self.payload)
        with self.assertRaises(TypeError):
            HandoffManifest.build(scene={"fps": object()}).write(self.payload)
        self.assertEqual(HandoffManifest.read(self.payload).get("scene"), {"fps": 24})

    def test_path_survives_a_failed_read(self):
        self.write_sidecar(None, raw="{")
        self.assertTrue(
            HandoffManifest.read(self.payload).path.endswith(".manifest.json")
        )


class TestVersions(_SidecarCase):
    """A reader says which versions it reads, and refuses any other by number."""

    def test_the_version_every_producer_writes(self):
        self.assertEqual(HandoffManifest.VERSION, 8)
        self.assertLessEqual(HandoffManifest.OLDEST, HandoffManifest.VERSION)

    def test_a_version_6_document_is_refused(self):
        """It states no section's version: read as 7, a section a later
        release changed would land in a shape this reader does not know.
        Added: 2026-12-15"""
        self.write_sidecar({"version": 6, "keys": {"cube": {}}})
        refused = HandoffManifest.read(self.payload).refused or ""
        self.assertIn("version 6", refused)
        self.assertIn(HandoffManifest.OLDEST_RELEASE, refused)

    def test_a_section_at_a_version_this_reader_does_not_read_refuses_the_hand_off(self):
        """Each section states its own version; one this reader does not read
        refuses the whole hand-off, naming it, never a scene landed without
        it. Added: 2026-12-15"""
        newer = HandoffManifest.SPEC.section(HandoffManifest.KEYS).version + 1
        self.write_sidecar(
            {"version": HandoffManifest.VERSION, "keys": {"cube": {}}, "materials": [], "versions": {"keys": newer}}
        )
        m = HandoffManifest.read(self.payload)
        self.assertIn(f"The 'keys' section of the hand-off's manifest is version {newer}", m.refused or "")
        self.assertIn("update the toolkit on this side", m.refused)
        self.assertTrue(m.unreadable)
        self.assertFalse(m.carries("keys"))

    def test_a_version_5_document_is_refused(self):
        """Its ``stepped_keys`` listed step frames alone, where version 6 carries
        each hand-set curve whole (``keys``): read as 6, its steps would be
        dropped without a word. Added: 2026-12-15"""
        self.write_sidecar({"version": 5, "stepped_keys": {"cube": {"translate": [12.0]}}})
        m = HandoffManifest.read(self.payload)
        self.assertIn("5", m.refused or "")
        self.assertIn(HandoffManifest.OLDEST_RELEASE, m.refused or "")

    def test_a_version_4_sidecar_is_refused(self):
        """Its lights are a host's watts: built as statements they would be wrong."""
        self.write_sidecar({"version": 4, "lights": [{"name": "key", "energy": 1000.0}]})
        m = HandoffManifest.read(self.payload)
        self.assertIn("4", m.refused or "")
        self.assertFalse(m.carries("lights"))

    def test_an_older_sidecar_names_the_sender_and_the_release_that_writes_this(self):
        """A version below :attr:`OLDEST` was sent by an older toolkit: the cure
        is on the sending side, a hand-off written by the release that writes
        the oldest version this reads -- never "update this side", which is
        already the newer one. Added: 2026-12-05"""
        self.assertEqual(HandoffManifest.OLDEST_RELEASE, "pythontk 0.32.0")
        for version in (HandoffManifest.OLDEST - 1, 1):
            self.write_sidecar({"version": version, "materials": [{"name": "M"}]})
            refused = HandoffManifest.read(self.payload).refused
            self.assertIn(f"version {version}", refused)
            self.assertIn(f"{HandoffManifest.OLDEST} to {HandoffManifest.VERSION}", refused)
            self.assertIn("sent by an older toolkit", refused)
            self.assertIn(f"export the hand-off again with {HandoffManifest.OLDEST_RELEASE} or later", refused)
            self.assertNotIn("update", refused)
            self.assertTrue(refused.endswith("."), refused)

    def test_a_newer_sidecar_says_update_this_reader(self):
        """A version above :attr:`VERSION` was sent by a newer toolkit: this side
        updates. Added: 2026-12-05"""
        self.write_sidecar({"version": HandoffManifest.VERSION + 1, "materials": [{"name": "M"}]})
        refused = HandoffManifest.read(self.payload).refused
        self.assertIn("sent by a newer toolkit", refused)
        self.assertIn("update the toolkit on this side", refused)
        self.assertNotIn("export the hand-off again", refused)
        self.assertTrue(refused.endswith("."), refused)

    def test_a_version_that_is_no_number_names_no_age(self):
        """Not a whole number: nothing says which side is older, so the cure is a
        fresh hand-off, as a delivery's record refuses one. Added: 2026-12-05"""
        for version in ("5", 2.5, True):
            self.write_sidecar({"version": version, "materials": [{"name": "M"}]})
            refused = HandoffManifest.read(self.payload).refused
            self.assertIn(
                f"export the hand-off again with {HandoffManifest.OLDEST_RELEASE} or later", refused, repr(version)
            )
            self.assertNotIn("older", refused)
            self.assertNotIn("newer", refused)

    def test_a_version_this_reader_reads_is_not_refused(self):
        for version in range(HandoffManifest.OLDEST, HandoffManifest.VERSION + 1):
            self.write_sidecar({"version": version, "materials": [{"name": "M"}]})
            m = HandoffManifest.read(self.payload)
            self.assertIsNone(m.refused, version)
            self.assertTrue(m.carries("materials"), version)

    def test_a_sidecar_that_states_no_version_is_read(self):
        self.write_sidecar({"materials": [{"name": "M"}]})
        m = HandoffManifest.read(self.payload)
        self.assertIsNone(m.refused)
        self.assertTrue(m.carries("materials"))

    def test_a_newer_version_is_refused_naming_both_numbers(self):
        newer = HandoffManifest.VERSION + 1
        self.write_sidecar({"version": newer, "materials": [{"name": "M"}]})
        m = HandoffManifest.read(self.payload)
        self.assertIn(str(newer), m.refused)
        self.assertIn(str(HandoffManifest.VERSION), m.refused)
        self.assertEqual(m.version, newer)

    def test_a_refused_sidecar_carries_no_section(self):
        self.write_sidecar({"version": HandoffManifest.VERSION + 1, "materials": [{"name": "M"}], "shots": {"a": 1}})
        m = HandoffManifest.read(self.payload)
        self.assertTrue(m.unreadable, "every caller that says a sidecar went unused says this one did")
        self.assertFalse(m.carries("materials"))
        self.assertFalse(m.carries("shots"))

    def test_a_version_that_is_no_number_is_refused(self):
        for version in ("3", 2.5, True, 0):
            self.write_sidecar({"version": version, "materials": [{"name": "M"}]})
            self.assertTrue(HandoffManifest.read(self.payload).refused, repr(version))

    def test_one_built_in_memory_is_never_refused_for_stating_none(self):
        self.assertIsNone(HandoffManifest.build(materials=[]).refused)


class TestMappingSurface(unittest.TestCase):
    """It stands in for the plain dict the appliers used to pass around."""

    def setUp(self):
        self.m = HandoffManifest.of({"rig": {"graph": {}}, "materials": []})

    def test_getitem_get_and_contains(self):
        self.assertEqual(self.m["rig"], {"graph": {}})
        self.assertEqual(self.m.get("nope", "dflt"), "dflt")
        self.assertIn("materials", self.m)
        self.assertNotIn("shots", self.m)

    def test_dict_round_trip(self):
        self.assertEqual(dict(self.m), {"rig": {"graph": {}}, "materials": []})

    def test_truthiness_follows_the_sections(self):
        self.assertTrue(self.m)
        self.assertFalse(HandoffManifest.of(None))

    def test_data_is_a_copy(self):
        self.m.data["materials"].append("x")
        self.assertEqual(
            self.m["materials"], [], "the document must not be mutable through data"
        )

    def test_carries_is_truthiness_not_presence(self):
        self.assertTrue(self.m.carries("rig"))
        self.assertFalse(
            self.m.carries("materials"),
            "an empty section asks for the same no-op as an absent one",
        )


class TestBuildAndWrite(_SidecarCase):
    """``None`` is the 'nothing to say' value; an empty list is a real answer."""

    def test_build_drops_none_and_keeps_empty(self):
        m = HandoffManifest.build(materials=[], shots=None, rig={"graph": {}})
        self.assertEqual(sorted(m), ["materials", "rig", "version", "versions"])

    def test_build_states_the_version_of_each_section_it_carries(self):
        m = HandoffManifest.build(materials=[], rig={"graph": {}})
        self.assertEqual(m.version, HandoffManifest.VERSION)
        self.assertEqual(m[HandoffManifest.VERSIONS_KEY], HandoffManifest.SPEC.stamp(["materials", "rig"]))

    def test_write_lands_beside_the_payload(self):
        path = HandoffManifest.build(scene={"fps": 24}).write(self.payload)
        self.assertEqual(path, self.payload + HandoffManifest.SUFFIX)
        with open(path, "r", encoding="utf-8") as fh:
            self.assertEqual(json.load(fh)["scene"], {"fps": 24})

    def test_write_round_trips_through_read(self):
        HandoffManifest.build(
            version=HandoffManifest.VERSION, scene_materials=["a", "b"]
        ).write(self.payload)
        m = HandoffManifest.read(self.payload)
        self.assertEqual(m.version, HandoffManifest.VERSION)
        self.assertEqual(m[HandoffManifest.SCENE_MATERIALS], ["a", "b"])

    def test_write_without_a_path_raises(self):
        with self.assertRaises(ValueError):
            HandoffManifest.build(scene={}).write()

    def test_write_remembers_where_it_landed(self):
        m = HandoffManifest.build(scene={})
        m.write(self.payload)
        self.assertEqual(m.path, self.payload + HandoffManifest.SUFFIX)


class TestInsideThePayload(_SidecarCase):
    """A transfer is one file: the document rides at its payload's head, and a
    file beside it is only what a producer without pythontk could write.
    Added: 2026-12-06"""

    DOCUMENT = {"version": HandoffManifest.VERSION, "scene": {"fps": 24.0}, "empties": []}

    def _fbx(self):
        """A minimal binary FBX with a header, at the payload's path."""
        from test_fbx_media import build_carrier_fbx

        return build_carrier_fbx(self.payload, {}, scene_info={"Original|ApplicationName": "App"})

    def _beside(self, payload=None):
        return os.path.isfile((payload or self.payload) + HandoffManifest.SUFFIX)

    def test_an_fbx_holds_it_and_nothing_lies_beside(self):
        self._fbx()
        manifest = HandoffManifest.of(self.DOCUMENT)
        self.assertEqual(manifest.write(self.payload), self.payload)
        self.assertFalse(self._beside())
        self.assertEqual(ptk.FbxMedia.document(self.payload, HandoffManifest.KEY), self.DOCUMENT)
        read = HandoffManifest.read(self.payload)
        self.assertEqual(dict(read), self.DOCUMENT)
        self.assertEqual((read.path, read.payload_path, read.present), (self.payload, self.payload, True))
        by_sidecar = HandoffManifest.read(self.payload + HandoffManifest.SUFFIX)
        self.assertEqual(dict(by_sidecar), self.DOCUMENT, "either path names the payload")

    @unittest.skipUnless(ptk.UsdLayers.available(), "pxr is not importable (pythontk[usd])")
    def test_a_usd_layer_holds_it(self):
        from pxr import Sdf

        for extension in (".usda", ".usdc", ".usd"):
            with self.subTest(extension):
                payload = os.path.join(self.dir, "payload" + extension)
                Sdf.Layer.CreateNew(payload).Save()
                self.assertEqual(HandoffManifest.of(self.DOCUMENT).write(payload), payload)
                self.assertFalse(self._beside(payload))
                self.assertEqual(dict(HandoffManifest.read(payload)), self.DOCUMENT)

    def test_a_payload_that_cannot_hold_it_keeps_it_beside(self):
        """An FBX with no header of its own, a text FBX and a package: the document is never lost."""
        from test_fbx_media import build_carrier_fbx

        build_carrier_fbx(self.payload, {})
        text = os.path.join(self.dir, "text.fbx")
        package = os.path.join(self.dir, "payload.usdz")
        for path in (text, package):
            with open(path, "wb") as fh:
                fh.write(b"not one this writer can open")
        for payload in (self.payload, text, package):
            with self.subTest(os.path.basename(payload)):
                self.assertEqual(HandoffManifest.of(self.DOCUMENT).write(payload), payload + HandoffManifest.SUFFIX)
                self.assertEqual(dict(HandoffManifest.read(payload)), self.DOCUMENT)

    def test_fold_puts_a_bare_producers_document_inside(self):
        """A child script without pythontk states no section's version; its
        parent, of the same release, states them as it folds."""
        self._fbx()
        self.write_sidecar(self.DOCUMENT)
        self.assertEqual(dict(HandoffManifest.read(self.payload)), self.DOCUMENT, "read beside, until it is folded")
        folded = HandoffManifest.fold(self.payload)
        stated = dict(self.DOCUMENT, versions=HandoffManifest.SPEC.stamp(self.DOCUMENT))
        self.assertEqual((dict(folded), folded.path), (stated, self.payload))
        self.assertFalse(self._beside())
        self.assertEqual(dict(HandoffManifest.fold(self.payload)), stated, "folded again: the same")

    def test_fold_leaves_a_damaged_one_where_it_lies(self):
        self._fbx()
        self.write_sidecar(None, raw="{not json")
        folded = HandoffManifest.fold(self.payload)
        self.assertTrue(folded.unreadable and folded.present)
        self.assertTrue(self._beside())

    def test_the_one_inside_is_the_payloads_whatever_lies_beside(self):
        """A stale file from an earlier transfer of the same name answers nothing."""
        self._fbx()
        HandoffManifest.of(self.DOCUMENT).write(self.payload)
        self.write_sidecar({"scene": {"fps": 60.0}})
        self.assertEqual(HandoffManifest.read(self.payload)["scene"], {"fps": 24.0})

    def test_a_payload_with_none_is_not_present(self):
        self._fbx()
        read = HandoffManifest.read(self.payload)
        self.assertEqual((dict(read), read.present, read.unreadable), ({}, False, False))

    def test_a_payload_this_interpreter_cannot_open_is_not_one_without(self):
        """Without a USD library nothing can say whether a USD holds one, so the
        answer is not "it holds none". One beside it still answers."""
        from unittest import mock

        payload = os.path.join(self.dir, "scene.usda")
        with open(payload, "w") as fh:
            fh.write("#usda 1.0\n")
        with mock.patch.object(ptk.UsdLayers, "resolve", side_effect=RuntimeError("no USD library")):
            read = HandoffManifest.read(payload)
            self.assertEqual((dict(read), read.present, read.unreadable), ({}, True, True))
            with open(HandoffManifest.path_for(payload), "w") as fh:
                json.dump(self.DOCUMENT, fh)
            self.assertEqual(dict(HandoffManifest.read(payload)), self.DOCUMENT)

    def test_an_unencodable_value_leaves_the_payload_as_it_was(self):
        self._fbx()
        HandoffManifest.of(self.DOCUMENT).write(self.payload)
        with self.assertRaises(TypeError):
            HandoffManifest.build(scene={"fps": object()}).write(self.payload)
        self.assertEqual(dict(HandoffManifest.read(self.payload)), self.DOCUMENT)


class TestOf(_SidecarCase):
    """``of`` -- what an applier takes: a manifest, its sections or a payload."""

    def test_a_manifest_is_itself(self):
        manifest = HandoffManifest.of({"materials": []})
        self.assertIs(HandoffManifest.of(manifest), manifest)

    def test_a_mapping_is_its_sections_whatever_version_it_states(self):
        manifest = HandoffManifest.of({"version": 1, "materials": [1]})
        self.assertEqual(manifest["materials"], [1])
        self.assertFalse(manifest.unreadable)

    def test_a_path_is_the_one_its_payload_carries(self):
        HandoffManifest.build(materials=[2]).write(self.payload)
        for path in (self.payload, HandoffManifest.path_for(self.payload)):
            self.assertEqual(HandoffManifest.of(path)["materials"], [2])

    def test_nothing_is_an_empty_one(self):
        for nothing in (None, ""):
            self.assertFalse(HandoffManifest.of(nothing).present)


class TestSectionVocabulary(unittest.TestCase):
    """The names are the contract both packages import."""

    def test_sections_are_unique_and_listed(self):
        self.assertEqual(
            len(HandoffManifest.SECTIONS), len(set(HandoffManifest.SECTIONS))
        )

    def test_every_listed_section_has_a_constant(self):
        for name in HandoffManifest.SECTIONS:
            attr = name.upper()
            self.assertTrue(hasattr(HandoffManifest, attr), f"no constant for {name!r}")
            self.assertEqual(getattr(HandoffManifest, attr), name)

    def test_the_document_keys_are_not_sections(self):
        for key in (HandoffManifest.VERSION_KEY, HandoffManifest.VERSIONS_KEY):
            self.assertNotIn(key, HandoffManifest.SECTIONS)

    def test_the_transfer_gives_the_sidecar_a_template_and_carries_the_bakes_section(self):
        """The transfer uses the sidecar, never is one: its template is data
        (``SPEC``) and every manifest is a plain ``ptk.Sidecar`` read by it.
        The bake's one section rides the same send, declared as the bake's.
        The head key is the one older readers look for, so they refuse it by
        its version. Added: 2026-12-15"""
        self.assertFalse(issubclass(HandoffManifest, ptk.Sidecar))
        self.assertIsInstance(HandoffManifest.SPEC, ptk.SidecarSpec)
        self.assertIs(type(HandoffManifest.build(materials=[])), ptk.Sidecar)
        self.assertIs(HandoffManifest.of({}).spec, HandoffManifest.SPEC)
        self.assertEqual(
            (HandoffManifest.SPEC.key, HandoffManifest.SPEC.suffix, HandoffManifest.SPEC.version),
            (HandoffManifest.KEY, HandoffManifest.SUFFIX, HandoffManifest.VERSION),
        )
        self.assertEqual(HandoffManifest.KEY, "transfer")
        self.assertEqual([s.name for s in HandoffManifest.SPEC.declared("bake")], [HandoffManifest.LIGHTMAP])
        self.assertEqual(len(HandoffManifest.SPEC.declared("transfer")), len(HandoffManifest.SECTIONS) - 1)
        self.assertEqual(
            HandoffManifest.SPEC.section(HandoffManifest.KEYS).words, {"families": HandoffManifest.KEY_FAMILIES}
        )

    def test_the_on_disk_spellings_are_pinned(self):
        # These strings are the wire format: four producer templates, two
        # bridges and two consumers agree on them, and cached sidecars on disk
        # already carry them. Renaming one is a contract change, not a rename.
        self.assertEqual(
            HandoffManifest.SECTIONS,
            (
                "materials",
                "scene_materials",
                "empties",
                "transforms",
                # 2026-12-14: a curve-shaped transform's drawn reach (a rig's
                # control), for a consumer whose importer reads no curve.
                "curves",
                "visibility",
                # 2026-12-14: each hand-set curve whole, where the writer
                # bakes; it replaced "stepped_keys".
                "keys",
                "lights",
                "world",
                "scene",
                # 2026-12-16: the scene a sender's own file was taken from, and what
                # came along only to be read (MaReading reads it, no landing does).
                "source",
                "shots",
                "rig",
                "machinery",
                # 2026-09-19: every portable scene record, keyed by record --
                # RecordTransfer writes and reads it (its RECORDS_SECTION).
                "records",
                # 2026-12-15: the bake's lightmap Exclude set and claims, which
                # rode the send before it was declared here.
                "lightmap",
            ),
        )
        self.assertEqual(HandoffManifest.SUFFIX, ".manifest.json")


class TestSectionShapes(unittest.TestCase):
    """What each section holds is declared once (``TransferSections``), and what
    each codec writes is held to it. The documents the hosts write are held to
    it by the round trips (``m3trik/tests``). Added: 2026-12-15"""

    def problems(self, **sections):
        return ptk.TransferSections.problems(HandoffManifest.build(**sections))

    def test_every_section_has_its_shape_and_no_other_is_declared(self):
        declared = list(ptk.TransferSections.json_schema()["properties"])
        self.assertEqual(sorted(declared), sorted(HandoffManifest.SECTIONS))

    def test_every_section_says_what_it_holds(self):
        """A section typed as anything is declared in name only; the records'
        payloads alone are each record's own, pinned under its name."""
        shape = ptk.TransferSections.json_schema()
        for name, entry in shape["properties"].items():
            self.assertTrue(entry.get("description"), name)
            if name != HandoffManifest.RECORDS:
                self.assertTrue(
                    "$ref" in entry or "enum" in entry or "items" in entry or "additionalProperties" in entry, name
                )

    def test_a_hand_set_curve(self):
        key = ptk.CurveKey
        curve = ptk.KeyCurve(
            [
                key(1.0, 0.0, broken=True, samples=[(2.0, 0.5)]),
                key(5.0, 2.0, interpolation="step"),
                key(9.0, 1.0, interpolation="linear"),
            ],
            pre_infinity="cycle",
            post_infinity="linear",
        )
        self.assertEqual(self.problems(keys={"ball": {"translateX": curve.to_dict()}}), [])
        plain = ptk.KeyCurve([key(1.0, 0.0)], weighted=False).to_dict()
        self.assertEqual(self.problems(keys={"ball": {"translateX": plain}}), [])
        (found,) = self.problems(keys={"ball": {"translateX": dict(plain, values=["a"])}})
        self.assertTrue(found.startswith("keys.ball.translateX.values[0]:"), found)

    def test_a_light(self):
        statement = {"type": "SphereLight", "intensity": 2.0, "radius": 0.1}
        entry = ptk.LightTransfer.entry(
            ["rig", "lamp"],
            statement,
            hidden=True,
            samples={"intensity": [(1, 2.0), (9, 4.0)], "color": [(1, (1.0, 0.5, 0.0))]},
        )
        self.assertEqual(self.problems(lights=[entry]), [])
        self.assertEqual(len(self.problems(lights=[dict(entry, watts=40)])), 1)

    def test_a_material(self):
        reading = {
            "name": "wood",
            "family": "pbr",
            "props": {"roughness": 0.5},
            "maps": [{"channel": "baseColor", "file": "C:/t/wood.png"}],
        }
        entry = ptk.MaterialReading.entry(
            reading, files=["C:/t/loose.png"], objects=["box"], shader_type="lambert"
        )
        self.assertEqual(self.problems(materials=[entry], scene_materials=["wood"]), [])
        self.assertEqual(len(self.problems(scene_materials={"wood": ["woodSG"]})), 1)

    def test_a_shot_list(self):
        store = ptk.ShotStore()
        store.define_shot("a", 1, 10, objects=["box"])
        section = ptk.ShotTransfer.encode(
            store.to_dict(),
            channels={"box": {"opacity": {"value": 1.0, "keys": [[1.0, 0.0, "linear"], [9.0, 1.0, "step"]]}}},
            audio=[{"name": "hum", "file": "C:/hum.wav", "start": 1.0, "end": 9.0, "offset": 0.0}],
        )
        self.assertEqual(self.problems(shots=section), [])
        section["channels"]["box"]["opacity"]["tangent"] = "flat"
        self.assertEqual(len(self.problems(shots=section)), 1)

    def test_a_rig_and_what_is_left_of_one(self):
        graph = ptk.RigGraph(
            source={"census": {"pointConstraint": 2}, "linear_unit": "cm"},
            nodes=[ptk.RigNode(id="/a", path="|a"), ptk.RigNode(id="/b", path="|b")],
        )
        plan = ptk.RigPlanner.plan(graph, ptk.RigCapability("there"))
        section = {
            "graph": graph.to_dict(),
            "coverage": graph.coverage(),
            "plan": plan.to_dict(),
            "verify_samples": {"/a": {"1.0": [0.0, 1.0, 2.0]}},
            "verify_axes": {"/a": {"1.0": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]}},
        }
        self.assertEqual(self.problems(rig=section, machinery={"|a": "constraint"}), [])
        self.assertEqual(len(self.problems(machinery={"|a": "mesh"})), 1)

    def test_a_show_hide_is_a_state_or_its_keys(self):
        self.assertEqual(self.problems(visibility={"a": 0, "b": [[1.0, 1.0], [5, 0]]}), [])
        self.assertEqual(len(self.problems(visibility={"a": "hidden"})), 1)


class TestPlanGating(unittest.TestCase):
    """A plan's length is the number of steps that will really run."""

    def setUp(self):
        self.m = HandoffManifest.of({"materials": [{"name": "M"}], "lights": []})

    def test_admits_a_carried_section(self):
        plan = ManifestPlan(self.m).add("materials", "Materials", lambda: None)
        self.assertEqual(plan.labels, ["Materials"])

    def test_drops_an_absent_section(self):
        plan = ManifestPlan(self.m).add("shots", "Shots", lambda: None)
        self.assertEqual(plan.labels, [])

    def test_drops_an_empty_section(self):
        plan = ManifestPlan(self.m).add("lights", "Lights", lambda: None)
        self.assertEqual(plan.labels, [])

    def test_none_section_always_runs(self):
        plan = ManifestPlan(None).add(None, "Import", lambda: None)
        self.assertEqual(plan.labels, ["Import"])

    def test_when_false_drops_a_carried_section(self):
        plan = ManifestPlan(self.m).add("materials", "Materials", lambda: None, when=False)
        self.assertEqual(plan.labels, [])

    def test_gates_are_and_not_or(self):
        plan = ManifestPlan(self.m).add("shots", "Shots", lambda: None, when=True)
        self.assertEqual(
            plan.labels, [], "a when=True must not resurrect an absent section"
        )

    def test_a_malformed_manifest_admits_nothing_section_driven(self):
        plan = ManifestPlan("not a mapping").add("materials", "Materials", lambda: None)
        self.assertEqual(plan.labels, [])

    def test_add_chains(self):
        plan = ManifestPlan(self.m).add(None, "A", lambda: None).add(None, "B", lambda: None)
        self.assertEqual(plan.labels, ["A", "B"])


class TestPlanRun(unittest.TestCase):
    """Order, results, progress and cancellation."""

    def test_runs_in_order_and_returns_results(self):
        seen = []
        plan = ManifestPlan()
        plan.add(None, "A", lambda: seen.append("a") or "ra")
        plan.add(None, "B", lambda: seen.append("b") or "rb")
        self.assertEqual(plan.run(), ["ra", "rb"])
        self.assertEqual(seen, ["a", "b"])

    def test_progress_counts_only_admitted_steps(self):
        m = HandoffManifest.of({"materials": []})
        ticks = []
        plan = ManifestPlan(m)
        plan.add(None, "A", lambda: None)
        plan.add("materials", "Dropped", lambda: None)
        plan.add(None, "B", lambda: None)
        plan.run(progress=lambda d, t, x: ticks.append((d, t, x)), done_label="Done")
        self.assertEqual(ticks, [(0, 2, "A"), (1, 2, "B"), (2, 2, "Done")])

    def test_no_final_report_without_a_done_label(self):
        ticks = []
        ManifestPlan().add(None, "A", lambda: None).run(
            progress=lambda d, t, x: ticks.append(x)
        )
        self.assertEqual(ticks, ["A"])

    def test_false_from_progress_stops_before_the_step(self):
        ran = []
        plan = ManifestPlan()
        plan.add(None, "A", lambda: ran.append("a"))
        plan.add(None, "B", lambda: ran.append("b"))
        with self.assertRaises(ptk.OperationCancelled):
            plan.run(progress=lambda d, t, x: x != "B")
        self.assertEqual(
            ran, ["a"], "what already applied stays; the stopped step never ran"
        )

    def test_the_final_report_cannot_cancel_a_finished_run(self):
        """Every step has already run, so a stop request there has nothing left
        to stop -- raising would fail a run that actually succeeded."""
        ran = []
        plan = ManifestPlan()
        plan.add(None, "A", lambda: ran.append("a"))
        # False on every call, including the last one.
        plan.run(progress=lambda d, t, x: x == "A", done_label="Done")
        self.assertEqual(ran, ["a"])

    def test_cancel_message_uses_the_prefix(self):
        plan = ManifestPlan(cancel_prefix="Import stopped before")
        plan.add(None, "Rebuilding shots", lambda: None)
        with self.assertRaises(ptk.OperationCancelled) as cm:
            plan.run(progress=lambda d, t, x: False)
        self.assertEqual(str(cm.exception), "Import stopped before: Rebuilding shots")


class TestPlanErrorPolicy(unittest.TestCase):
    """Loud by default; quiet only where the author said so."""

    @staticmethod
    def _boom():
        raise RuntimeError("nope")

    def test_a_step_raises_by_default(self):
        plan = ManifestPlan(on_error=lambda label, e: None)
        plan.add(None, "Structural", self._boom)
        with self.assertRaises(RuntimeError):
            plan.run()

    def test_best_effort_is_reported_and_the_run_continues(self):
        failures, ran = [], []
        plan = ManifestPlan(on_error=lambda label, e: failures.append((label, str(e))))
        plan.add(None, "Fidelity", self._boom, best_effort=True)

        def after():
            ran.append("after")
            return "after"

        plan.add(None, "After", after)
        self.assertEqual(plan.run(), [None, "after"])
        self.assertEqual(failures, [("Fidelity", "nope")])
        self.assertEqual(ran, ["after"])

    def test_best_effort_without_a_handler_still_raises(self):
        plan = ManifestPlan()
        plan.add(None, "Fidelity", self._boom, best_effort=True)
        with self.assertRaises(RuntimeError):
            plan.run()

    def test_best_effort_never_swallows_a_stop_request(self):
        def stop():
            raise ptk.OperationCancelled("stop")

        seen = []
        plan = ManifestPlan(on_error=lambda label, e: seen.append(label))
        plan.add(None, "Fidelity", stop, best_effort=True)
        with self.assertRaises(ptk.OperationCancelled):
            plan.run()
        self.assertEqual(seen, [], "a cancel outranks any step's error policy")


class TestPlanOrder(unittest.TestCase):
    """A plan made with an order runs each step in its stage's place."""

    def test_each_step_runs_in_its_stages_place_whatever_its_add_order(self):
        seen = []
        plan = ManifestPlan(order=("a", "b", "c"))
        plan.add(None, "C", lambda: seen.append("c"), stage="c")
        plan.add(None, "A", lambda: seen.append("a"), stage="a")
        plan.add(None, "B", lambda: seen.append("b"), stage="b")
        self.assertEqual(plan.labels, ["A", "B", "C"])
        plan.run()
        self.assertEqual(seen, ["a", "b", "c"])

    def test_steps_sharing_a_stage_keep_their_add_order(self):
        plan = ManifestPlan(order=("a", "b"))
        plan.add(None, "B1", lambda: None, stage="b")
        plan.add(None, "A1", lambda: None, stage="a")
        plan.add(None, "B2", lambda: None, stage="b")
        plan.add(None, "A2", lambda: None, stage="a")
        self.assertEqual(plan.labels, ["A1", "A2", "B1", "B2"])

    def test_an_ordered_plan_refuses_a_step_with_no_stage_or_one_outside_it(self):
        plan = ManifestPlan(order=("a",))
        with self.assertRaises(ValueError):
            plan.add(None, "Unplaced", lambda: None)
        with self.assertRaises(ValueError):
            plan.add(None, "Elsewhere", lambda: None, stage="z", when=False)

    def test_a_plan_with_no_order_refuses_a_stage(self):
        with self.assertRaises(ValueError):
            ManifestPlan().add(None, "A", lambda: None, stage="a")

    def test_a_hand_off_lands_in_one_order_whoever_receives_it(self):
        plan = HandoffManifest.plan(HandoffManifest.of({"rig": {"graph": {}}, "lights": [{}]}))
        plan.add("rig", "Building the rig", lambda: None, stage="rig")
        plan.add("lights", "Rebuilding lights", lambda: None, stage="lights")
        plan.add(None, "Importing", lambda: None, stage="import")
        self.assertEqual(plan.labels, ["Importing", "Rebuilding lights", "Building the rig"])

    def test_landing_puts_each_stage_after_what_it_reads(self):
        at = HandoffManifest.LANDING.index
        # the rig reads the clock, the final nodes and the attribute keys
        self.assertLess(at("clock"), at("rig"))
        self.assertLess(at("lights"), at("rig"))
        self.assertLess(at("channels"), at("rig"))
        # the apparatus and the keys go once the rig is built; records name what is left
        self.assertLess(at("rig"), at("machinery"))
        self.assertLess(at("machinery"), at("keys"))
        self.assertLess(at("keys"), at("records"))
        self.assertEqual(HandoffManifest.LANDING[-1], "records")


class TestPublicSurface(unittest.TestCase):
    """Both names are reachable the way consumers import them."""

    def test_exported_from_the_package_root(self):
        self.assertIs(ptk.HandoffManifest, HandoffManifest)
        self.assertIs(ptk.ManifestPlan, ManifestPlan)


if __name__ == "__main__":
    unittest.main(verbosity=2)

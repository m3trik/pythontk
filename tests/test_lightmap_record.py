#!/usr/bin/python
# coding=utf-8
"""``LightmapRecord``: the ``lightmaps`` record's model, written in one shape.

Both hosts' bakers publish the record and every reader takes it (the GLB
build, an engine's importer), so its shape is declared once. Version 4
(2026-12-05) is in the frame: every length in meters, +Y up, no
``unit_scale``; it carries no light list (the highlight pass takes the
export's lights in memory) and its probe names the environment-only map
beside the lit one. A reader reads that version alone.
"""

import copy
import unittest

from pythontk import LightmapRecord, SceneRecords

OBJECTS = [
    {
        "name": "room",
        "hierarchy": ["ROOM", "room"],
        "map": "room_Lightmap.exr",
        "scaleOffset": [1, 1, 0, 0],
    }
]


class TestPayload(unittest.TestCase):
    """What a producer publishes (:meth:`LightmapRecord.payload`)."""

    def test_nothing_baked_is_no_record(self):
        self.assertIsNone(LightmapRecord.payload([]))
        self.assertIsNone(LightmapRecord.payload(None, probe={"map": "p.exr"}))

    def test_an_entry_states_what_its_shape_declares_and_no_more(self):
        """An object's level is its material's in the GLB block, not the
        entry's: a producer's ``intensity`` (stated until 2026-10-20) is left
        out, and the cut warned -- its drift said, never shipped."""
        with self.assertLogs(
            "pythontk.core_utils.engines.scene_export", level="WARNING"
        ) as logs:
            record = LightmapRecord.payload([dict(OBJECTS[0], intensity=1.0)])
        self.assertEqual(record["objects"], OBJECTS)
        self.assertIn("objects[].intensity", "\n".join(logs.output))

    def test_an_entry_names_no_uv_set_the_contract_reads_the_second(self):
        """Version 3 (2026-11-07): every map is read through the second UV set
        (index 1), where an engine reads a lightmap, so an entry names
        none -- a producer's ``uvIndex`` is left out and the cut warned -- and
        the record's contract states the set (a producer whose set sits
        elsewhere refuses to publish: ``LightmapRecord.check_uv_sets``)."""
        from pythontk.core_utils.engines.scene_export.lightmap_record import (
            LightmapEntry,
        )

        self.assertNotIn("uvIndex", LightmapEntry.json_schema()["properties"])
        with self.assertLogs(
            "pythontk.core_utils.engines.scene_export", level="WARNING"
        ) as logs:
            record = LightmapRecord.payload([dict(OBJECTS[0], uvIndex=1)])
        self.assertEqual(record["objects"], OBJECTS)
        self.assertIn("objects[].uvIndex", "\n".join(logs.output))
        self.assertEqual(LightmapRecord.UV_SET, 1)
        self.assertIn("second UV set (index 1)", SceneRecords.LIGHTMAPS.assembly)

    def test_a_uv_set_off_the_second_slot_is_refused_with_its_fix(self):
        """``check_uv_sets``: the one refusal both hosts' producers raise --
        each object whose lightmap set sits elsewhere named with its set and
        slot, and the host's fix -- and nothing for sets in the second slot."""
        LightmapRecord.check_uv_sets([("crate", "lightmap", 1)], fix="Move it.")
        with self.assertRaises(LightmapRecord.UvSetRefused) as caught:
            LightmapRecord.check_uv_sets(
                [("crate", "lightmap", 1), ("wall", "UV2", 2), ("door", "lm", 0)],
                fix="Re-run create_lightmap_uvs on them.",
            )
        text = str(caught.exception)
        self.assertIsInstance(caught.exception, ValueError)
        for part in (
            "second UV set (index 1)",
            "wall ('UV2' at index 2)",
            "door ('lm' at index 0)",
            "Re-run create_lightmap_uvs on them.",
        ):
            with self.subTest(part=part):
                self.assertIn(part, text)
        self.assertNotIn("crate", text)

    def test_a_committed_set_gone_since_the_bake_is_refused(self):
        """A set renamed or removed since the bake (index ``None``) is where
        the second slot may hold another set: refused like one elsewhere,
        never published on faith (it was a warning). Added: 2026-11-07"""
        with self.assertRaises(LightmapRecord.UvSetRefused) as caught:
            LightmapRecord.check_uv_sets(
                [("wall", "lightmap", None)], fix="Bake again."
            )
        text = str(caught.exception)
        self.assertIn("wall ('lightmap', which it no longer has)", text)
        self.assertIn("Bake again.", text)

    def test_an_exports_producer_notes_its_refusal(self):
        """An export's producer says a refusal on its context's notes
        (``note=ctx.note``) and publishes none, so the delivered record is
        cleared -- a raise was caught as a failed producer and the stale
        stored record shipped. Logged by the snapshot, once: not here too.
        Added: 2026-11-07"""
        import logging

        host = logging.getLogger("test_lightmap_record.export_note")
        notes = []

        def refused():
            LightmapRecord.check_uv_sets([("wall", "UV2", 2)], fix="Move it.")

        with self.assertNoLogs(host, level="WARNING"):
            self.assertIsNone(
                LightmapRecord.unless_refused(refused, host, note=notes.append)
            )
        self.assertEqual(len(notes), 1, notes)
        self.assertIn("wall ('UV2' at index 2)", notes[0])
        self.assertIn("Move it.", notes[0])

    def test_an_authoring_publish_ships_no_refused_record(self):
        """``unless_refused``: what a bake's or a revert's publish ships -- the
        record built, or none when it is refused, the refusal said on the
        host's logger -- so the work that published goes on and no write
        carries a record that reads a map through the wrong UVs. Anything
        else a build raises is no refusal and propagates."""
        import logging

        host = logging.getLogger("test_lightmap_record.unless_refused")

        def refused():
            LightmapRecord.check_uv_sets([("wall", "UV2", 2)], fix="Move it.")

        self.assertEqual(LightmapRecord.unless_refused(lambda: "record", host), "record")
        with self.assertLogs(host, level="WARNING") as logs:
            self.assertIsNone(LightmapRecord.unless_refused(refused, host))
        self.assertIn("wall ('UV2' at index 2)", logs.output[0])
        with self.assertRaises(KeyError):
            LightmapRecord.unless_refused(lambda: {}["x"], host)

    def test_the_record_is_stamped_with_its_declared_version(self):
        record = LightmapRecord.payload(OBJECTS)
        self.assertEqual(record["version"], SceneRecords.LIGHTMAPS.version)
        self.assertEqual(SceneRecords.LIGHTMAPS.version, 5)
        self.assertEqual(record["objects"], OBJECTS)
        self.assertNotIn("unit_scale", record)
        self.assertNotIn("probe", record)
        self.assertNotIn("lights", record)

    def test_every_length_is_meters_in_the_frame(self):
        """Version 4 (2026-12-05) is in the frame: the probe's position and
        box are meters, +Y up, and the record states no unit. A producer
        hands its lengths in its own unit with *unit_scale* (meters per unit)
        and the payload states them in meters; its axes are its own to turn
        upright. Added: 2026-12-05"""
        spec = SceneRecords.LIGHTMAPS
        self.assertTrue(spec.in_frame)
        self.assertEqual(spec.outside_frame, "")
        record = LightmapRecord.payload(
            OBJECTS,
            probe={
                "map": "room_Probe.exr",
                "position": [0, 150, 0],
                "box": [[-200, 0, -300], [200, 280, 300]],
                "unit_scale": 0.01,
            },
            unit_scale=0.01,
        )
        self.assertNotIn("unit_scale", record)
        self.assertNotIn("unit_scale", record["probe"])
        self.assertEqual(record["probe"]["position"], [0.0, 1.5, 0.0])
        self.assertEqual(
            record["probe"]["box"],
            {"min": [-2.0, 0.0, -3.0], "max": [2.0, 2.8, 3.0]},
        )
        self.assertNotIn("unit_scale", LightmapRecord.json_schema()["properties"])
        self.assertNotIn("unit_scale", spec.assembly_for())
        self.assertNotIn("unit_scale", spec.description)

    def test_lengths_default_to_meters(self):
        record = LightmapRecord.payload(
            OBJECTS, probe={"map": "p.hdr", "position": [0, 1.5, 0]}
        )
        self.assertEqual(record["probe"]["position"], [0.0, 1.5, 0.0])

    def test_a_probe_needs_a_unit_it_can_measure(self):
        for unit in (None, 0, -1.0, "cm"):
            with self.subTest(unit=unit):
                with self.assertRaises(ValueError):
                    LightmapRecord.payload(
                        OBJECTS, probe={"map": "p.exr"}, unit_scale=unit
                    )

    def test_the_record_carries_no_light_list(self):
        """Version 4 drops ``lights``: the highlight pass takes the export's
        lights in memory (``MeshConvert.drawn_lights``), so no record of ours
        states a light outside UsdLux's terms. Added: 2026-12-05"""
        import pythontk.core_utils.engines.scene_export.lightmap_record as module

        self.assertNotIn("lights", LightmapRecord.json_schema()["properties"])
        self.assertFalse(hasattr(module, "LightmapBakedLight"))
        with self.assertRaises(TypeError):
            LightmapRecord.payload(OBJECTS, lights=[{"type": "point"}])
        with self.assertLogs(
            "pythontk.core_utils.engines.scene_export", level="WARNING"
        ) as logs:
            pruned = SceneRecords.LIGHTMAPS.make(
                {"objects": OBJECTS, "lights": [{"type": "point"}]}
            ).payload
        self.assertNotIn("lights", pruned)
        self.assertIn("lights", "\n".join(logs.output))

    def test_the_probe_names_its_environment_beside_the_lit_map(self):
        """Once the highlight pass draws the bake's lights into the probe,
        the record names both images: ``map`` the probe with them drawn in,
        ``environment`` the probe before they were -- what a relight builds
        on (``LookCapture``), never derived by subtracting the lights again.
        An undrawn probe names no environment: its map is one. Added:
        2026-12-05"""
        from pythontk.core_utils.engines.scene_export.lightmap_record import (
            LightmapProbe,
        )

        drawn = {
            "map": "room_Probe_Lights.exr",
            "environment": "room_Probe.exr",
            "position": [0, 1, 0],
            "box": None,
            "highlights": [
                {"map": "room_Probe_Highlight1.exr", "objects": [OBJECTS[0]]}
            ],
        }
        record = LightmapRecord.payload(OBJECTS, probe=drawn)
        self.assertEqual(record["probe"]["environment"], "room_Probe.exr")
        self.assertEqual(record["probe"]["map"], "room_Probe_Lights.exr")
        self.assertEqual(SceneRecords.problems(SceneRecords.LIGHTMAPS, record), [])
        (field,) = [f for f in LightmapProbe.describe() if f.name == "environment"]
        self.assertFalse(field.required)
        self.assertIn("before", field.help)

    def test_the_probe_box_is_min_and_max(self):
        """``[min, max]`` points arrive as the GLB carries them: ``{min, max}``."""
        for box in ([[-1, 0, -1], [1, 2, 1]], {"min": [-1, 0, -1], "max": [1, 2, 1]}):
            with self.subTest(box=box):
                record = LightmapRecord.payload(
                    OBJECTS,
                    probe={"map": "p.exr", "position": [0, 1, 0], "box": box},
                )
                self.assertEqual(
                    record["probe"]["box"],
                    {"min": [-1.0, 0.0, -1.0], "max": [1.0, 2.0, 1.0]},
                )

    def test_a_negative_zero_reads_as_zero(self):
        record = LightmapRecord.payload(
            OBJECTS, probe={"map": "p.exr", "position": [-0.0, 2.0, 0.0]}
        )
        self.assertEqual(str(record["probe"]["position"][0]), "0.0")

    def test_the_callers_entries_are_not_changed(self):
        probe = {
            "map": "p.exr",
            "position": [0, 100, 0],
            "box": [[0, 0, 0], [100, 100, 100]],
            "unit_scale": 0.01,
        }
        before = copy.deepcopy((OBJECTS, probe))
        LightmapRecord.payload(OBJECTS, probe=probe, unit_scale=0.01)
        self.assertEqual((OBJECTS, probe), before)


class TestCurrent(unittest.TestCase):
    """What a reader reads: the current schema alone
    (``SceneRecords.LIGHTMAPS.is_current``). A record of any other version --
    an older one too -- is refused rather than read through a branch for its
    shape; the cure is a re-export."""

    def test_what_a_producer_publishes_is_current(self):
        record = LightmapRecord.payload(
            OBJECTS, probe={"map": "p.exr", "position": [0, 1, 0]}
        )
        self.assertTrue(SceneRecords.LIGHTMAPS.is_current(record))

    def test_a_past_version_is_refused_naming_the_release_that_writes_the_read_one(self):
        """Rule 6 (scene data design): a delivered file is regenerated from
        its scene, so a past version is refused with "export the delivery
        again with <package> <version> or later", naming the release whose
        writer writes the version the reader reads. Added: 2026-12-05"""
        spec = SceneRecords.LIGHTMAPS
        self.assertEqual(spec.since, "pythontk 0.33.0")
        v3 = {
            "version": 3,
            "unit_scale": 0.01,
            "objects": OBJECTS,
            "probe": {"map": "p.hdr", "position": [0, 150, 0], "box": None},
            "lights": [{"type": "point", "position": [0, 300, 0]}],
        }
        record, refusal = SceneRecords.accepted(spec, v3)
        self.assertIsNone(record)
        self.assertIn("is version 3 and this reads version 5 only", refusal)
        self.assertTrue(
            refusal.endswith("export the delivery again with pythontk 0.33.0 or later"),
            refusal,
        )

    def test_every_other_version_is_refused(self):
        current = SceneRecords.LIGHTMAPS.version
        for version in (current - 1, current + 1, str(current), None):
            with self.subTest(version=version):
                record = {"version": version, "objects": OBJECTS}
                self.assertFalse(SceneRecords.LIGHTMAPS.is_current(record))
        for record in ({"objects": OBJECTS}, None, ["not", "a", "record"]):
            with self.subTest(record=record):
                self.assertFalse(SceneRecords.LIGHTMAPS.is_current(record))


class TestBox(unittest.TestCase):
    """:meth:`LightmapRecord.box`: either spelling of a box, as ``{min, max}``."""

    def test_either_spelling_reads_as_min_and_max(self):
        want = {"min": [-1.0, 0.0, -1.0], "max": [1.0, 2.0, 1.0]}
        self.assertEqual(LightmapRecord.box([[-1, 0, -1], [1, 2, 1]]), want)
        self.assertEqual(LightmapRecord.box(((-1, 0, -1), (1, 2, 1))), want)
        self.assertEqual(
            LightmapRecord.box({"min": [-1, 0, -1], "max": [1, 2, 1]}), want
        )

    def test_an_open_scene_or_a_malformed_box_has_none(self):
        for box in (
            None,
            [],
            [[0, 0, 0]],
            [[0, 0], [1, 1]],
            [[0, 0, "x"], [1, 1, 1]],
            {"min": [0, 0, 0]},
            "box",
        ):
            with self.subTest(box=box):
                self.assertIsNone(LightmapRecord.box(box))

    def test_a_negative_zero_corner_reads_as_zero(self):
        box = LightmapRecord.box([[-0.0, 0.0, -0.0], [1, 1, 1]])
        self.assertEqual([str(c) for c in box["min"]], ["0.0", "0.0", "0.0"])


def _descriptions(node):
    """Every ``description`` in a JSON Schema *node*, at any depth."""
    if isinstance(node, dict):
        found = (
            [node["description"]] if isinstance(node.get("description"), str) else []
        )
        for value in node.values():
            found += _descriptions(value)
        return found
    if isinstance(node, list):
        return [d for value in node for d in _descriptions(value)]
    return []


class TestTheTextSaysEachThingOnce(unittest.TestCase):
    """The reference generated from this declaration (``deliverable_format.md``,
    the schema, each reader's types) states each rule once, where it belongs:
    a reading rule in the record's assembly, which rides in the file, and in
    each field's help what the field holds. Measured 2026-11-07: "a reader
    lights none of 'lights' while a probe is present" four times, the
    highlight copies' meaning three, the second UV set in four wordings.
    Added: 2026-11-07"""

    @staticmethod
    def _text():
        spec = SceneRecords.LIGHTMAPS
        return " ".join(
            [spec.description, spec.assembly_for()]
            + _descriptions(LightmapRecord.json_schema())
        )

    def test_each_rule_is_stated_once(self):
        text = self._text()
        for phrase in (
            "UV set",
            "in the probe's place",
            "one copy at most",
            "box projection shows them",
            "before the bake's lights",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(text.count(phrase), 1, phrase)
        self.assertIn("second UV set (index 1)", SceneRecords.LIGHTMAPS.assembly)

    def test_no_generated_reader_is_told_of_a_field_it_does_not_hold(self):
        """Each reader's types leave out the extensions another reader is
        served ('probe.highlights' and 'probe.environment' are one reader's), so no help
        a reader's types keep names a field they drop: a generated
        ``Probe.map`` doc named both. Added: 2026-11-07"""
        whole = LightmapRecord.json_schema()

        def keys(node):
            if isinstance(node, dict):
                out = set(node.get("properties", {}))
                for value in node.values():
                    out |= keys(value)
                return out
            if isinstance(node, list):
                return set().union(*(keys(v) for v in node)) if node else set()
            return set()

        narrowed = 0
        for reader in SceneRecords.LIGHTMAPS.consumers:
            view = LightmapRecord.json_schema(reader=reader)
            dropped = keys(whole) - keys(view)
            narrowed += bool(dropped)
            for help_text in _descriptions(view):
                for name in dropped:
                    with self.subTest(reader=reader, name=name, help=help_text[:50]):
                        self.assertNotIn(f"'{name}'", help_text)
        self.assertTrue(narrowed, "some reader's types leave an extension out")

    def test_the_occlusion_rule_is_the_producers_alone(self):
        """A material only lightmapped objects wear ships without its occlusion
        map; a shared one keeps it, warned: the producer's rule, stated where
        the materials record states occlusion -- no reader applies one, and
        the lightmaps' assembly no longer says the material stays as
        authored. Added: 2026-11-07"""
        from pythontk.core_utils.engines.scene_export.material_record import (
            MaterialOcclusionTextureInfo,
        )

        doc = " ".join(MaterialOcclusionTextureInfo.__doc__.split())
        self.assertNotIn("takes none", doc)
        for part in ("only lightmapped objects wear", "keeps it", "no reader"):
            with self.subTest(part=part):
                self.assertIn(part, doc)
        assembly = SceneRecords.LIGHTMAPS.assembly_for()
        self.assertNotIn("as authored", assembly)
        self.assertNotIn("lightmappedMaterials", assembly)


if __name__ == "__main__":
    unittest.main()

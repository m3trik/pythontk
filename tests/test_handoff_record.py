#!/usr/bin/python
# coding=utf-8
"""``HandoffRecord``: how a deliverable states itself, declared once for every carrier.

The note rides every carrier under the same keys -- ``version``,
``instructions``, ``assembly``, ``records``, ``left_out`` and ``extras`` -- and
names the
approved scene's parts alike on each, each record by its one key, so an FBX
and the GLB built from it line up row by row, the address alone differing. A
carrier's writer says only which records its file holds
(:meth:`HandoffRecord.block`).
"""

import copy
import json
import logging
import unittest

from pythontk import HandoffBlock, HandoffCarrier, HandoffRecord, SceneRecords
from pythontk.core_utils.engines.scene_export.scene_records import Clause

LIGHTING = ["environment", "key_light", "lightmapped_materials", "renderer"]
#: The lighting rows of a file without lightmaps: no lightmapped material.
UNLIT = ["environment", "key_light", "renderer"]


def _parts(rows):
    return [row["part"] for row in rows]


class TestIdentity(unittest.TestCase):
    def test_the_block_is_its_records(self):
        """The key it rides under and its schema version are the handoff
        record's, on every carrier."""
        self.assertEqual(HandoffRecord.KEY, SceneRecords.HANDOFF.key)
        self.assertEqual(HandoffRecord.KEY, "handoff")
        self.assertEqual(HandoffRecord.VERSION, SceneRecords.HANDOFF.version)
        self.assertEqual(HandoffRecord.VERSION, 4)

    def test_each_carrier_is_declared_once(self):
        self.assertEqual(set(HandoffRecord.CARRIERS), {"fbx", "glb", "usd"})
        for name, carrier in HandoffRecord.CARRIERS.items():
            with self.subTest(carrier=name):
                self.assertIsInstance(carrier, HandoffCarrier)
                self.assertIs(HandoffRecord.carrier(name), carrier)
        with self.assertRaises(ValueError):
            HandoffRecord.carrier("usdz")
        self.assertFalse(HandoffRecord.CARRIERS["fbx"].blocks, "the records themselves")
        self.assertTrue(HandoffRecord.CARRIERS["glb"].blocks, "each record's block")
        self.assertFalse(HandoffRecord.CARRIERS["usd"].blocks, "the records themselves, as JSON text")

    def test_no_carrier_states_the_probes_highlight_copies(self):
        """Lightmaps v3 (2026-11-07): the copies are the lightmaps row's on
        every carrier, so the per-carrier seam that said them -- always empty
        since -- is gone, and no lighting row holds a clause that renders
        nothing. Added: 2026-11-07"""
        import dataclasses

        self.assertNotIn(
            "highlights", {f.name for f in dataclasses.fields(HandoffCarrier)}
        )
        for row in HandoffRecord._LIGHTING_ROWS:
            for clause in row.get("clauses", ()):
                with self.subTest(part=row["part"], text=clause.text[:40]):
                    self.assertNotIn("{highlights}", clause.text)

    def test_a_record_has_one_key_on_every_carrier(self):
        """One name per record across both files (2026-10-20): each carrier
        addresses a record by its key on the node both hold it on, named
        ``data_export`` (the GLB's too since 2026-12-05)."""
        fbx, glb = HandoffRecord.CARRIERS["fbx"], HandoffRecord.CARRIERS["glb"]
        for spec in SceneRecords.deliverable():
            with self.subTest(record=spec.key):
                self.assertEqual(fbx.address(spec.key), f"data_export.{spec.key}")
                self.assertEqual(glb.address(spec.key), f"data_export.{spec.key}")
        self.assertEqual(glb.address(SceneRecords.LIGHTMAPS.key), "data_export.lightmaps")
        self.assertEqual(fbx.address(SceneRecords.SHOTS.key), "data_export.animation")


class TestBlock(unittest.TestCase):
    def test_the_fundamentals_at_the_top_and_the_rest_under_extras(self):
        """What a reader must read at the top, ``extras`` holding only where
        the file came from -- empty entries dropped, and no ``extras`` at all
        for no source."""
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                block = HandoffRecord.block(
                    carrier, [], source={"application": "maya", "scene": None}
                )
                self.assertEqual(
                    set(block),
                    {"version", "instructions", "assembly", "records", "left_out", "extras"},
                )
                self.assertEqual(block["version"], HandoffRecord.VERSION)
                self.assertEqual(block["extras"], {"source": {"application": "maya"}})
                self.assertEqual(
                    block["instructions"], HandoffRecord.instructions(carrier)
                )
                self.assertNotIn("extras", HandoffRecord.block(carrier, []))

    def test_a_block_whose_records_are_not_known_yet_keeps_them_whole(self):
        """``held`` ``None``: the records are not known yet -- a GLB's note is
        written before its passes add their records. The note names no record
        row and states the lighting rows whole, for the step that knows the
        records (``MeshConvert._finish_glb_handoff``) to name them.
        Added: 2026-10-20"""
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                first = HandoffRecord.block(carrier, None, {"application": "maya"})
                self.assertEqual(first["records"], {})
                # Each of the carrier's own rows whole: its spec with every
                # clause, and only the keys a row is written with.
                own = [
                    {
                        "part": row["part"],
                        "data": list(row["data"]),
                        "spec": Clause.join(row["spec"], row.get("clauses", ())),
                    }
                    for row in HandoffRecord.carrier(carrier).own
                ]
                self.assertEqual(
                    first["assembly"], own + HandoffRecord.lighting(carrier, None)
                )
                self.assertEqual(_parts(first["assembly"])[len(own) :], LIGHTING)

    def test_the_block_is_json(self):
        block = HandoffRecord.block(
            "fbx", [SceneRecords.LIGHTMAPS.key], source={"application": "maya"}
        )
        self.assertEqual(json.loads(json.dumps(block)), block)

    def test_a_block_whose_records_are_not_known_yet_is_json(self):
        """REGRESSION (2026-10-24): ``held`` ``None`` returned the carrier's
        own rows raw, so the GLB's ``materials`` row kept its ``clauses`` --
        ``Clause`` objects -- and ``json.dumps`` of the block raised
        TypeError. Each own row is filled as a known file's is, every clause
        joined into its ``spec``."""
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                block = HandoffRecord.block(carrier, None)
                self.assertEqual(json.loads(json.dumps(block)), block)
                for row in block["assembly"]:
                    self.assertEqual(set(row), {"part", "data", "spec"})

    def test_a_source_is_written_as_its_declared_shape(self):
        """``extras.source`` states only what ``HandoffSource`` declares, each
        value a string, empties left out -- and no source at all without the
        application it is stated by: whatever a writer hands over, the block
        is one its shape admits. Added: 2026-10-20"""
        odd = {
            "application": "maya",
            "version": 2025,
            "scene": None,
            "user": "me",
            "build": "",
        }
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                block = HandoffRecord.block(carrier, [], odd)
                self.assertEqual(
                    block["extras"],
                    {"source": {"application": "maya", "version": "2025"}},
                )
                self.assertEqual(SceneRecords.problems(SceneRecords.HANDOFF, block), [])
                nameless = HandoffRecord.block(carrier, [], {"scene": "room.ma"})
                self.assertNotIn("extras", nameless)
                self.assertEqual(
                    SceneRecords.problems(SceneRecords.HANDOFF, nameless), []
                )

    def test_every_block_written_is_its_declared_shape(self):
        """What :meth:`HandoffRecord.block` writes is the handoff record's
        declared shape (``HandoffBlock``) on every carrier -- holding records
        or none, with a source or without -- the shape every reader holds it
        to (``SceneRecords.problems``). Added: 2026-10-20"""
        self.assertIs(SceneRecords.shape(SceneRecords.HANDOFF), HandoffBlock)
        held = [SceneRecords.LIGHTMAPS.key, SceneRecords.SHOTS.key]
        source = {"application": "maya", "version": "2025", "scene": "room.ma"}
        for carrier in HandoffRecord.CARRIERS:
            for records, given in (([], None), (held, source)):
                with self.subTest(carrier=carrier, held=bool(records)):
                    block = HandoffRecord.block(carrier, records, given)
                    self.assertEqual(
                        SceneRecords.problems(SceneRecords.HANDOFF, block), []
                    )


class TestInstructions(unittest.TestCase):
    """The reading contract, composed per carrier from the shared text."""

    def test_composed_from_the_carriers_opening_the_shared_rules_and_the_check(self):
        for name, carrier in HandoffRecord.CARRIERS.items():
            with self.subTest(carrier=name):
                text = HandoffRecord.instructions(name)
                self.assertTrue(text.startswith(carrier.intro))
                self.assertTrue(
                    text.endswith("Check 'version' against the schema you expect.")
                )
                self.assertIn(carrier.addresses, text)
                self.assertIn("under 'extras'", text)
                self.assertIn("'source'", text)
                if carrier.rules:
                    self.assertIn(carrier.rules, text)
                # Each part's meaning is its row's: the text names no record,
                # so one added later is described with no edit here.
                self.assertNotIn("'reads'", text)
                self.assertNotIn("lightmapInfo", text)
                for spec in SceneRecords.deliverable():
                    if spec is not SceneRecords.HANDOFF:
                        self.assertNotIn(carrier.address(spec.key), text)

    def test_the_fbx_says_which_carrier_wins_and_how_names_join(self):
        """An assembly ships a referenced module's carrier beside the scene's
        own, as that module was last exported alone; both readers here prefer
        the scene's own node per record and join file names without case."""
        text = HandoffRecord.instructions("fbx")
        self.assertIn("named exactly 'data_export' at the root of the file", text)
        self.assertIn("one under a group", text)
        self.assertIn("counts only where the scene's own node has none", text)
        self.assertIn(
            f"a '{HandoffRecord.KEY}' there describes that module, not this file", text
        )
        self.assertIn("FILE NAME", text)
        self.assertIn("without regard to case", text)
        self.assertIn("where the file holds no copy", text)

    def test_the_fbx_says_the_files_its_records_name_are_embedded(self):
        """The load-bearing sentence. An FBX embeds what its MATERIALS
        reference, and a lighting-only bake leaves its map unwired so the
        authored material survives: the maps a record names were the one part
        of a deliverable that did not travel with it (measured on a delivered
        room, 23.0 MB of a 23.5 MB file was material textures and none of it
        the lightmap), and the block said they were "supplied separately".
        Since 2026-10-05 every deliverable embeds each file a record names, so
        the text says a name joins to the copy INSIDE the file -- and, as it
        rides every carrier-bearing write while only a delivering writer
        embeds, what it joins to otherwise."""
        text = HandoffRecord.instructions("fbx")
        self.assertIn("a delivered file embeds each as media of its own", text)
        self.assertIn("join token", text)
        # What each named file is -- a lightmap wired to no material, the
        # probe's image media no material uses -- is its own row's, so a file
        # holding neither is told of neither.
        self.assertNotIn("probe", text)
        self.assertIn("wired to no material", SceneRecords.LIGHTMAPS.assembly)
        probe = HandoffRecord.lighting(
            "fbx", {SceneRecords.LIGHTMAPS.key: {"probe": {"map": "p.exr"}}}
        )
        self.assertIn("media no material uses", " ".join(r["spec"] for r in probe))
        self.assertNotIn("supplied separately", text)
        self.assertNotIn("NOT embedded", text)
        self.assertNotIn("named by 'asset'", text, "no asset key is carried")
        # The bake commits a non-1.0 intensity INTO the texels -- both readers
        # apply the map as stored -- so a reader told it is a multiplier
        # "restoring the bake's range" would apply it twice.
        row = SceneRecords.LIGHTMAPS.assembly
        for field in ("'scaleOffset'", "second UV set (index 1)", "applied as stored"):
            with self.subTest(field=field):
                self.assertIn(field, row)
        self.assertNotIn("restoring the bake's range", text + row)

    def test_the_usd_names_its_prim_and_its_packages_files(self):
        """A USD delivery carried the FBX's block until 2026-12-05: it sent a
        reader after user properties on nodes and media embedded as an FBX's
        Video objects, which a package has neither of (the reader the FBX's
        GLB address once sent away dropped the environment, 2026-10-14)."""
        text = HandoffRecord.instructions("usd")
        for said in (
            "the prim named 'data_export'",
            "'userProperties:<key>'",
            "the package holds",
            "FILE NAME",
            "without regard to case",
            "metersPerUnit",
        ):
            with self.subTest(said=said):
                self.assertIn(said, text)
        for unsaid in ("Video", "embeds", "user properties on nodes", "extras."):
            with self.subTest(unsaid=unsaid):
                self.assertNotIn(unsaid, text)
        rows = {r["part"]: r["spec"] for r in HandoffRecord.lighting("usd")}
        self.assertIn("data_export.userProperties:lightmaps.probe", rows["environment"])
        self.assertIn("both in meters", rows["environment"])
        self.assertIn("the package holds", rows["environment"])
        self.assertIn("1, the map applied as stored", rows["lightmapped_materials"])
        held = {SceneRecords.LIGHTMAPS.key: {"objects": {}}}
        self.assertIn(
            "data_export.userProperties:lightmaps",
            [address for row in HandoffRecord.assembly("usd", held) for address in row["data"]],
        )

    def test_the_glb_names_its_own_block_and_the_records_node(self):
        text = HandoffRecord.instructions("glb")
        self.assertIn(f"'asset.extras.{HandoffRecord.KEY}'", text)
        self.assertIn("the node named 'data_export'", text)
        self.assertIn("each value a JSON string", text)


class TestAssembly(unittest.TestCase):
    """The approved scene part by part, in each carrier's addresses: the
    file's own content, a row per record it holds -- under the record's key,
    in declaration order -- then the lighting."""

    def test_both_carriers_name_a_record_by_its_key(self):
        """One name per record, whatever holds it, so the two deliverables of
        one export line up row by row; the GLB states its materials in glTF's
        own terms, a row of its own."""
        held = [spec.key for spec in SceneRecords.glb_records()]
        effects = SceneRecords.VISIBILITY.key
        self.assertEqual(
            held,
            [
                SceneRecords.SHOTS.key,
                SceneRecords.AUDIO.key,
                SceneRecords.LIGHTMAPS.key,
                SceneRecords.SHADOWS.key,
                SceneRecords.ARTICULATION.key,
                effects,
                SceneRecords.RENDERING.key,
            ],
        )
        # The rendering record's rows are the lighting rows.
        records = held[:-1]
        fbx = HandoffRecord.assembly("fbx", reversed(held))
        glb = HandoffRecord.assembly("glb", held)
        self.assertEqual(_parts(fbx), ["geometry", *records, *LIGHTING])
        # The GLB's own render_effects row (the transport the format forces
        # apart) and the record it carries itself are one part: one row.
        self.assertEqual(
            _parts(glb),
            ["geometry", SceneRecords.MATERIALS.key, effects, *records[:-1], *LIGHTING],
        )
        (row,) = [r for r in glb if r["part"] == effects]
        self.assertEqual(row["data"], [f"data_export.{effects}"])
        self.assertTrue(row["spec"].startswith(SceneRecords.VISIBILITY.assembly_for(None)))
        self.assertIn("KHR_animation_pointer", row["spec"])

    def test_the_fbx_states_the_record_and_the_glb_its_block(self):
        """A carrier's row says what IT holds, at the same key: the FBX the
        record (:meth:`RecordSpec.assembly_for`), and the GLB the same, the
        record it carries as it stands (every one since 2026-11-08: no
        record rides a block bound to the file) -- whole, when only the keys
        are known."""
        held = [SceneRecords.LIGHTMAPS.key, SceneRecords.SHOTS.key]
        fbx = {row["part"]: row for row in HandoffRecord.assembly("fbx", held)}
        glb = {row["part"]: row for row in HandoffRecord.assembly("glb", held)}
        for spec in (SceneRecords.LIGHTMAPS, SceneRecords.SHOTS):
            with self.subTest(record=spec.key):
                self.assertEqual(fbx[spec.key]["data"], [f"data_export.{spec.key}"])
                self.assertEqual(fbx[spec.key]["spec"], spec.assembly_for())
                self.assertEqual(glb[spec.key]["data"], [f"data_export.{spec.key}"])
                self.assertTrue(spec.glb_verbatim, "the record itself")
                self.assertEqual(glb[spec.key]["spec"], spec.assembly_for())

    def test_a_records_row_states_what_its_payload_uses(self):
        """A shadows record of still planes with no silhouette is told the
        model, the fade and the horizon march (every v3 plane uses them) and
        nothing of the re-placement or the silhouette; one whose plane
        follows its source and draws a silhouette is told both -- one text in
        both carriers, the GLB carrying the record itself."""
        shadows = SceneRecords.SHADOWS.key
        still = {"planes": [{"follow_source": False}]}
        drawn = {"planes": [{"follow_source": True, "silhouette": {"draw": True}}]}
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                rows = {
                    r["part"]: r["spec"]
                    for r in HandoffRecord.assembly(carrier, {shadows: still})
                }
                for always in ("k_base", "Every plane fades", "disc(x)"):
                    self.assertIn(always, rows[shadows])
                self.assertIn("'horizon.texture' names", rows[shadows])
                self.assertNotIn("Turn the quad", rows[shadows])
                self.assertNotIn("'silhouette' is", rows[shadows])
                text = {
                    r["part"]: r["spec"]
                    for r in HandoffRecord.assembly(
                        carrier, {shadows: json.dumps(drawn)}
                    )
                }[shadows]
                self.assertIn("Turn the quad", text)
                self.assertIn("'silhouette.texture' names", text)

    def test_a_glb_names_only_the_records_it_carries_a_block_for(self):
        """A record a GLB carries no block for -- the materials it states as
        glTF's own -- is no part of it; the FBX, which
        holds the records themselves, names each. The audio cues ride both
        files as they stand (one layout, two containers; 2026-11-05)."""
        audio, materials = SceneRecords.AUDIO, SceneRecords.MATERIALS
        self.assertFalse(materials.glb_verbatim)
        self.assertTrue(audio.glb_verbatim)
        held = [audio.key, materials.key, SceneRecords.RENDERING.key]
        self.assertEqual(
            _parts(HandoffRecord.assembly("glb", held)),
            ["geometry", materials.key, SceneRecords.VISIBILITY.key, audio.key, *UNLIT],
        )
        self.assertEqual(
            _parts(HandoffRecord.assembly("fbx", held)),
            ["geometry", materials.key, audio.key, *UNLIT],
        )

    def test_the_fbx_block_names_exactly_the_records_its_carrier_holds(self):
        """A reader holding the file and nothing else rebuilds the scene from
        the block: every record the carrier holds -- another tool's included,
        listed rather than lost -- and none it lacks; a keyable float or the
        handoff itself is no record. Each row says what its data means, and
        every lighting address points at a section of the rendering record."""
        channels = {
            SceneRecords.LIGHTMAPS.key: "{}",
            SceneRecords.VISIBILITY.key: "{}",
            "future": "{}",
            "emissiveGroup_Neon": 0.5,
            HandoffRecord.KEY: "{}",
        }
        block = HandoffRecord.block("fbx", channels)
        rows = {row["part"]: row for row in block["assembly"]}
        addressed = sorted(
            {
                row["data"][0]
                for row in block["assembly"]
                if row["data"]
                and row["data"][0].startswith("data_export.")
                and row["part"] not in LIGHTING
            }
        )
        self.assertEqual(
            addressed,
            [
                "data_export.future",
                "data_export.lightmaps",
                "data_export.render_effects",
            ],
        )
        # its row as ITS record calls for: one with no probe is told of none
        self.assertEqual(
            rows[SceneRecords.LIGHTMAPS.key]["spec"],
            SceneRecords.LIGHTMAPS.assembly_for({}),
        )
        self.assertEqual(rows["future"]["spec"], HandoffRecord.UNDECLARED)
        self.assertNotIn(SceneRecords.SHOTS.key, rows, "never a record the file lacks")
        for row in block["assembly"]:
            with self.subTest(part=row["part"]):
                self.assertTrue(row["spec"].strip())
                for address in row["data"]:
                    if address.startswith("data_export.rendering."):
                        self.assertIn(
                            address.split(".", 2)[2], HandoffRecord.RENDERING_POLICY
                        )

    def test_the_files_own_content_has_no_address(self):
        """The GLB's materials are complete glTF materials, its own content;
        the FBX's, without a record, are only its own to go by. A file
        holding no record is told no lighting: nothing in it states one."""
        glb = HandoffRecord.assembly("glb", [])
        self.assertEqual(
            _parts(glb),
            ["geometry", SceneRecords.MATERIALS.key, SceneRecords.VISIBILITY.key],
        )
        self.assertEqual([row["data"] for row in glb[:3]], [[], [], []])
        fbx = HandoffRecord.assembly("fbx", [])
        self.assertEqual(_parts(fbx), ["geometry"])
        self.assertEqual(fbx[0]["data"], [])

    def test_a_record_no_declaration_knows_is_listed_not_lost(self):
        for carrier in ("fbx", "glb"):
            with self.subTest(carrier=carrier):
                rows = {
                    row["part"]: row
                    for row in HandoffRecord.assembly(carrier, ["future"])
                }
                self.assertEqual(rows["future"]["data"], ["data_export.future"])
                self.assertEqual(rows["future"]["spec"], HandoffRecord.UNDECLARED)

    def test_the_block_never_describes_itself(self):
        rows = HandoffRecord.assembly("fbx", [HandoffRecord.KEY])
        self.assertNotIn(HandoffRecord.KEY, _parts(rows))

    def test_a_caller_editing_rows_edits_no_declaration(self):
        rows = HandoffRecord.assembly("glb", [])
        rows[0]["spec"] = "edited"
        rows[0]["data"].append("edited")
        self.assertNotEqual(HandoffRecord.CARRIERS["glb"].own[0]["spec"], "edited")
        self.assertEqual(HandoffRecord.CARRIERS["glb"].own[0]["data"], [])


class TestLighting(unittest.TestCase):
    """The lighting rows: what each part of the policy means, the carrier's
    addresses filled in."""

    def test_every_row_points_into_rendering(self):
        policy = HandoffRecord.rendering_policy()
        for name, carrier in HandoffRecord.CARRIERS.items():
            rows = HandoffRecord.lighting(name)
            at = carrier.address(SceneRecords.RENDERING.key) + "."
            with self.subTest(carrier=name):
                self.assertEqual(_parts(rows), LIGHTING)
                for row in rows:
                    (address,) = row["data"]
                    self.assertTrue(address.startswith(at), address)
                    self.assertIn(address[len(at) :], policy)

    def test_the_lightmaps_address_joins_the_rows_that_read_them(self):
        """The environment reads the probe there and a lightmapped material
        its map; the key light and the renderer read none."""
        held = [SceneRecords.LIGHTMAPS.key, SceneRecords.RENDERING.key]
        rows = {r["part"]: r["data"] for r in HandoffRecord.lighting("fbx", held)}
        self.assertEqual(
            rows["environment"],
            ["data_export.rendering.environment", "data_export.lightmaps"],
        )
        self.assertEqual(
            rows["lightmapped_materials"],
            ["data_export.rendering.lightmappedMaterials", "data_export.lightmaps"],
        )
        self.assertEqual(rows["key_light"], ["data_export.rendering.keyLight"])
        self.assertEqual(rows["renderer"], ["data_export.rendering.renderer"])

    def test_an_assembly_reads_the_lightmaps_only_where_the_file_holds_them(self):
        lightmaps = SceneRecords.LIGHTMAPS.key
        for carrier in ("fbx", "glb"):
            with self.subTest(carrier=carrier):
                held = {
                    r["part"]: r["data"]
                    for r in HandoffRecord.assembly(
                        carrier, [lightmaps, SceneRecords.RENDERING.key]
                    )
                }
                self.assertEqual(
                    held["environment"],
                    ["data_export.rendering.environment", "data_export." + lightmaps],
                )
                bare = {
                    r["part"]: r["data"]
                    for r in HandoffRecord.assembly(carrier, [SceneRecords.RENDERING.key])
                }
                self.assertEqual(bare["environment"], ["data_export.rendering.environment"])

    def test_a_file_is_told_only_what_its_records_use(self):
        """No lightmaps: no lightmapped-material rule, no probe, no key-light
        switch. Lightmaps without a probe: the rule, still no probe. A probe:
        its text. Its highlight copies are the lightmaps row's on every
        carrier (lightmaps v3, 2026-11-07: a GLB carries the record itself),
        never the lighting rows'."""
        lightmaps = SceneRecords.LIGHTMAPS.key
        cases = {
            "nothing": {},
            "lightmaps": {lightmaps: {"objects": []}},
            "probe": {lightmaps: {"probe": {"map": "p"}}},
            "highlights": {lightmaps: {"probe": {"highlights": [{"map": "h"}]}}},
        }
        # Each holds its rendering record, as every written file does.
        cases = {name: dict(held, **{SceneRecords.RENDERING.key: {"version": 1}}) for name, held in cases.items()}
        for carrier in HandoffRecord.CARRIERS:
            seen = {
                name: {
                    r["part"]: r["spec"] for r in HandoffRecord.lighting(carrier, held)
                }
                for name, held in cases.items()
            }
            with self.subTest(carrier=carrier):
                self.assertEqual(list(seen["nothing"]), UNLIT)
                self.assertNotIn("'disabledWhen'", seen["nothing"]["key_light"])
                self.assertNotIn("equirectangular", seen["nothing"]["environment"])
                self.assertEqual(list(seen["lightmaps"]), LIGHTING)
                self.assertIn("'disabledWhen'", seen["lightmaps"]["key_light"])
                self.assertNotIn("equirectangular", seen["lightmaps"]["environment"])
                self.assertIn("equirectangular", seen["probe"]["environment"])
                self.assertNotIn("COPIES", seen["probe"]["environment"])
                self.assertNotIn("COPIES", seen["highlights"]["environment"])
                for spec in seen["highlights"].values():
                    self.assertNotIn("{", spec.replace("{min, max}", ""))

    def test_each_carrier_says_where_it_holds_the_probe(self):
        """An FBX reader sent after a GLB address found no probe and dropped
        the environment (2026-10-14): each carrier names its own. From
        lightmaps v3 (2026-11-07) a GLB carries the record itself: its probe's
        file rides as the bufferView named by its file name, and every
        lightmap is applied as stored in both. From lightmaps v4 (2026-12-05)
        both state the probe in meters, no unit beside it."""
        fbx = {r["part"]: r["spec"] for r in HandoffRecord.lighting("fbx")}
        glb = {r["part"]: r["spec"] for r in HandoffRecord.lighting("glb")}
        self.assertIn("data_export.lightmaps.probe", fbx["environment"])
        self.assertNotIn("extras.", " ".join(fbx.values()))
        self.assertNotIn("bufferView", " ".join(fbx.values()))
        self.assertIn("data_export.lightmaps.probe", glb["environment"])
        self.assertIn("the bufferView named by that file name", glb["environment"])
        self.assertNotIn("'bufferView'", glb["environment"], "no index binds it")
        for carrier in (fbx, glb):
            self.assertIn("both in meters", carrier["environment"])
            self.assertNotIn("unit_scale", carrier["environment"])
            self.assertIn("1, the map applied as stored", carrier["lightmapped_materials"])
            self.assertNotIn("'highlights'", carrier["environment"])
            self.assertNotIn("ambient-occlusion map", carrier["lightmapped_materials"])
        self.assertIn("extras.scale", glb["lightmapped_materials"])

    def test_a_glbs_materials_are_the_records_lightmapped_or_not(self):
        """Lightmaps v3 (2026-11-07): a GLB's lightmaps ride bufferViews of
        their own, never a material's occlusion slot, so a lightmapped file's
        materials row states no exception to the materials record."""
        held = {SceneRecords.LIGHTMAPS.key: {"objects": []}}
        rows = {r["part"]: r["spec"] for r in HandoffRecord.assembly("glb", held)}
        self.assertNotIn("occlusionTexture", rows[SceneRecords.MATERIALS.key])

    def test_the_lightmap_convention_is_one_every_reader_draws_by(self):
        """One convention (2026-11-07): a texel is a white card's radiance,
        drawn as stored -- texel x albedo, as an engine's lightmap path draws it
        and the approved look does -- and the probe plays as captured, at
        ``probeIntensity`` 1. No reader scales either by 1/pi any more (a cold
        reader once found the absolute level unstated, 2026-10-20)."""
        self.assertEqual(HandoffRecord.RENDERING_POLICY["environment"]["probeIntensity"], 1.0)
        for carrier in HandoffRecord.CARRIERS:
            spec = {r["part"]: r["spec"] for r in HandoffRecord.lighting(carrier)}[
                "environment"
            ]
            with self.subTest(carrier=carrier):
                self.assertIn("plays as captured ('probeIntensity', 1)", spec)
                self.assertIn("drawn as stored: a surface's baked diffuse is texel x albedo", spec)
                self.assertNotIn("1/pi", spec)

    def test_the_formulas_are_the_rows_not_the_values(self):
        """The policy is values alone; what each means is its row's."""
        spec = {r["part"]: r["spec"] for r in HandoffRecord.lighting("glb")}
        baked = spec["lightmapped_materials"]
        self.assertIn("(dot(N, L) * 0.5 + 0.5) / (dot(Ng, L) * 0.5 + 0.5)", baked)
        self.assertIn("clamp(luma(E_bake) / luma(E_env), 0, 1)", baked)
        self.assertIn("iblIrradiance", baked)
        self.assertIn("'disabledWhen'", spec["key_light"])


class TestCarried(unittest.TestCase):
    def test_the_records_a_carrier_holds_are_its_text_channels(self):
        """A carrier also holds keyable float attributes the records beside
        them describe; the handoff itself is never one of its records."""
        self.assertEqual(
            HandoffRecord.carried(
                {
                    SceneRecords.SHOTS.key: "{}",
                    SceneRecords.LIGHTMAPS.key: "{}",
                    "emissiveGroup_Neon": 0.5,
                    "cleared": "",
                    HandoffRecord.KEY: "{}",
                }
            ),
            [SceneRecords.SHOTS.key, SceneRecords.LIGHTMAPS.key],
        )
        self.assertEqual(
            HandoffRecord.carried(["b", "a", HandoffRecord.KEY]), ["a", "b"]
        )

    def test_the_payloads_are_each_records_content(self):
        """A carrier's JSON text is its payload -- an object or a list -- and a
        GLB's block is one already; a text that is not JSON, or holds a JSON
        string (nothing to look into), or a key alone, is held with its content
        unknown, so every clause looking into it applies.
        What a carrier's keyable attribute holds (a number, a bool, nothing) is
        no record, and reading the payloads again changes nothing."""
        payloads = HandoffRecord.payloads(
            {
                SceneRecords.SHADOWS.key: '{"planes": []}',
                SceneRecords.LIGHTMAPS.key: {"objects": []},
                "listed": "[1, 2]",
                "rows": [{"a": 1}],
                "broken": "{not json",
                "quoted": '"text"',
                "emissiveGroup_Neon": 0.5,
                "visible": True,
                "unset": None,
                "cleared": "",
                HandoffRecord.KEY: {},
            }
        )
        self.assertEqual(
            payloads,
            {
                SceneRecords.SHADOWS.key: {"planes": []},
                SceneRecords.LIGHTMAPS.key: {"objects": []},
                "listed": [1, 2],
                "rows": [{"a": 1}],
                "broken": Clause.UNKNOWN,
                "quoted": Clause.UNKNOWN,
            },
        )
        self.assertEqual(HandoffRecord.payloads(payloads), payloads, "read again")
        self.assertEqual(HandoffRecord.payloads(["a"]), {"a": Clause.UNKNOWN})
        self.assertEqual(HandoffRecord.carried({}), [])


class TestRendering(unittest.TestCase):
    def test_the_policy_is_values_alone(self):
        """A number, a vector or a name a runtime switches on -- never a
        sentence -- and a color is linear RGB."""
        for section, fields in HandoffRecord.RENDERING_POLICY.items():
            for field, value in fields.items():
                with self.subTest(field=f"{section}.{field}"):
                    if isinstance(value, str):
                        self.assertFalse(any(c.isspace() for c in value), value)
                    else:
                        self.assertIsInstance(value, (int, float, list))
        self.assertEqual(
            HandoffRecord.RENDERING_POLICY["keyLight"]["color"], [1.0, 1.0, 1.0]
        )
        self.assertEqual(
            HandoffRecord.RENDERING_POLICY["keyLight"]["disabledWhen"], "lightmapped"
        )

    def test_an_exports_choice_lays_over_the_policy_and_only_onto_its_fields(self):
        before = copy.deepcopy(HandoffRecord.RENDERING_POLICY)
        merged = HandoffRecord.rendering_policy(
            {"lightmappedMaterials": {"envMapIntensity": 0.5}}
        )
        self.assertEqual(merged["lightmappedMaterials"]["envMapIntensity"], 0.5)
        self.assertEqual(merged["keyLight"], before["keyLight"])
        self.assertEqual(
            HandoffRecord.RENDERING_POLICY, before, "the constant is never edited"
        )
        self.assertIsNot(
            HandoffRecord.rendering_policy(), HandoffRecord.RENDERING_POLICY
        )
        for bad in (
            {"lightmapped": {"envMapIntensity": 1.0}},
            {"lightmappedMaterials": {"envMapIntensty": 1.0}},
        ):
            with self.subTest(override=bad), self.assertRaises(ValueError):
                HandoffRecord.rendering_policy(bad)

    def test_a_section_overriding_nothing_changes_nothing(self):
        """REGRESSION (2026-10-24): a section whose fields are ``None``
        (``{"keyLight": None}``) passed the unknown-field check, which reads
        ``fields or {}``, then raised TypeError at the merge. It overrides
        nothing, as an empty section does."""
        whole = HandoffRecord.rendering_policy()
        for empty in ({"keyLight": None}, {"keyLight": {}}):
            with self.subTest(override=empty):
                self.assertEqual(HandoffRecord.rendering_policy(empty), whole)

    def test_a_recipe_states_only_the_settings_its_file_uses(self):
        """A file without lightmaps has no lightmapped material to govern, no
        key light to switch off for one, no probe; one with lightmaps but no
        probe no probe to choose or level (``RENDERING_NEEDS``). ``held``
        ``None`` keeps every setting. Added: 2026-10-20"""
        lightmaps = SceneRecords.LIGHTMAPS.key
        whole = HandoffRecord.rendering_policy()
        self.assertEqual(HandoffRecord.rendering_policy(None, None), whole)
        bare = HandoffRecord.rendering_policy(None, {})
        self.assertNotIn("lightmappedMaterials", bare)
        self.assertNotIn("disabledWhen", bare["keyLight"])
        self.assertNotIn("source", bare["environment"])
        self.assertNotIn("probeIntensity", bare["environment"])
        lit = HandoffRecord.rendering_policy(None, {lightmaps: {"objects": []}})
        self.assertEqual(lit["lightmappedMaterials"], whole["lightmappedMaterials"])
        self.assertEqual(lit["keyLight"], whole["keyLight"])
        self.assertNotIn("source", lit["environment"])
        self.assertNotIn("probeIntensity", lit["environment"])
        probed = {lightmaps: {"probe": {"map": "room_Probe.exr"}}}
        self.assertEqual(HandoffRecord.rendering_policy(None, probed), whole)

    def test_the_settings_of_a_published_block_are_its_values(self):
        """A block published before the policy was values alone kept prose in
        its fields: its settings are read, its sentences never."""
        self.assertEqual(
            HandoffRecord.rendering_values(), HandoffRecord.RENDERING_POLICY
        )
        older = {
            "keyLight": {
                "intensity": 0.5,
                "disabled_when": "while any material is lightmapped",
                "note": "Scene-wide, so it cannot be spared the baked geometry.",
            },
            "environment": {
                "source": "the probe, else RoomEnvironment",
                "intensity": True,
            },
        }
        self.assertEqual(
            HandoffRecord.rendering_values(older), {"keyLight": {"intensity": 0.5}}
        )
        self.assertEqual(HandoffRecord.rendering_values({}), {})
        self.assertEqual(HandoffRecord.rendering_values("not a block"), {})

    def test_a_stated_value_counts_only_as_its_fields_kind(self):
        """A stated value is a setting of its field only in that field's kind:
        a number for a number, a numeric vector of the same length for a
        vector, an identifier for an identifier. Every FBX the released
        pipeline wrote states its key light as ``"#ffffff"`` -- the white the
        policy now states as linear ``[1.0, 1.0, 1.0]`` -- and a GLB built from
        one read the hex string as the export's choice and published it (found
        on an end-to-end rebuild of a production FBX). Added: 2026-10-20"""
        self.assertEqual(
            HandoffRecord.overrides({"keyLight": {"color": "#ffffff"}}), {}
        )
        self.assertEqual(
            HandoffRecord.rendering_values({"keyLight": {"position": [1, 2]}}), {}
        )
        self.assertEqual(
            HandoffRecord.rendering_values({"keyLight": {"intensity": "0.5"}}), {}
        )
        self.assertEqual(
            HandoffRecord.rendering_values({"renderer": {"toneMapping": 1}}), {}
        )
        released = {
            "environment": {
                "source": "the asset's reflection probe when it carries one",
                "intensity": 1.0,
            },
            "keyLight": {
                "type": "directional",
                "color": "#ffffff",
                "intensity": 0.9,
                "position": [3, 6, 4],
                "disabled_when": "any material in the asset is lightmapped",
            },
            "lightmappedMaterials": {
                "normalRelief": "scaled by the half-Lambert ratio of N and Ng",
            },
        }
        self.assertEqual(HandoffRecord.overrides(released), {}, "prose is no choice")
        self.assertEqual(
            HandoffRecord.overrides({"keyLight": {"intensity": 0.5}}),
            {"keyLight": {"intensity": 0.5}},
            "a real choice is kept",
        )
        published = HandoffRecord.rendering_record(
            HandoffRecord.overrides(released) or None, []
        )
        self.assertEqual(published["keyLight"]["color"], [1.0, 1.0, 1.0])

    def test_overrides_are_the_settings_that_differ_from_the_policy(self):
        """What an export chose, read back so a block built from another
        states the same lighting."""
        self.assertEqual(HandoffRecord.overrides(HandoffRecord.rendering_policy()), {})
        self.assertEqual(HandoffRecord.overrides(None), {})
        published = HandoffRecord.rendering_policy(
            {
                "lightmappedMaterials": {"envMapIntensity": 0.5},
                "keyLight": {"intensity": 0.4},
            }
        )
        self.assertEqual(
            HandoffRecord.overrides(published),
            {
                "lightmappedMaterials": {"envMapIntensity": 0.5},
                "keyLight": {"intensity": 0.4},
            },
        )


class TestTheRenderingRecord(unittest.TestCase):
    """The lighting a scene was approved under is a record of its own,
    ``rendering``, on the ``data_export`` node of every container: a fact a
    tool acts on (the web viewer, an engine's importers) is a record, and the note
    only describes it (the delivered file's shape, rule 2). Added: 2026-12-05"""

    def test_it_is_declared_as_every_record_is(self):
        spec = SceneRecords.RENDERING
        self.assertEqual(spec.key, "rendering")
        self.assertIs(SceneRecords.resolve("rendering"), spec)
        self.assertIn(spec, SceneRecords.deliverable())
        self.assertIn(spec, SceneRecords.glb_records(), "it rides a GLB as it stands")
        self.assertEqual(
            set(spec.consumers),
            set(SceneRecords.LIGHTMAPS.consumers),
            "read wherever the lightmaps are",
        )
        record = HandoffRecord.rendering_record()
        self.assertEqual(record, {"version": spec.version, **HandoffRecord.RENDERING_POLICY})
        self.assertEqual(SceneRecords.problems(spec, record), [])
        self.assertTrue(SceneRecords.problems(spec, {**record, "version": spec.version + 1}))

    def test_it_states_the_exports_choices_and_only_what_its_file_uses(self):
        chosen = {"keyLight": {"intensity": 0.5}}
        record = HandoffRecord.rendering_record(chosen, {})
        self.assertEqual(record["keyLight"]["intensity"], 0.5)
        self.assertNotIn("lightmappedMaterials", record, "no lightmap, no lightmapped material")
        self.assertEqual(HandoffRecord.overrides(record), chosen)
        lit = {SceneRecords.LIGHTMAPS.key: {"objects": []}}
        self.assertIn("lightmappedMaterials", HandoffRecord.rendering_record(None, lit))
        self.assertEqual(json.loads(json.dumps(record)), record)

    def test_the_lighting_rows_point_into_it(self):
        """Each lighting row's data is the record's section, at the record's
        address in that carrier."""
        sections = {
            "environment": "environment",
            "key_light": "keyLight",
            "lightmapped_materials": "lightmappedMaterials",
            "renderer": "renderer",
        }
        for name, carrier in HandoffRecord.CARRIERS.items():
            at = carrier.address(SceneRecords.RENDERING.key)
            for row in HandoffRecord.lighting(name):
                with self.subTest(carrier=name, part=row["part"]):
                    self.assertEqual(row["data"][0], f"{at}.{sections[row['part']]}")
        self.assertEqual(
            HandoffRecord.CARRIERS["fbx"].address("rendering"), "data_export.rendering"
        )

    def test_it_has_no_row_but_the_lighting_rows(self):
        held = {
            SceneRecords.RENDERING.key: HandoffRecord.rendering_record(),
            SceneRecords.LIGHTMAPS.key: {"objects": []},
        }
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                parts = _parts(HandoffRecord.assembly(carrier, held))
                self.assertNotIn(SceneRecords.RENDERING.key, parts)
                self.assertEqual(parts[-len(LIGHTING) :], LIGHTING)


class TestTheNote(unittest.TestCase):
    """Version 4 (2026-12-05): the note describes the file and holds no fact
    a tool acts on -- the lighting is the ``rendering`` record -- and lists
    each record the file holds by name and size, and what was left out. It
    rides the head of each format (an FBX's header, a GLB's ``asset``, a USD
    root layer's metadata), written last by one writer. Added: 2026-12-05"""

    def test_it_describes_and_acts_on_nothing(self):
        self.assertEqual(HandoffRecord.VERSION, 4)
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                block = HandoffRecord.block(carrier, [], {"application": "maya"})
                self.assertEqual(
                    set(block),
                    {"version", "instructions", "assembly", "records", "left_out", "extras"},
                )
                self.assertEqual(block["left_out"], [])
                self.assertEqual(SceneRecords.problems(SceneRecords.HANDOFF, block), [])

    def test_it_lists_each_record_by_name_and_size(self):
        text = json.dumps({"version": 3, "cues": []})
        rendering = HandoffRecord.rendering_record()
        held = {
            SceneRecords.AUDIO.key: text,
            SceneRecords.RENDERING.key: rendering,
            HandoffRecord.KEY: "{}",
        }
        block = HandoffRecord.block("fbx", held)
        self.assertEqual(
            block["records"],
            {
                SceneRecords.AUDIO.key: len(text.encode("utf-8")),
                SceneRecords.RENDERING.key: len(json.dumps(rendering).encode("utf-8")),
            },
        )
        self.assertEqual(HandoffRecord.block("glb", None)["records"], {}, "not known yet")

    def test_a_lighting_row_with_nothing_in_the_file_to_point_at_is_not_said(self):
        """A lighting row describes the data at its addresses: a file holding
        none of them (no ``rendering`` record, no lightmaps) is told no such
        row, where each was said with no address (2026-12-06, review). The
        full statement keeps every row. Added: 2026-12-06"""
        for carrier in HandoffRecord.CARRIERS:
            with self.subTest(carrier=carrier):
                self.assertEqual(HandoffRecord.lighting(carrier, [SceneRecords.AUDIO.key]), [])
                lit = HandoffRecord.lighting(carrier, [SceneRecords.LIGHTMAPS.key])
                self.assertTrue(lit and all(r["data"] for r in lit), lit)
                self.assertTrue(all(r["data"] for r in HandoffRecord.lighting(carrier, None)))

    def test_a_file_without_the_rendering_record_is_never_said_to_hold_it(self):
        """A row never names data the file lacks: a file holding its
        lightmaps and no ``rendering`` record names the lightmaps in the
        lighting rows and no ``rendering`` address. Before (2026-12-06,
        review) every lighting row named the record whatever the file held.
        Added: 2026-12-06"""
        for carrier in ("fbx", "glb", "usd"):
            with self.subTest(carrier=carrier):
                named = [
                    d
                    for row in HandoffRecord.block(carrier, ["lightmaps"])["assembly"]
                    for d in row["data"]
                ]
                rendering = SceneRecords.RENDERING.key
                self.assertFalse([d for d in named if rendering in d], named)
                self.assertTrue([d for d in named if "lightmaps" in d], named)
                lit = [
                    d
                    for row in HandoffRecord.block(carrier, ["lightmaps", rendering])["assembly"]
                    for d in row["data"]
                ]
                self.assertTrue([d for d in lit if rendering in d], lit)

    def test_it_says_what_was_left_out(self):
        left = ["lightmaps: the build was asked for none"]
        block = HandoffRecord.block("glb", [], left_out=left)
        self.assertEqual(block["left_out"], left)
        self.assertEqual(SceneRecords.problems(SceneRecords.HANDOFF, block), [])


class TestReport(unittest.TestCase):
    """``HandoffRecord.report``: a reader's four reports, its note compared
    by name with the records the file holds. Added: 2026-12-06"""

    NOTE = HandoffRecord.block("fbx", {"lightmaps": {"version": 1}, "audio": {"version": 1}})

    def test_a_note_and_all_it_names_says_nothing(self):
        self.assertEqual(HandoffRecord.report(self.NOTE, ["audio", "lightmaps"]), [])
        self.assertEqual(
            HandoffRecord.report(self.NOTE, ["audio", "lightmaps", HandoffRecord.KEY]),
            [],
            "the note's own key is no record",
        )

    def test_a_note_and_some_missing_names_each(self):
        self.assertEqual(
            HandoffRecord.report(self.NOTE, ["audio"]),
            [f"lightmaps: {HandoffRecord.MISSING}"],
        )

    def test_records_and_no_note_may_describe_another_file(self):
        for note in (None, ["not", "a", "note"]):
            with self.subTest(note=note):
                self.assertEqual(
                    HandoffRecord.report(note, ["audio", HandoffRecord.KEY]),
                    [HandoffRecord.UNNOTED],
                )

    def test_a_note_of_another_version_is_said_with_its_cure_and_read_as_none(self):
        """A reader's one sentence for a record it refuses
        (``SceneRecords.accepted``): an older note names the release that
        writes the version read, a newer one the reader to update. Before
        (2026-12-06, review) a refused note was said with no cure."""
        older = dict(self.NOTE, version=HandoffRecord.VERSION - 1)
        said = HandoffRecord.report(older, ["audio"])
        self.assertEqual(said[1:], [HandoffRecord.UNNOTED])
        self.assertIn("export the delivery again with pythontk 0.30.0 or later", said[0])
        newer = dict(self.NOTE, version=HandoffRecord.VERSION + 1)
        said = HandoffRecord.report(newer, [])
        self.assertEqual(len(said), 1)
        self.assertIn("update pythontk to read it", said[0])

    def test_neither_is_a_plain_file(self):
        self.assertEqual(HandoffRecord.report(None, []), [HandoffRecord.PLAIN])
        self.assertEqual(HandoffRecord.report(None, [HandoffRecord.KEY]), [HandoffRecord.PLAIN])

    def test_a_reader_seeks_each_declared_record_and_each_the_note_names(self):
        """``sought``: a record a newer writer declared, which the note names,
        is looked for where the file holds it -- never said missing for being
        unknown to this reader."""
        declared = [spec.key for spec in SceneRecords.deliverable()]
        self.assertEqual(HandoffRecord.sought(None), declared)
        self.assertEqual(HandoffRecord.sought(self.NOTE), declared)
        note = dict(self.NOTE, records={"audio": 10, "newer": 4})
        self.assertEqual(HandoffRecord.sought(note), [*declared, "newer"])

    def test_a_report_is_said_a_plain_file_at_debug_anything_else_a_warning(self):
        log = logging.getLogger("test_handoff_record.say")
        with self.assertLogs(log, "DEBUG") as said:
            HandoffRecord.say(lambda: [HandoffRecord.PLAIN], log, "FBX crate.fbx")
            HandoffRecord.say(
                lambda: HandoffRecord.report(self.NOTE, ["audio"]), log, "USD crate.usdz"
            )
        self.assertEqual(
            said.output,
            [
                f"DEBUG:{log.name}:FBX crate.fbx: {HandoffRecord.PLAIN}.",
                f"WARNING:{log.name}:USD crate.usdz: lightmaps: {HandoffRecord.MISSING}.",
            ],
        )

    def test_a_report_never_stops_the_import(self):
        """A file no reader of ours parses (``ValueError``: an ASCII FBX) is
        said nothing of; any other failure, that its note was not read."""
        log = logging.getLogger("test_handoff_record.say")

        def unparsed():
            raise ValueError("an ASCII FBX")

        def locked():
            raise OSError("locked")

        with self.assertLogs(log, "DEBUG") as said:
            HandoffRecord.say(unparsed, log, "FBX ascii.fbx")
            HandoffRecord.say(locked, log, "FBX locked.fbx")
        self.assertEqual(
            said.output,
            [f"WARNING:{log.name}:FBX locked.fbx: its note was not read (locked)."],
        )


if __name__ == "__main__":
    unittest.main()

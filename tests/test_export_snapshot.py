# !/usr/bin/python
# coding=utf-8
"""ExportContext / ExportSnapshot -- what a write ships, decided once.

Every export writes data for the objects it ships, unless the whole scene is
relevant (the shots, the audio: timeline-level). The host names the nodes the
write ships once (``ExportContext.nodes``) and the snapshot narrows every
export-scoped record by them: the copy its producer returns, and -- on a
hand-off, which refreshes only the derived records -- the copy shipped as
stored, putting the scene's whole copy back after the write.

Runs against an in-memory store; the hosts fill ``nodes`` and are pinned by
their own suites (mayatk / blendertk ``test_fbx_utils``).
"""

import json
import logging
import unittest
from typing import Any, Dict

import pythontk as ptk
from pythontk.core_utils.engines.scene_export.export_snapshot import (
    ExportContext,
    ExportSnapshot,
)
from pythontk.core_utils.engines.scene_export.scene_records import (
    Record,
    SceneRecords as SR,
    Scope,
)
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase


class _Store(SceneStoreBase):
    """One dict per scope, created on first write."""

    data: Dict[Scope, Dict[str, Any]] = {}

    @classmethod
    def read(cls, scope, key):
        value = cls.data.get(Scope(scope), {}).get(key)
        return value if isinstance(value, str) and value else None

    @classmethod
    def write(cls, scope, key, text):
        scope = Scope(scope)
        if not text:
            group = cls.data.get(scope)
            if group is None or key not in group:
                return None
            group[key] = ""
            return cls.name(scope)
        cls.data.setdefault(scope, {})[key] = text
        return cls.name(scope)

    @classmethod
    def values(cls, scope):
        return dict(cls.data.get(Scope(scope), {}))


def _lightmaps(*names):
    return {"objects": [{"name": n, "map": f"{n}_Lightmap.exr"} for n in names]}


def _shadows(*names):
    return {"planes": [{"name": n, "texture": f"{n}.png"} for n in names]}


def _rig(name, *joints):
    return {"name": name, "joints": [{"name": j} for j in joints], "grab": []}


class _Case(unittest.TestCase):
    def setUp(self):
        _Store.data = {}


class TestDeclarations(_Case):
    def test_the_node_keyed_records_say_where_their_nodes_are(self):
        """``RecordSpec.nodes`` is the one declaration a narrowing reads
        (FbxMedia.NODE_ENTRIES moved here, 2026-10-31). Added: 2026-10-31"""
        self.assertEqual(SR.LIGHTMAPS.nodes, ("objects", "name"))
        self.assertEqual(SR.SHADOWS.nodes, ("planes", "name"))
        self.assertEqual(SR.ARTICULATION.nodes, ("rigs", ("joints", "*", "name")))
        self.assertFalse(hasattr(ptk.FbxMedia, "NODE_ENTRIES"))

    def test_every_record_naming_scene_nodes_is_export_scoped(self):
        """Every export writes data for the objects it ships; the timeline's
        records ship whole. Added: 2026-10-31"""
        scoped = {s.key for s in SR.deliverable() if s.export_scoped}
        self.assertEqual(
            scoped,
            {
                SR.MATERIALS.key,
                SR.LIGHTMAPS.key,
                SR.SHADOWS.key,
                SR.ARTICULATION.key,
                SR.VISIBILITY.key,
                SR.LODS.key,
            },
        )
        for spec in (SR.SHOTS, SR.AUDIO, SR.HANDOFF):
            self.assertFalse(spec.export_scoped, spec.key)

class TestShips(_Case):
    def test_a_name_matches_as_a_reader_binds_it(self):
        ctx = ExportContext(nodes=frozenset({"NS:cube", "cubeShape", "ball"}))
        for name in ("NS:cube", "cube", "|grp|NS:cube", "|cubeShape", "ball"):
            self.assertTrue(ctx.ships(name), name)
        # Another namespace's node of that leaf does not ship (BACKLOG 2026-12-04).
        for name in ("floor", "", None, "cube1", "OTHER:cube"):
            self.assertFalse(ctx.ships(name), name)

    def test_no_nodes_ships_everything(self):
        self.assertTrue(ExportContext().ships("anything"))
        self.assertTrue(ExportContext(scope=("|a",)).ships("b"), "scope alone names no node")

    def test_narrowing_keeps_entries_naming_a_shipped_node(self):
        names = ["KEEP_cube"]
        payload = _lightmaps("KEEP_cube", "DROP_cube")
        self.assertEqual(SR.LIGHTMAPS.narrowed(payload, names), _lightmaps("KEEP_cube"))
        self.assertIsNone(SR.LIGHTMAPS.narrowed(payload, ["floor"]), "none ships")
        same = _lightmaps("KEEP_cube")
        self.assertIs(SR.LIGHTMAPS.narrowed(same, names), same, "all ship: as it is")
        rigs = {"rigs": [_rig("door", "hinge", "leaf"), _rig("lid", "lid_jnt")]}
        self.assertEqual(
            [r["name"] for r in SR.ARTICULATION.narrowed(rigs, ["leaf"])["rigs"]],
            ["door"],
            "a rig ships when any joint does",
        )
        shots = {"shots": [{"clip": "a", "start": 1, "end": 9}]}
        self.assertIs(SR.SHOTS.narrowed(shots, names), shots, "no node entries")


class TestProducedCopy(_Case):
    def test_a_producer_that_ignores_the_scope_ships_narrowed(self):
        """The articulated rig's producer names every rig; a scoped write ships
        the rigs whose joints it ships, and the scene keeps them all.
        Added: 2026-10-31"""
        rigs = {"rigs": [_rig("door", "hinge"), _rig("lid", "lid_jnt")]}
        producers = {SR.ARTICULATION: lambda ctx: SR.ARTICULATION.make(rigs)}
        ctx = ExportContext(scope=("|door_grp",), nodes=frozenset({"door_grp", "hinge"}))
        snap = ExportSnapshot.assemble(producers, ctx)
        self.assertEqual([r["name"] for r in snap.record(SR.ARTICULATION)["rigs"]], ["door"])
        snap.commit(_Store)
        self.assertEqual(len(SR.ARTICULATION.load(_Store)["rigs"]), 1)
        snap.restore_scene_wide(_Store)
        self.assertEqual(len(SR.ARTICULATION.load(_Store)["rigs"]), 2, "the scene keeps it whole")

    def test_a_record_none_of_whose_nodes_ships_is_cleared_for_the_write(self):
        producers = {SR.SHADOWS: lambda ctx: SR.SHADOWS.make(_shadows("DROP_shadow"))}
        snap = ExportSnapshot.assemble(
            producers, ExportContext(scope=("|KEEP",), nodes=frozenset({"KEEP"}))
        )
        self.assertIsNone(snap.record(SR.SHADOWS))
        self.assertIn(SR.SHADOWS.key, snap.produced, "produced as None: cleared on commit")

    def test_a_timeline_record_ships_whole(self):
        shots = {"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 9}]}
        snap = ExportSnapshot.assemble(
            {SR.SHOTS: lambda ctx: SR.SHOTS.make(shots)},
            ExportContext(scope=("|x",), nodes=frozenset({"x"})),
        )
        self.assertEqual(len(snap.record(SR.SHOTS)["shots"]), 1)
        self.assertEqual(snap.scene_wide, {})


class TestStoredCopy(_Case):
    """A hand-off refreshes only the derived records: the authored ones it
    ships as stored. Measured 2026-10-31 (a fresh host, two cubes, the engine
    bridge sending one): the FBX named both cubes' lightmaps and the other
    cube's shadow plane, and embedded their maps."""

    def _stored(self):
        SR.LIGHTMAPS.save(_Store, _lightmaps("KEEP_cube", "DROP_cube"))
        SR.SHADOWS.save(_Store, _shadows("DROP_cube_shadow"))
        SR.SHOTS.save(_Store, {"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 5}]})

    def _handoff(self, nodes=frozenset({"KEEP_cube", "KEEP_cubeShape"})):
        return ExportContext(mode=ExportContext.HANDOFF, scope=("|KEEP_cube",), nodes=nodes)

    def test_a_hand_off_ships_the_stored_copy_narrowed_and_puts_it_back(self):
        """Added: 2026-10-31"""
        self._stored()
        snap = ExportSnapshot.assemble({SR.LIGHTMAPS: lambda ctx: None}, self._handoff())
        self.assertNotIn(SR.LIGHTMAPS.key, snap.produced, "an authored record is not refreshed")
        snap.commit(_Store)
        self.assertEqual(
            [o["name"] for o in SR.LIGHTMAPS.load(_Store)["objects"]], ["KEEP_cube"]
        )
        self.assertIsNone(SR.SHADOWS.load(_Store), "no plane it ships: none")
        self.assertEqual(len(SR.SHOTS.load(_Store)["shots"]), 1, "the timeline ships whole")
        self.assertEqual(
            [o["name"] for o in snap.record(SR.LIGHTMAPS)["objects"]],
            ["KEEP_cube"],
            "the snapshot is what shipped",
        )
        snap.restore_scene_wide(_Store)
        self.assertEqual(len(SR.LIGHTMAPS.load(_Store)["objects"]), 2)
        self.assertEqual(SR.SHADOWS.load(_Store)["planes"][0]["name"], "DROP_cube_shadow")

    def test_what_ships_names_only_the_shipped_objects_maps(self):
        """The post-write embed reads the carrier as written. Added: 2026-10-31"""
        self._stored()
        snap = ExportSnapshot.assemble({}, self._handoff())
        snap.commit(_Store)
        records = {spec.key: spec.load(_Store) for spec in (SR.LIGHTMAPS, SR.SHADOWS)}
        self.assertEqual(SR.named_files(records), ["KEEP_cube_Lightmap.exr"])

    def test_a_write_that_names_no_node_ships_the_store_as_it_is(self):
        self._stored()
        for ctx in (
            ExportContext(mode=ExportContext.HANDOFF),
            ExportContext(mode=ExportContext.HANDOFF, scope=("|KEEP_cube",)),
        ):
            snap = ExportSnapshot.assemble({}, ctx)
            snap.commit(_Store)
            self.assertEqual(len(SR.LIGHTMAPS.load(_Store)["objects"]), 2)
            self.assertEqual(snap.scene_wide, {})

    def test_a_stored_copy_that_lists_no_entry_ships_as_stored(self):
        """Nothing in it names a node to narrow by (a payload of another
        shape): the write ships it as the scene stored it, as before.
        Added: 2026-10-31"""
        SR.LIGHTMAPS.save(_Store, {"version": 1})
        snap = ExportSnapshot.assemble({}, self._handoff())
        snap.commit(_Store)
        self.assertEqual(SR.LIGHTMAPS.load(_Store), {"version": 1})
        self.assertEqual(snap.scene_wide, {})

    def test_an_authoring_publish_never_narrows(self):
        self._stored()
        ExportSnapshot.publish(
            _Store,
            {SR.SHOTS: {"fps": 24.0, "shots": []}},
            ExportContext(mode=ExportContext.AUTHORING, nodes=frozenset({"x"})),
        )
        self.assertEqual(len(SR.LIGHTMAPS.load(_Store)["objects"]), 2)

    def test_a_failed_producers_record_stays_as_stored(self):
        self._stored()

        def boom(ctx):
            raise RuntimeError("no markers")

        ctx = ExportContext(scope=("|KEEP_cube",), nodes=frozenset({"KEEP_cube"}))
        snap = ExportSnapshot.assemble({SR.LIGHTMAPS: boom}, ctx)
        snap.commit(_Store)
        self.assertEqual(len(SR.LIGHTMAPS.load(_Store)["objects"]), 2)
        self.assertIn(SR.LIGHTMAPS.key, snap.failed)


class TestAHandOffIntoAStoreThatHoldsNothing(_Case):
    """A send leaves the scene as it found it. Measured 2026-12-15: every
    keyed fixture of the transfer matrix kept the ``data_export`` node a send
    made for its derived records (the timeline's rate, the lighting, the
    note); the next send shipped it as content."""

    class _Discarding(_Store):
        @classmethod
        def discard_if_empty(cls, scope):
            if cls.channels(scope):
                return False
            return cls.data.pop(Scope(scope), None) is not None

    SHOTS = {"fps": 24.0, "shots": []}

    def _send(self, store):
        snap = ExportSnapshot.assemble(
            {SR.SHOTS: lambda ctx: SR.SHOTS.make(self.SHOTS)},
            ExportContext(mode=ExportContext.HANDOFF),
        )
        snap.commit(store)
        return snap

    def test_its_records_ride_the_write_alone(self):
        store = self._Discarding
        snap = self._send(store)
        self.assertEqual(SR.SHOTS.load(store)["fps"], 24.0, "the write ships them")
        self.assertIsNotNone(SR.HANDOFF.load(store), "described")
        snap.restore_scene_wide(store)
        self.assertNotIn(Scope.DELIVERABLE, store.data, "the carrier it made goes")

    def test_a_store_that_holds_a_record_keeps_the_refresh(self):
        store = self._Discarding
        SR.SHOTS.save(store, {"fps": 30.0, "shots": []})
        snap = self._send(store)
        self.assertEqual(snap.scene_wide, {})
        snap.restore_scene_wide(store)
        self.assertEqual(SR.SHOTS.load(store)["fps"], 24.0, "a hand-off refreshes what the scene holds")

    def test_a_pipeline_write_keeps_its_records(self):
        snap = ExportSnapshot.assemble(
            {SR.SHOTS: lambda ctx: SR.SHOTS.make(self.SHOTS)}, ExportContext(mode=ExportContext.PIPELINE)
        )
        snap.commit(self._Discarding)
        self.assertEqual(snap.scene_wide, {})


class TestAStoreThatRefusesTheWrite(_Case):
    """A store that cannot write the scene's carrier without writing over
    another's (blendertk: a module's own-named ``data_export`` parented under
    its group holds the name) refuses it (``SceneStoreBase.WriteRefused``).
    The commit says it ONCE, with its fix and no traceback, notes it for the
    exporter, and leaves each record failed, as stored. Added: 2026-11-08"""

    FIX = "The name is a module's carrier: rename or unparent it."

    class _Refusing(_Store):
        @classmethod
        def write(cls, scope, key, text):
            if Scope(scope) is Scope.DELIVERABLE and text:
                raise SceneStoreBase.WriteRefused(TestAStoreThatRefusesTheWrite.FIX)
            return super().write(scope, key, text)

    def test_a_refusal_is_said_once_and_noted(self):
        producers = {
            SR.LIGHTMAPS: lambda ctx: SR.LIGHTMAPS.make(_lightmaps("wall")),
            SR.SHOTS: lambda ctx: SR.SHOTS.make({"fps": 24.0, "shots": []}),
        }
        snap = ExportSnapshot.assemble(producers, ExportContext())
        with self.assertLogs("pythontk", level="WARNING") as logs:
            snap.commit(self._Refusing)
        said = [line for line in logs.output if self.FIX in line]
        self.assertEqual(len(said), 1, logs.output)
        self.assertNotIn("Traceback", " ".join(logs.output))
        self.assertEqual(snap.failed, {SR.LIGHTMAPS.key, SR.SHOTS.key})
        noted = [n for notes in snap.noted.values() for n in notes if self.FIX in n]
        self.assertEqual(len(noted), 1, snap.noted)
        self.assertEqual(self._Refusing.data, {})


class TestAReportedWriteLeavesItsNotesToTheReport(_Case):
    """An exporter that says a write's notes in a report of its own (the Scene
    Exporter's log, ``SceneTasks._log_snapshot_notes``) states so on the
    context (``ExportContext.reported``): the snapshot then logs none of them,
    and keeps each for the report (:attr:`ExportSnapshot.noted`). Measured
    2026-12-09: every note of a Scene Exporter run was logged twice, once by
    the assembly and once by its report. Added: 2026-12-09"""

    NOTE = "Materials: no family states a rampShader (RAMP)."

    def _producers(self):
        def materials(ctx):
            ctx.note(self.NOTE)
            return None

        return {SR.MATERIALS: materials}

    def _logged(self, call):
        """``(call's result, every pythontk message at WARNING or above)``."""
        said = []
        handler = logging.Handler(level=logging.WARNING)
        handler.emit = lambda record: said.append(record.getMessage())
        log = logging.getLogger("pythontk")
        log.addHandler(handler)
        try:
            return call(), said
        finally:
            log.removeHandler(handler)

    def test_a_reported_write_logs_no_note_and_keeps_each(self):
        snap, said = self._logged(
            lambda: ExportSnapshot.assemble(self._producers(), ExportContext(reported=True))
        )
        self.assertEqual(said, [])
        self.assertEqual(snap.noted, {SR.MATERIALS.key: [self.NOTE]})

    def test_a_write_with_no_report_logs_each_note_once(self):
        _, said = self._logged(
            lambda: ExportSnapshot.assemble(self._producers(), ExportContext())
        )
        self.assertEqual(said, [self.NOTE])

    def test_a_reported_refusal_is_left_to_the_report(self):
        producers = {SR.LIGHTMAPS: lambda ctx: SR.LIGHTMAPS.make(_lightmaps("wall"))}
        snap = ExportSnapshot.assemble(producers, ExportContext(reported=True))
        refusing = TestAStoreThatRefusesTheWrite._Refusing
        _, said = self._logged(lambda: snap.commit(refusing))
        self.assertEqual(said, [])
        noted = [n for notes in snap.noted.values() for n in notes]
        self.assertEqual(noted, [TestAStoreThatRefusesTheWrite.FIX])


class TestARefusedRecordShipsNone(_Case):
    """No write carries a ``lightmaps`` record that reads a map through the
    wrong UVs (lightmaps v3, 2026-11-07). An export's producer notes its
    refusal and publishes none, so the delivered record is cleared -- a raise
    was a failed producer, whose stale stored record shipped. A hand-off,
    which ships the authored record as stored, ships none its host withheld
    (``ExportContext.withheld``) and puts it back after the write. Either
    way the materials read what ships: no lightmaps, so each keeps its
    occlusion. Added: 2026-11-07"""

    WHY = "Lightmaps not published: wall ('UV2' at index 2). Move it."

    def _readers(self, seen):
        """A materials producer that records the lightmaps it would read."""

        def materials(ctx):
            seen.append(ctx.record(SR.LIGHTMAPS, store=_Store))
            return None

        return {SR.MATERIALS: materials}

    def test_the_materials_read_the_lightmaps_this_write_ships(self):
        self.assertEqual(SR.MATERIALS.after, (SR.LIGHTMAPS.key,))
        seen = []
        producers = dict(self._readers(seen))
        producers[SR.LIGHTMAPS] = lambda ctx: SR.LIGHTMAPS.make(_lightmaps("wall"))
        ExportSnapshot.assemble(producers, ExportContext())
        self.assertEqual([o["name"] for o in seen[0]["objects"]], ["wall"])

    def test_an_exports_refusal_is_noted_and_clears_the_record(self):
        SR.LIGHTMAPS.save(_Store, _lightmaps("wall"))  # published before the edit

        def refused():
            ptk.LightmapRecord.check_uv_sets([("wall", "UV2", 2)], fix="Move it.")

        seen = []
        producers = dict(self._readers(seen))
        producers[SR.LIGHTMAPS] = lambda ctx: ptk.LightmapRecord.unless_refused(
            refused, None, note=ctx.note
        )
        snap = ExportSnapshot.assemble(producers, ExportContext())
        self.assertNotIn(SR.LIGHTMAPS.key, snap.failed, "a refusal is no failure")
        self.assertIsNone(snap.produced[SR.LIGHTMAPS.key])
        self.assertEqual(seen, [None], "the materials read no lightmaps")
        self.assertTrue(any("wall ('UV2' at index 2)" in n for n in snap.ctx.notes))
        snap.commit(_Store)
        self.assertIsNone(SR.LIGHTMAPS.load(_Store), "the stale record is cleared")

    def _handoff(self, **kwargs):
        return ExportContext(
            mode=ExportContext.HANDOFF, withheld={SR.LIGHTMAPS.key: self.WHY}, **kwargs
        )

    def test_a_hand_off_ships_none_of_a_withheld_record_and_puts_it_back(self):
        for kwargs in (
            {},
            {"scope": ("|wall",), "nodes": frozenset({"wall", "wallShape"})},
        ):
            with self.subTest(**kwargs):
                _Store.data = {}
                SR.LIGHTMAPS.save(_Store, _lightmaps("wall"))
                SR.SHOTS.save(_Store, {"fps": 24.0, "shots": []})
                stored = SR.LIGHTMAPS.read_text(_Store)
                seen = []
                snap = ExportSnapshot.assemble(
                    self._readers(seen), self._handoff(**kwargs)
                )
                self.assertEqual(seen, [None], "the materials read no lightmaps")
                self.assertEqual(snap.ctx.notes.count(self.WHY), 1, snap.ctx.notes)
                self.assertEqual(snap.noted[SR.LIGHTMAPS.key], [self.WHY])
                snap.commit(_Store)
                self.assertIsNone(SR.LIGHTMAPS.load(_Store), "the write ships none")
                self.assertIsNone(snap.record(SR.LIGHTMAPS))
                handoff = SR.HANDOFF.load(_Store)
                self.assertNotIn(
                    SR.LIGHTMAPS.key, [row.get("part") for row in handoff["assembly"]]
                )
                snap.restore_scene_wide(_Store)
                self.assertEqual(
                    SR.LIGHTMAPS.read_text(_Store), stored, "the scene keeps it"
                )

    def test_a_record_the_assembly_produces_is_its_producers_call(self):
        produced = SR.LIGHTMAPS.make(_lightmaps("wall"))
        ctx = ExportContext(withheld={SR.LIGHTMAPS.key: self.WHY})
        snap = ExportSnapshot.assemble({SR.LIGHTMAPS: lambda ctx: produced}, ctx)
        self.assertEqual(snap.record(SR.LIGHTMAPS), produced.payload)
        self.assertNotIn(self.WHY, snap.ctx.notes)


class TestAnExcludedRecordShipsNone(_Case):
    """A record the exporter leaves out (``ExportContext.excluded``: the Scene
    Exporter's Exclude Audio) ships none in any mode: its producer never runs,
    the stored copy is cleared for the write and put back after it, a reader
    in the assembly reads none, and nothing is noted -- the user's own choice
    is no problem to report. Unlike a withheld record, whose fresh copy is its
    producer's call. Added: 2026-11-25"""

    @staticmethod
    def _audio():
        cue = {"clip": "", "sound": "hit.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}
        return {"version": SR.AUDIO.version, "cues": [cue]}

    def test_its_producer_never_runs_and_the_scene_keeps_its_copy(self):
        for mode in (ExportContext.PIPELINE, ExportContext.HANDOFF):
            with self.subTest(mode=mode):
                _Store.data = {}
                SR.AUDIO.save(_Store, self._audio())
                SR.SHOTS.save(_Store, {"fps": 24.0, "shots": []})
                stored = SR.AUDIO.read_text(_Store)
                ran = []

                def audio(ctx):
                    ran.append(True)
                    return SR.AUDIO.make(self._audio())

                ctx = ExportContext(mode=mode, excluded=frozenset({SR.AUDIO.key}))
                snap = ExportSnapshot.assemble({SR.AUDIO: audio}, ctx)
                self.assertEqual(ran, [], "an excluded record's producer never runs")
                self.assertIsNone(ctx.record(SR.AUDIO, store=_Store), "a reader reads none")
                self.assertEqual(ctx.notes, [], "the run's own choice is not noted")
                snap.commit(_Store)
                self.assertIsNone(SR.AUDIO.load(_Store), "the write ships none")
                handoff = SR.HANDOFF.load(_Store)
                self.assertNotIn(
                    SR.AUDIO.key, [row.get("part") for row in handoff["assembly"]]
                )
                snap.restore_scene_wide(_Store)
                self.assertEqual(SR.AUDIO.read_text(_Store), stored, "the scene keeps it")

    def test_a_copy_this_reader_cannot_decode_ships_none_and_comes_back_whole(self):
        """Cleared by its presence, not by what this reader makes of it: a
        newer version or damaged text decoded as none, so the exclusion
        skipped it and it shipped on the carrier. The restore puts back the
        text exactly as the scene held it. Added: 2026-12-04"""
        texts = (json.dumps({"version": 99, "cues": []}), "{not json")
        for mode in (ExportContext.HANDOFF, ExportContext.PIPELINE):
            for stored in texts:
                with self.subTest(mode=mode, stored=stored):
                    _Store.data = {}
                    SR.AUDIO.write_text(_Store, stored)
                    SR.SHOTS.save(_Store, {"fps": 24.0, "shots": []})
                    ctx = ExportContext(mode=mode, excluded=frozenset({SR.AUDIO.key}))
                    snap = ExportSnapshot.assemble({}, ctx)
                    snap.commit(_Store)
                    self.assertIsNone(SR.AUDIO.read_text(_Store), "the write ships none")
                    snap.restore_scene_wide(_Store)
                    self.assertEqual(SR.AUDIO.read_text(_Store), stored)

    def test_a_scene_with_no_copy_has_nothing_to_put_back(self):
        snap = ExportSnapshot.assemble(
            {SR.AUDIO: lambda ctx: SR.AUDIO.make(self._audio())},
            ExportContext(excluded=frozenset({SR.AUDIO.key})),
        )
        snap.commit(_Store)
        self.assertIsNone(SR.AUDIO.load(_Store))
        self.assertNotIn(SR.AUDIO.key, snap.scene_wide)


class TestEachWriteIsIsolated(_Case):
    """A record whose payload JSON cannot carry (a key that is a tuple) costs
    only itself: the commit fails it, left as stored, and the records after
    it and the handoff block are still written. Its text was encoded outside
    the isolated write, so it raised out of the commit and skipped them all.
    Added: 2026-12-04"""

    @staticmethod
    def _records():
        return (
            SR.LODS.make({"groups": [{"name": "crate", "levels": ["crate_LOD0"]}]}),
            Record(SR.LIGHTMAPS, {"version": SR.LIGHTMAPS.version, (1, 2): "x"}),
            SR.SHADOWS.make({"planes": [{"name": "crate_shadow"}]}),
        )

    def _assert_only_it_failed(self, snap, records):
        lods, lightmaps, shadows = records
        self.assertEqual(snap.failed, {SR.LIGHTMAPS.key})
        self.assertNotIn(SR.LIGHTMAPS.key, snap.written)
        self.assertIsNone(SR.LIGHTMAPS.read_text(_Store), "left as stored: none")
        self.assertEqual(SR.LODS.read_text(_Store), lods.text)
        self.assertEqual(SR.SHADOWS.read_text(_Store), shadows.text)
        self.assertIsNotNone(SR.HANDOFF.load(_Store), "the handoff is stamped")

    def test_a_record_json_cannot_carry_fails_alone(self):
        records = self._records()
        snap = ExportSnapshot.assemble(
            {SR.LODS: lambda ctx: list(records)}, ExportContext()
        )
        self.assertEqual(
            list(snap.produced), [SR.LODS.key, SR.LIGHTMAPS.key, SR.SHADOWS.key]
        )
        with self.assertLogs("pythontk", level="WARNING"):
            snap.commit(_Store)
        self._assert_only_it_failed(snap, records)

    def test_a_publish_and_so_the_restore_fail_it_alone_too(self):
        """``restore_scene_wide`` commits through ``publish``."""
        records = self._records()
        with self.assertLogs("pythontk", level="WARNING"):
            snap = ExportSnapshot.publish(
                _Store, {record.spec: record for record in records}
            )
        self._assert_only_it_failed(snap, records)

    def test_a_number_that_is_not_finite_fails_its_record_alone(self):
        """A deliverable record refuses one (``RecordSpec.encode``)."""
        lods, _, shadows = self._records()
        entry = {"name": "crate", "map": "crate.exr", "scaleOffset": [1.0, 1.0, float("nan"), 0.0]}
        lightmaps = SR.LIGHTMAPS.make({"objects": [entry]})
        records = (lods, lightmaps, shadows)
        snap = ExportSnapshot.assemble(
            {SR.LODS: lambda ctx: list(records)}, ExportContext()
        )
        with self.assertLogs("pythontk", level="WARNING") as logs:
            snap.commit(_Store)
        self._assert_only_it_failed(snap, records)
        self.assertIn("not finite", "\n".join(logs.output))

    def test_a_tool_reads_what_its_publish_stored_never_its_record_again(self):
        """A tool's authoring publish returned its record's ``text``, which
        encodes again: the commit had refused the non-finite number, said, and
        the tool raised it out of a bake or an export. ``published`` answers
        what the commit stored -- ``None`` for one it refused, left as stored,
        said once with its reason, and for one it cleared. Added: 2026-12-09"""
        entry = {"name": "crate", "map": "crate.exr", "scaleOffset": [1.0, 1.0, float("nan"), 0.0]}
        refused = SR.LIGHTMAPS.make({"objects": [entry]})
        shadows = SR.SHADOWS.make({"planes": [{"name": "crate_shadow"}]})
        with self.assertLogs("pythontk", level="WARNING") as logs:
            snap = ExportSnapshot.publish(
                _Store, {SR.LIGHTMAPS: refused, SR.SHADOWS: shadows, SR.LODS: None}
            )
        self.assertIsNone(snap.published(SR.LIGHTMAPS), "refused: nothing published")
        self.assertIsNone(SR.LIGHTMAPS.read_text(_Store), "left as stored: none")
        self.assertEqual(snap.published(SR.SHADOWS.key), shadows.text)
        self.assertIsNone(snap.published(SR.LODS), "cleared")
        said = [r for r in logs.records if SR.LIGHTMAPS.key in r.getMessage()]
        self.assertEqual(len(said), 1, logs.output)
        self.assertIn("not finite", said[0].getMessage(), "the reason in the line itself")
        self.assertIsNone(said[0].exc_info, "a refusal, not a fault: no traceback")


    def test_a_scoped_record_json_cannot_carry_costs_only_itself(self):
        """A scoped assembly compares each record with its whole-scene copy by
        text, outside the isolated run: a payload JSON cannot carry raised out
        of the assembly, and nothing was exported. The record keeps its
        narrowed copy, as one whose producer fails does, and the commit fails
        it alone."""
        payload = _shadows("KEEP_shadow")
        payload["planes"][0]["intensity"] = float("nan")
        shots = SR.SHOTS.make({"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 9}]})
        producers = {
            SR.SHADOWS: lambda ctx: SR.SHADOWS.make(dict(payload)),
            SR.SHOTS: lambda ctx: shots,
        }
        ctx = ExportContext(scope=("|KEEP",), nodes=frozenset({"KEEP", "KEEP_shadow"}))
        with self.assertLogs("pythontk", level="WARNING"):
            snap = ExportSnapshot.assemble(producers, ctx)
            snap.commit(_Store)
        self.assertEqual(snap.failed, {SR.SHADOWS.key})
        self.assertNotIn(SR.SHADOWS.key, snap.scene_wide)
        self.assertEqual(SR.SHOTS.read_text(_Store), shots.text, "the others still ship")


class TestAStoredCopyThatStatesNan(_Case):
    """A scene saved before a delivered record refused NaN can store one that
    states it. A write that narrows such a copy, or whose whole-scene record
    states it, kept a decoded copy to put back and encoded it again: the
    encode now refuses, so the restore failed and the scene was left holding
    the narrowed copy, the other nodes' entries gone. The scene's text comes
    back exactly, never encoded again. Added: 2026-12-04"""

    NODES = frozenset({"KEEP", "KEEP_shadow"})

    @staticmethod
    def _stored(nan_on):
        payload = dict(_shadows("KEEP_shadow", "OTHER_shadow"), version=SR.SHADOWS.version)
        next(p for p in payload["planes"] if p["name"] == nan_on)["intensity"] = float("nan")
        text = json.dumps(payload)
        SR.SHADOWS.write_text(_Store, text)
        return text

    def _handoff(self):
        return ExportContext(mode=ExportContext.HANDOFF, scope=("|KEEP",), nodes=self.NODES)

    def test_a_hand_off_puts_back_a_stored_copy_that_states_nan(self):
        """NaN on an entry the write does not ship: the narrowed copy ships."""
        text = self._stored("OTHER_shadow")
        snap = ExportSnapshot.assemble({}, self._handoff())
        snap.commit(_Store)
        self.assertEqual([p["name"] for p in SR.SHADOWS.load(_Store)["planes"]], ["KEEP_shadow"])
        snap.restore_scene_wide(_Store)
        self.assertEqual(SR.SHADOWS.read_text(_Store), text)

    def test_a_narrowed_copy_that_states_nan_ships_none_and_comes_back(self):
        """NaN on an entry the write ships: a delivered record refuses it, so
        none of the record ships (said) -- never the whole stored copy, with
        the entries of nodes that do not ship."""
        text = self._stored("KEEP_shadow")
        snap = ExportSnapshot.assemble({}, self._handoff())
        with self.assertLogs("pythontk", level="WARNING") as logs:
            snap.commit(_Store)
        self.assertIsNone(SR.SHADOWS.read_text(_Store))
        self.assertIn("not finite", "\n".join(logs.output))
        snap.restore_scene_wide(_Store)
        self.assertEqual(SR.SHADOWS.read_text(_Store), text)

    def test_a_scoped_export_puts_back_the_stored_copy_when_the_whole_scenes_states_nan(self):
        """The producer's record for the whole scene cannot be written back,
        so the scene keeps what it stored -- as an unscoped export, whose
        write of it fails, leaves it -- and none where it stored none."""
        planes = [{"name": "KEEP_shadow"}, {"name": "OTHER_shadow", "intensity": float("nan")}]
        producers = {
            SR.SHADOWS: lambda ctx: SR.SHADOWS.make({"planes": [dict(p) for p in planes]})
        }
        ctx = ExportContext(scope=("|KEEP",), nodes=self.NODES)
        for text in (self._stored("OTHER_shadow"), None):
            with self.subTest(stored=bool(text)):
                if text is None:
                    _Store.data = {}
                with self.assertLogs("pythontk", level="WARNING"):
                    snap = ExportSnapshot.assemble(producers, ctx)
                snap.commit(_Store)
                self.assertEqual([p["name"] for p in SR.SHADOWS.load(_Store)["planes"]], ["KEEP_shadow"])
                snap.restore_scene_wide(_Store)
                self.assertEqual(SR.SHADOWS.read_text(_Store), text)


class TestWriterUnits(_Case):
    """The writer states its unit, once; every producer labels its record with
    it and converts nothing. Measured 2026-10-17: Blender's native glTF writer
    ignores scale_length and an FBX written with apply_unit_scale off ships
    one BU as one meter, while every record was labeled with the scene's."""

    def setUp(self):
        super().setUp()
        rows = dict(ExportContext.WRITER_UNITS)
        self.addCleanup(lambda: ExportContext.WRITER_UNITS.clear() or ExportContext.WRITER_UNITS.update(rows))

    def test_each_writer_states_the_metres_one_scene_unit_is_in_its_file(self):
        """The base declares the table's shape and holds no host's rows: each
        host library registers its own writers', and every reader asks the
        table. Added: 2026-10-31; the rows moved to their hosts 2026-12-09."""
        ExportContext.register_writer_units("here", {
            "native": lambda scene, options: scene,
            "scaled": lambda scene, options: scene * float(options.get("scale", 1.0)),
        })
        unit = ExportContext.writer_unit
        self.assertEqual(unit("here", "native", 0.01), 0.01)
        self.assertAlmostEqual(unit("here", "scaled", 0.01, {"scale": 2.0}), 0.02)
        with self.assertRaisesRegex(KeyError, "register_writer_units"):
            unit("here", "obj", 0.01)

    def test_a_second_registration_replaces_that_hosts_rows_alone(self):
        """A host library imported again (a reload, a harness purging it)
        states its rows anew: a row it no longer states goes, and another
        host's stay. Added: 2026-12-09"""
        ExportContext.register_writer_units("here", {"a": lambda s, o: s, "b": lambda s, o: s})
        ExportContext.register_writer_units("there", {"a": lambda s, o: 1.0})
        ExportContext.register_writer_units("here", {"a": lambda s, o: 2 * s})
        self.assertEqual(ExportContext.writer_unit("here", "a", 0.5), 1.0)
        self.assertEqual(ExportContext.writer_unit("there", "a", 0.5), 1.0)
        with self.assertRaises(KeyError):
            ExportContext.writer_unit("here", "b", 0.5)

    def test_a_record_takes_the_writers_label_else_the_scenes(self):
        """Added: 2026-10-31"""
        read = []

        def scene():
            read.append(True)
            return 0.01

        self.assertEqual(ExportContext(unit_scale=1.0).unit(scene), 1.0)
        self.assertEqual(read, [], "the scene's unit is read only without a writer's")
        self.assertEqual(ExportContext().unit(scene), 0.01)


class TestTheCommitStatesTheLighting(_Case):
    """The commit writes the ``rendering`` record -- the lighting the scene
    was approved under, the export's choices over the recipe, gated by the
    records the write ships -- and the note naming each record it holds by
    size and each the write left out of the scene and why. A write holding no
    record holds neither, a stale copy of each cleared. Added: 2026-12-05"""

    CHOSEN = {"lightmappedMaterials": {"envMapIntensity": 0.5}}

    def _commit(self, ctx, store=_Store):
        snap = ExportSnapshot.assemble(
            {SR.LIGHTMAPS: lambda ctx: SR.LIGHTMAPS.make(_lightmaps("wall"))}, ctx
        )
        snap.commit(store)
        return snap

    def test_the_rendering_record_is_the_exports_choices_over_the_recipe(self):
        snap = self._commit(ExportContext(rendering=self.CHOSEN))
        held = {SR.LIGHTMAPS.key: SR.LIGHTMAPS.load(_Store)}
        expected = ptk.HandoffRecord.rendering_record(self.CHOSEN, held)
        self.assertEqual(SR.RENDERING.load(_Store), expected)
        self.assertEqual(expected["lightmappedMaterials"]["envMapIntensity"], 0.5)
        self.assertEqual(snap.written[SR.RENDERING.key], SR.RENDERING.read_text(_Store))

    def test_the_note_names_each_record_by_size(self):
        self._commit(ExportContext(source={"application": "maya"}))
        note = SR.HANDOFF.load(_Store)
        self.assertEqual(note["version"], ptk.HandoffRecord.VERSION)
        self.assertEqual(
            note["records"],
            {
                key: len(SR.resolve(key).read_text(_Store).encode("utf-8"))
                for key in (SR.LIGHTMAPS.key, SR.RENDERING.key)
            },
        )
        self.assertEqual(note["left_out"], [])
        self.assertEqual(note["extras"], {"source": {"application": "maya"}})
        self.assertNotIn("rendering", note)

    def test_the_note_names_what_the_write_left_out_and_why(self):
        why = "Lightmaps not published: wall ('UV2' at index 2). Move it."
        SR.LIGHTMAPS.save(_Store, _lightmaps("wall"))
        SR.SHOTS.save(_Store, {"fps": 24.0, "shots": []})
        cue = {"clip": "", "sound": "hit.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}
        SR.AUDIO.save(_Store, {"version": SR.AUDIO.version, "cues": [cue]})
        ctx = ExportContext(
            mode=ExportContext.HANDOFF,
            withheld={SR.LIGHTMAPS.key: why},
            excluded=frozenset({SR.AUDIO.key}),
        )
        ExportSnapshot.assemble({}, ctx).commit(_Store)
        self.assertEqual(
            SR.HANDOFF.load(_Store)["left_out"],
            [f"lightmaps: {why}", "audio: excluded by the exporter's settings"],
        )

    def test_what_a_producer_leaves_out_by_rule_is_in_the_note_and_no_problem(self):
        """A producer that ships less than the scene holds by rule (narration,
        which plays from the sheet's files) says so on the context: the note
        names it for a reader holding the file alone, and no warning does,
        since nothing is wrong. Added: 2026-12-06"""
        cue = {"clip": "", "sound": "hit.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}

        def audio(ctx):
            ctx.leave_out(SR.AUDIO, "the line plays elsewhere")
            return SR.AUDIO.make({"cues": [cue]})

        ctx = ExportContext()
        for _ in range(2):  # one assembly's, like the notes
            ExportSnapshot.assemble({SR.AUDIO: audio}, ctx).commit(_Store)
            self.assertEqual(SR.HANDOFF.load(_Store)["left_out"], ["audio: the line plays elsewhere"])
            self.assertEqual(ctx.notes, [])

    def test_a_write_holding_no_record_holds_neither(self):
        SR.RENDERING.save(_Store, ptk.HandoffRecord.rendering_record())
        SR.HANDOFF.write_text(_Store, json.dumps(ptk.HandoffRecord.block("fbx", [])))
        snap = ExportSnapshot.assemble({}, ExportContext(rendering=self.CHOSEN))
        snap.commit(_Store)
        self.assertIsNone(SR.RENDERING.read_text(_Store))
        self.assertIsNone(SR.HANDOFF.read_text(_Store))
        self.assertIsNone(snap.written[SR.RENDERING.key])
        self.assertIsNone(snap.written[SR.HANDOFF.key])


if __name__ == "__main__":
    unittest.main()

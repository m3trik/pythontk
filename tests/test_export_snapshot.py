# !/usr/bin/python
# coding=utf-8
"""ExportContext / ExportSnapshot -- what a write ships, decided once.

Every export writes data for the objects it ships, unless the whole scene is
relevant (the shots, the audio: timeline-level). The host names the nodes the
write ships once (``ExportContext.nodes``) and the snapshot narrows every
export-scoped record by them: the copy its producer returns, and what stands of
the stored one (``test_stored_entries``). A write composes what its file states and
changes no store (:meth:`_Case.compose`).

Runs against an in-memory store; the hosts fill ``nodes`` and are pinned by
their own suites (mayatk / blendertk ``test_fbx_utils``).
"""

import copy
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

    def compose(self, producers, ctx=None, store=_Store, only=None):
        """A write: its snapshot, and the records its file states."""
        before = copy.deepcopy(_Store.data)
        snap = ExportSnapshot.assemble(producers, ctx, only)
        file = {key: json.loads(text) for key, text in snap.compose(store).items()}
        self.assertEqual(_Store.data, before, "a write changes no store")
        return snap, file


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
        ctx = ExportContext(nodes=frozenset({"grp|NS:cube", "grp|NS:cube|cubeShape", "ball"}))
        for name in ("NS:cube", "cube", "|grp|NS:cube", "|grp|NS:cube|cubeShape", "ball"):
            self.assertTrue(ctx.ships(name), name)
        # Another namespace's node of that leaf does not ship (BACKLOG 2026-12-04), nor
        # one of that name elsewhere.
        for name in ("floor", "", None, "cube1", "OTHER:cube", "|other|NS:cube"):
            self.assertFalse(ctx.ships(name), name)

    def test_no_nodes_ships_everything(self):
        self.assertTrue(ExportContext().ships("anything"))
        self.assertTrue(ExportContext(scope=("|a",)).ships("b"), "scope alone names no node")

    def test_a_write_holds_the_data_node_where_what_it_ships_does(self):
        ships = lambda *nodes: ExportContext(nodes=frozenset(nodes)).ships_carrier  # noqa: E731
        self.assertTrue(ExportContext().ships_carrier, "the whole scene")
        self.assertTrue(ships("Crate", "data_export") and ships("Set|M:data_export"), "a module's too")
        self.assertFalse(ships("Crate") or ships(), "none of it")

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
        the rigs whose joints it ships.
        Added: 2026-10-31"""
        rigs = {"rigs": [_rig("door", "hinge"), _rig("lid", "lid_jnt")]}
        producers = {SR.ARTICULATION: lambda ctx: SR.ARTICULATION.make(rigs)}
        ctx = ExportContext(scope=("|door_grp",), nodes=frozenset({"door_grp", "hinge"}))
        snap, file = self.compose(producers, ctx)
        self.assertEqual([r["name"] for r in snap.record(SR.ARTICULATION)["rigs"]], ["door"])
        self.assertEqual([r["name"] for r in file[SR.ARTICULATION.key]["rigs"]], ["door"])

    def test_a_record_none_of_whose_nodes_ships_is_none(self):
        producers = {SR.SHADOWS: lambda ctx: SR.SHADOWS.make(_shadows("DROP_shadow"))}
        snap, file = self.compose(producers, ExportContext(scope=("|KEEP",), nodes=frozenset({"KEEP"})))
        self.assertIsNone(snap.record(SR.SHADOWS))
        self.assertNotIn(SR.SHADOWS.key, file)

    def test_a_timeline_record_ships_whole(self):
        shots = {"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 9}]}
        _, file = self.compose(
            {SR.SHOTS: lambda ctx: SR.SHOTS.make(shots)},
            ExportContext(scope=("|x",), nodes=frozenset({"x"})),
        )
        self.assertEqual(len(file[SR.SHOTS.key]["shots"]), 1)


class TestStoredCopy(_Case):
    """What the scene has stored of an authored record ships narrowed too.
    Measured 2026-10-31 (a fresh host, two cubes, the engine bridge sending
    one): the FBX named both cubes' lightmaps and the other cube's shadow
    plane, and embedded their maps."""

    def _stored(self):
        SR.LIGHTMAPS.save(_Store, _lightmaps("KEEP_cube", "DROP_cube"))
        SR.SHADOWS.save(_Store, _shadows("DROP_cube_shadow"))
        SR.SHOTS.save(_Store, {"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 5}]})

    def _scoped(self, nodes=frozenset({"KEEP_cube", "KEEP_cubeShape"})):
        return ExportContext(scope=("|KEEP_cube",), nodes=nodes)

    def test_a_scoped_write_ships_the_stored_copy_narrowed(self):
        """Whether its producer states nothing or none ran; a derived record is its
        producer's alone, once asked. Added: 2026-10-31"""
        self._stored()
        for producers in ({SR.LIGHTMAPS: lambda ctx: None, SR.SHOTS: lambda ctx: None}, {}):
            snap, file = self.compose(producers, self._scoped())
            self.assertEqual([o["name"] for o in file[SR.LIGHTMAPS.key]["objects"]], ["KEEP_cube"])
            self.assertNotIn(SR.SHADOWS.key, file, "no plane it ships: none")
            self.assertEqual(SR.SHOTS.key in file, not producers)
            self.assertEqual(snap.record(SR.LIGHTMAPS), file[SR.LIGHTMAPS.key], "the snapshot is what shipped")
            # The post-write embed names what ships alone.
            self.assertEqual(SR.named_files(snap.channels()), ["KEEP_cube_Lightmap.exr"])

    def test_a_write_that_names_no_node_ships_every_entry(self):
        self._stored()
        for ctx in (ExportContext(), ExportContext(scope=("|KEEP_cube",))):
            _, file = self.compose({}, ctx)
            self.assertEqual(len(file[SR.LIGHTMAPS.key]["objects"]), 2)

    def test_what_a_tool_of_a_persons_own_keeps_on_the_carrier_ships_as_it_stands(self):
        _Store.data = {Scope.DELIVERABLE: {"studio_note": "as is", "fbx_takes": "retired", "weight": 0.5}}
        snap = ExportSnapshot.assemble({}, ExportContext())
        self.assertEqual(snap.compose(_Store)["studio_note"], "as is")
        self.assertEqual(set(snap.written) & {"fbx_takes", "weight"}, set())
        self.assertIn("studio_note", snap.record(SR.HANDOFF)["records"])

    def test_an_authoring_publish_never_narrows(self):
        self._stored()
        ExportSnapshot.publish(
            _Store,
            {SR.SHOTS: {"fps": 24.0, "shots": []}},
            ExportContext(mode=ExportContext.AUTHORING, nodes=frozenset({"x"})),
        )
        self.assertEqual(len(SR.LIGHTMAPS.load(_Store)["objects"]), 2)


class TestAWriteChangesNoStore(_Case):
    """A write composes what its file states and leaves the scene as it is, so a
    cancel at any step loses nothing (:meth:`_Case.compose` holds every other test's
    write to it). Measured 2026-12-26: a cancel while a write put back what it had set
    aside lost records for good. Added: 2026-12-26"""

    def test_one_is_never_committed(self):
        snap = ExportSnapshot.assemble({SR.SHOTS: lambda ctx: SR.SHOTS.make({"fps": 24.0, "shots": []})})
        with self.assertRaisesRegex(RuntimeError, "compose"):
            snap.commit(_Store)
        self.assertEqual(_Store.data, {})

    def test_a_scene_that_holds_nothing_still_ships_what_its_producers_state(self):
        _, file = self.compose({SR.SHOTS: lambda ctx: SR.SHOTS.make({"fps": 24.0, "shots": []})})
        self.assertEqual(sorted(file), sorted([SR.SHOTS.key, SR.RENDERING.key, SR.HANDOFF.key]))


class TestALostRecordShipsNone(_Case):
    """A record this write cannot state ships none, never the copy the scene
    stored: that one is of an earlier publish. Its producer failed, or its
    payload has no JSON: one rule. Every other record ships, and the record is named:
    noted, in the file's note, and in :attr:`ExportSnapshot.lost` for the exporter's
    result. Measured 2026-12-25 in both hosts: the file held the old record under a
    plain "EXPORT SUCCESSFUL". Added: 2026-12-25"""

    KEEP = {"scope": ("|KEEP",), "nodes": frozenset({"KEEP", "KEEP_shape"})}

    @staticmethod
    def _failing(ctx):
        raise FileNotFoundError("no map at X:/someone/maps/ao.png")

    @staticmethod
    def _unwritable(ctx):
        return Record(SR.VISIBILITY, {"version": SR.VISIBILITY.version, (1, 2): "x"})

    def _shots(self, ctx):
        return SR.SHOTS.make({"fps": 24.0, "shots": []})

    def test_the_file_states_none_and_says_so(self):
        key = SR.VISIBILITY.key
        old = SR.VISIBILITY.make({"tracks": [{"node": "OLD"}]}).text
        for producer in (self._failing, self._unwritable):
            for scoped in ({}, self.KEEP):
                for stored in ({}, {Scope.DELIVERABLE: {key: old}}):
                    with self.subTest(producer.__name__, scoped=bool(scoped), stored=bool(stored)):
                        _Store.data = copy.deepcopy(stored)
                        with self.assertLogs("pythontk", level="WARNING") as logs:
                            snap, file = self.compose(
                                {SR.VISIBILITY: producer, SR.SHOTS: self._shots}, ExportContext(**scoped)
                            )
                        self.assertNotIn(key, file, "the write ships none")
                        self.assertEqual(file[SR.SHOTS.key]["fps"], 24.0, "the others ship")
                        self.assertEqual(list(snap.lost), [key])
                        named = [line for line in logs.output if key in line]
                        self.assertEqual(len(named), 1, logs.output)
                        self.assertIn("holds none of it", named[0])
                        self.assertEqual(len(snap.noted[key]), 1, snap.noted)
                        self.assertIn(f"{key} (FAILED, left out)", snap.summary())
                        self.assertNotIn(key, snap.channels(), "nor does a sidecar state it")
                        left_out = file[SR.HANDOFF.key]["left_out"]
                        self.assertTrue(any(x.startswith(f"{key}: ") for x in left_out), left_out)
                        self.assertNotIn("X:/", json.dumps(left_out), "no path of the machine")

    def test_a_reader_of_it_reads_none_as_the_file_does(self):
        SR.LIGHTMAPS.save(_Store, _lightmaps("wall"))
        seen = []

        def materials(ctx):
            seen.append(ctx.record(SR.LIGHTMAPS, store=_Store))

        table = {SR.LIGHTMAPS: self._failing, SR.MATERIALS: materials}
        with self.assertLogs("pythontk", level="WARNING"):
            ExportSnapshot.assemble(table, ExportContext())
        self.assertEqual(seen, [None])

    def test_a_tools_own_publish_leaves_it_as_stored(self):
        class Locked(_Store):
            @classmethod
            def write(cls, scope, key, text):
                if key == SR.VISIBILITY.key:
                    raise RuntimeError(f"{key} is locked")
                return super().write(scope, key, text)

        good = SR.VISIBILITY.make({"tracks": [{"node": "KEEP"}]})
        for record, store in ((self._unwritable(None), _Store), (good, Locked)):
            with self.subTest(store=store.__name__):
                old = SR.VISIBILITY.make({"tracks": [{"node": "OLD"}]}).text
                _Store.data = {Scope.DELIVERABLE: {SR.VISIBILITY.key: old}}
                with self.assertLogs("pythontk", level="WARNING"):
                    snap = ExportSnapshot.publish(store, {SR.VISIBILITY: record})
                self.assertEqual(SR.VISIBILITY.read_text(_Store), old)
                self.assertEqual(dict(snap.lost), {})
                self.assertIn("left as stored", snap.summary())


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

    def test_a_record_the_store_does_not_take_is_left_to_the_report(self):
        class Stuck(_Store):
            @classmethod
            def write(cls, scope, key, text):
                raise RuntimeError("no room")

        producers = {SR.LIGHTMAPS: lambda ctx: SR.LIGHTMAPS.make(_lightmaps("wall"))}
        ctx = ExportContext(mode=ExportContext.AUTHORING, reported=True)
        snap = ExportSnapshot.assemble(producers, ctx)
        _, said = self._logged(lambda: snap.commit(Stuck))
        self.assertEqual(said, [])
        noted = [n for notes in snap.noted.values() for n in notes]
        self.assertEqual([("no room" in n) for n in noted], [True], noted)


class TestARefusedRecordShipsNone(_Case):
    """No write carries a ``lightmaps`` record that reads a map through the
    wrong UVs (lightmaps v3, 2026-11-07). Its producer refuses it
    (``ExportContext.withhold``): the write ships none, what the scene stored
    neither, which it keeps for when the UVs are put right, and the materials read what ships: no lightmaps, so each keeps its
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

    @staticmethod
    def _refusing(ctx):
        """The lightmaps producer of a scene whose set moved (each host's)."""

        def refused():
            ptk.LightmapRecord.check_uv_sets([("wall", "UV2", 2)], fix="Move it.")

        return ptk.LightmapRecord.unless_refused(
            refused, None, note=lambda why: ctx.withhold(SR.LIGHTMAPS, why)
        )

    def test_a_write_ships_none_of_a_refused_record(self):
        for kwargs in (
            {},
            {"scope": ("|wall",), "nodes": frozenset({"wall", "wallShape"})},
        ):
            with self.subTest(**kwargs):
                _Store.data = {}
                SR.LIGHTMAPS.save(_Store, _lightmaps("wall"))
                SR.SHOTS.save(_Store, {"fps": 24.0, "shots": []})
                seen = []
                snap, file = self.compose(
                    {**self._readers(seen), SR.LIGHTMAPS: self._refusing}, ExportContext(**kwargs)
                )
                self.assertNotIn(SR.LIGHTMAPS.key, snap.failed, "a refusal is no failure")
                self.assertEqual(seen, [None], "the materials read no lightmaps")
                self.assertEqual(len(snap.ctx.notes), 1, snap.ctx.notes)
                self.assertIn("wall ('UV2' at index 2)", snap.ctx.notes[0])
                self.assertEqual(snap.noted[SR.LIGHTMAPS.key], snap.ctx.notes)
                self.assertNotIn(SR.LIGHTMAPS.key, file, "the write ships none")
                self.assertIsNone(snap.record(SR.LIGHTMAPS))

    def test_a_refusal_is_one_assemblys(self):
        """A context used again states what its producers say now."""
        produced, ctx = SR.LIGHTMAPS.make(_lightmaps("wall")), ExportContext()
        ExportSnapshot.assemble({SR.LIGHTMAPS: self._refusing}, ctx)
        self.assertIn(SR.LIGHTMAPS.key, ctx.withheld)
        snap = ExportSnapshot.assemble({SR.LIGHTMAPS: lambda ctx: produced}, ctx)
        self.assertEqual((snap.record(SR.LIGHTMAPS), ctx.withheld), (produced.payload, {}))

    def test_a_tools_own_publish_leaves_the_stored_record(self):
        """A bake or a revert whose record is refused states nothing: the scene
        keeps its record, which every write refuses for itself, less what the
        revert took back."""
        SR.LIGHTMAPS.save(_Store, _lightmaps("wall", "floor"))
        ExportSnapshot.publish(_Store, {SR.LIGHTMAPS: None}, taken_back={SR.LIGHTMAPS: ["floor"]})
        self.assertEqual([o["name"] for o in SR.LIGHTMAPS.load(_Store)["objects"]], ["wall"])


class TestAnExcludedRecordShipsNone(_Case):
    """A record the exporter leaves out (``ExportContext.excluded``: the Scene
    Exporter's Exclude Audio) ships none: its producer never runs, a reader in the assembly reads none, and nothing is noted -- the user's own choice
    is no problem to report. Added: 2026-11-25"""

    @staticmethod
    def _audio():
        cue = {"clip": "", "sound": "hit.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}
        return {"version": SR.AUDIO.version, "cues": [cue]}

    def test_its_producer_never_runs_and_the_scene_keeps_its_copy(self):
        SR.AUDIO.save(_Store, self._audio())
        ran = []

        def audio(ctx):
            ran.append(True)
            return SR.AUDIO.make(self._audio())

        ctx = ExportContext(excluded=frozenset({SR.AUDIO.key}), stored=True)
        shots = SR.SHOTS.make({"fps": 24.0, "shots": []})
        _, file = self.compose({SR.AUDIO: audio, SR.SHOTS: lambda ctx: shots}, ctx)
        self.assertEqual(ran, [], "an excluded record's producer never runs")
        self.assertIsNone(ctx.record(SR.AUDIO, store=_Store), "a reader reads none")
        self.assertEqual(ctx.notes, [], "the run's own choice is not noted")
        self.assertNotIn(SR.AUDIO.key, file, "the write ships none")
        note = file[SR.HANDOFF.key]
        self.assertNotIn(SR.AUDIO.key, [row.get("part") for row in note["assembly"]])
        self.assertEqual(note["left_out"], [f"{SR.AUDIO.key}: {ptk.HandoffRecord.EXCLUDED}"])

    def test_a_copy_this_reader_cannot_decode_ships_none(self):
        """By its presence, not by what this reader makes of it: a newer version or
        damaged text decoded as none, so the exclusion skipped it and it shipped on
        the carrier. Added: 2026-12-04"""
        for stored in (json.dumps({"version": 99, "cues": []}), "{not json"):
            with self.subTest(stored=stored):
                _Store.data = {Scope.DELIVERABLE: {SR.AUDIO.key: stored, "note": "x"}}
                snap = ExportSnapshot.assemble({}, ExportContext(excluded=frozenset({SR.AUDIO.key})))
                self.assertNotIn(SR.AUDIO.key, snap.compose(_Store))
                self.assertEqual(len(snap.record(SR.HANDOFF)["left_out"]), 1)


class TestEachWriteIsIsolated(_Case):
    """A record whose payload JSON cannot carry (a key that is a tuple) costs
    only itself: it fails, and the records after
    it and the handoff block are still stated. Its text was encoded outside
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
        self.assertEqual(snap.written[SR.LODS.key], lods.text)
        self.assertEqual(snap.written[SR.SHADOWS.key], shadows.text)
        self.assertIsNotNone(snap.written[SR.HANDOFF.key], "the note is stated")

    def test_a_record_json_cannot_carry_fails_alone(self):
        records = self._records()
        with self.assertLogs("pythontk", level="WARNING"):
            snap, _ = self.compose({SR.LODS: lambda ctx: list(records)})
        self._assert_only_it_failed(snap, records)
        with self.assertLogs("pythontk", level="WARNING"):
            snap = ExportSnapshot.publish(_Store, {record.spec: record for record in records})
        self._assert_only_it_failed(snap, records)
        self.assertIsNone(SR.LIGHTMAPS.read_text(_Store), "left as stored: none")

    def test_a_number_that_is_not_finite_fails_its_record_alone(self):
        """A deliverable record refuses one (``RecordSpec.encode``), one the scene has
        stored since before it did too, where the write ships its entry."""
        lods, _, shadows = self._records()
        entry = {"name": "crate", "map": "crate.exr", "scaleOffset": [1.0, 1.0, float("nan"), 0.0]}
        lightmaps = SR.LIGHTMAPS.make({"objects": [entry]})
        records = (lods, lightmaps, shadows)
        with self.assertLogs("pythontk", level="WARNING") as logs:
            snap, _ = self.compose({SR.LODS: lambda ctx: list(records)})
        self._assert_only_it_failed(snap, records)
        self.assertIn("not finite", "\n".join(logs.output))

        stored = {**_lightmaps("crate", "wall"), "version": SR.LIGHTMAPS.version}
        stored["objects"][0].update(entry)
        SR.LIGHTMAPS.write_text(_Store, json.dumps(stored))
        text = SR.LIGHTMAPS.read_text(_Store)
        wall, crate = (ExportContext(nodes=frozenset({n})) for n in ("wall", "crate"))
        snap = ExportSnapshot.assemble({}, wall)
        self.assertEqual(len(json.loads(snap.compose(_Store)[SR.LIGHTMAPS.key])["objects"]), 1)
        with self.assertLogs("pythontk", level="WARNING"):
            snap = ExportSnapshot.assemble({}, crate)
            self.assertNotIn(SR.LIGHTMAPS.key, snap.compose(_Store))
        self.assertEqual(SR.LIGHTMAPS.read_text(_Store), text)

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


class TestAWriteStatesTheLighting(_Case):
    """A write states the ``rendering`` record -- the lighting the scene
    was approved under, the export's choices over the recipe, gated by the
    records the write ships -- and the note naming each record it holds by
    size and each the write left out of the scene and why. A write holding no
    record holds neither. Added: 2026-12-05"""

    CHOSEN = {"lightmappedMaterials": {"envMapIntensity": 0.5}}

    def _write(self, ctx):
        return self.compose({SR.LIGHTMAPS: lambda ctx: SR.LIGHTMAPS.make(_lightmaps("wall"))}, ctx)

    def test_the_rendering_record_is_the_exports_choices_over_the_recipe(self):
        _, file = self._write(ExportContext(rendering=self.CHOSEN))
        held = {SR.LIGHTMAPS.key: file[SR.LIGHTMAPS.key]}
        expected = ptk.HandoffRecord.rendering_record(self.CHOSEN, held)
        self.assertEqual(file[SR.RENDERING.key], expected)
        self.assertEqual(expected["lightmappedMaterials"]["envMapIntensity"], 0.5)

    def test_the_note_names_each_record_by_size(self):
        snap, file = self._write(ExportContext(source={"application": "maya"}))
        note = file[SR.HANDOFF.key]
        self.assertEqual(note["version"], ptk.HandoffRecord.VERSION)
        self.assertEqual(
            note["records"],
            {key: len(snap.written[key].encode("utf-8")) for key in (SR.LIGHTMAPS.key, SR.RENDERING.key)},
        )
        self.assertEqual(note["left_out"], [])
        self.assertEqual(note["extras"], {"source": {"application": "maya"}})
        self.assertNotIn("rendering", note)

    def test_the_note_names_what_the_write_left_out_and_why(self):
        why = "Lightmaps not published: wall ('UV2' at index 2). Move it."
        SR.LIGHTMAPS.save(_Store, _lightmaps("wall"))
        cue = {"clip": "", "sound": "hit.wav", "time": 0.5, "offset": 0.0, "stop": 1.0}
        SR.AUDIO.save(_Store, {"version": SR.AUDIO.version, "cues": [cue]})
        table = {
            SR.LIGHTMAPS: lambda ctx: ctx.withhold(SR.LIGHTMAPS, why),
            SR.SHOTS: lambda ctx: SR.SHOTS.make({"fps": 24.0, "shots": []}),
        }
        _, file = self.compose(table, ExportContext(excluded=frozenset({SR.AUDIO.key})))
        self.assertEqual(
            file[SR.HANDOFF.key]["left_out"],
            ["audio: excluded by the exporter's settings", f"lightmaps: {why}"],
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
            _, file = self.compose({SR.AUDIO: audio}, ctx)
            self.assertEqual(file[SR.HANDOFF.key]["left_out"], ["audio: the line plays elsewhere"])
            self.assertEqual(ctx.notes, [])

    def test_a_write_holding_no_record_holds_neither_and_a_publish_clears_them(self):
        def stale():
            SR.RENDERING.save(_Store, ptk.HandoffRecord.rendering_record())
            SR.HANDOFF.write_text(_Store, json.dumps(ptk.HandoffRecord.block("fbx", [])))

        stale()
        self.assertEqual(self.compose({}, ExportContext(rendering=self.CHOSEN))[1], {})
        snap = ExportSnapshot.publish(_Store, {SR.LODS: None})
        self.assertIsNone(SR.RENDERING.read_text(_Store))
        self.assertIsNone(SR.HANDOFF.read_text(_Store))
        self.assertIsNone(snap.written[SR.RENDERING.key])
        self.assertIsNone(snap.written[SR.HANDOFF.key])


class TestAWriteNamesTheScenesNewFiles(_Case):
    """A file written straight into the project since the last save is the
    scene's to write over, until a file that is written
    may name it (``PendingFiles.settle``). Added: 2026-12-25"""

    def test_an_export_settles_them_and_an_authoring_publish_does_not(self):
        store = ptk.TempArtifacts("test_export_snapshot", policy="scoped")
        self.addCleanup(store.cleanup)
        pending = ptk.PendingFiles.session()
        self.addCleanup(pending.settle)
        for mode, stays in (
            (ExportContext.AUTHORING, False),
            (ExportContext.PIPELINE, True),
        ):
            with self.subTest(mode):
                path = store.path(extension=".png")
                with open(path, "wb") as f:
                    f.write(b"drawn")
                pending.add_new(path)
                snap = ExportSnapshot.assemble({}, ExportContext(mode=mode))
                (snap.compose if stays else snap.commit)(_Store)
                self.assertEqual(pending.is_new(path), not stays)
                pending.settle()


if __name__ == "__main__":
    unittest.main()

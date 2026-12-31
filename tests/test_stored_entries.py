# !/usr/bin/python
# coding=utf-8
"""What a scene stores of an authored record stands, entry by entry.

Every write runs every producer (:class:`ExportSnapshot`), and an entry the
scene has stored, on its own carrier or a module's, stands where its node still
ships and the producer states nothing in its place: a delivery opened again keeps
its lightmaps, whose marks
no file carries, and each shadow plane its light. It does not once its node is
gone, nor for another node that took the name, and it goes when its tool takes it
back. The scene itself is never changed by a write.
Measured 2026-12-25 on the fourth review's table: a hand-off, which shipped
these records as stored, lost what was edited since the last publish; the
Scene Exporter, which ran every producer, lost what a delivery opened again
still states.

Runs against an in-memory scene; each host's own tests hold its half.
"""

import copy
import json
import unittest
from functools import partial
from pathlib import Path
from typing import Any, Dict, FrozenSet

from pythontk.core_utils.engines.scene_export._stored_entries import Carrier, StoredEntries
from pythontk.core_utils.engines.scene_export.export_snapshot import (
    ExportContext,
    ExportSnapshot,
)
from pythontk.core_utils.engines.scene_export.scene_records import (
    Kind,
    SceneRecords as SR,
    Scope,
)
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase


class _Scene(SceneStoreBase):
    """A scene whose nodes can be told apart: ``nodes`` is ``{path: id}``, and
    ``modules`` each module's carrier, whose nodes have its namespace; ``carried``
    the id of a delivery a node carries, by the node's."""

    data: Dict[Scope, Dict[str, Any]] = {}
    nodes: Dict[str, str] = {}
    carried: Dict[str, str] = {}
    modules: Dict[str, Dict[str, str]] = {}
    imported: FrozenSet[str] = frozenset()  # the modules this file holds by a namespace
    locked: FrozenSet[str] = frozenset()  # the nodes whose id no one may write
    loaded = True

    @classmethod
    def read(cls, scope, key):
        return cls.data.get(Scope(scope), {}).get(key) or None

    @classmethod
    def write(cls, scope, key, text):
        if not text:
            cls.data.get(Scope(scope), {}).pop(key, None)
            return None
        cls.data.setdefault(Scope(scope), {})[key] = text
        return cls.name(scope)

    @classmethod
    def values(cls, scope):
        return dict(cls.data.get(Scope(scope), {}))

    @classmethod
    def _module_carriers(cls):
        return [Carrier(n, f"id of {n}", dict(v), local=":" not in n or n in cls.imported) for n, v in cls.modules.items()]

    @classmethod
    def write_module(cls, node, key, text):
        cls.modules[node].pop(key, None)
        if text:
            cls.modules[node][key] = text

    @classmethod
    def all_loaded(cls):
        return cls.loaded

    @classmethod
    def nodes_named(cls, names, carrier=None):
        prefix = carrier[: carrier.index(":") + 1] if carrier and ":" in carrier else ""
        found = {}
        for path, uid in cls.nodes.items():
            leaf = path.rsplit("|", 1)[-1]
            if leaf.startswith(prefix) and leaf[len(prefix) :] in names:
                found.setdefault(leaf[len(prefix) :], {})[path] = uid
        return found

    @classmethod
    def nodes_carrying(cls, carrier=None):
        spaces = {node[: node.index(":") + 1] for node in cls.modules if ":" in node and node != carrier}
        found = {}
        for path, uid in cls.nodes.items():
            if uid in cls.carried and not path.rsplit("|", 1)[-1].startswith(tuple(spaces)):
                found.setdefault(cls.carried[uid], {})[path] = uid
        return found

    @classmethod
    def id_texts(cls, nodes, keys):
        held = [(cls.carried, uid) for path, uid in cls.nodes.items() if path in nodes and uid in cls.carried]
        held += [(cls.modules[path], key) for path in nodes for key in cls.modules.get(path, {}) if key in keys]

        def write(where, key, text):
            if key in cls.locked:
                raise RuntimeError(f"{key} is locked")
            where[key] = text

        return [(where[key], partial(write, where, key)) for where, key in held]

    @classmethod
    def nodes_with(cls, ids):
        found = {}
        for path, uid in cls.nodes.items():
            if uid in ids:
                found.setdefault(uid, []).append(path)
        return found


def _lit(path, offset=0.0, **fields):
    """A lightmaps entry of the node at *path*."""
    steps = path.split("|")
    return {
        "name": steps[-1],
        "map": "lm_a.exr",
        "scaleOffset": [0.5, 0.5, offset, 0.0],
        "hierarchy": steps,
        **fields,
    }


def _plane(name, **fields):
    return {"name": name, "intensity": 1.0, "source": "", "source_type": "point", "source_size": 0.1, "source_angle": 0.0, "contact": "", **fields}


def _rig(name, *joints):
    return {"name": name, "joints": [{"name": j} for j in joints], "grab": []}


class _Case(unittest.TestCase):
    def setUp(self):
        _Scene.data, _Scene.nodes, _Scene.modules, _Scene.loaded = {}, {}, {}, True
        _Scene.imported, _Scene.locked, _Scene.carried = frozenset(), frozenset(), {}
        self.open()

    def open(self):
        """The scene is opened: what the session knew of the one before is gone."""
        _Scene.learn_nodes(opened=True)

    def write(self, made, **ctx):
        """A write of a scene whose tools state *made*: what the file holds."""
        producers = {
            spec: (lambda ctx, spec=spec, body=body: spec.make(body) if body else None)
            for spec, body in made.items()
        }
        before = copy.deepcopy((_Scene.data, _Scene.modules))
        snap = ExportSnapshot.assemble(producers, ExportContext(**ctx))
        self.file = {key: json.loads(text) for key, text in snap.compose(_Scene).items()}
        self.assertEqual((_Scene.data, _Scene.modules), before, "a write changes no store")
        return snap

    def names(self, spec, payload=None):
        field, _path = spec.nodes
        payload = self.file.get(spec.key) if payload is None else payload
        return [e["name"] for e in (payload or {}).get(field, [])]

    def stored(self, spec):
        return self.names(spec, spec.load(_Scene) or {})

    def publish(self, records, **kwargs):
        return ExportSnapshot.publish(_Scene, records, **kwargs)


class TestTheReviewersTable(_Case):
    """Each row: what happened since the last publish, then a write."""

    def setUp(self):
        super().setUp()
        _Scene.nodes = {"Wall": "w", "Floor": "f", "P_shadow": "p", "Sun": "s", "P_contact_loc": "c"}
        self.lit = {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}
        self.shadows = {
            "planes": [
                _plane("P_shadow", source="Sun", source_type="directional", source_size=0.0, source_angle=0.02, contact="P_contact_loc")
            ]
        }
        self.publish({SR.LIGHTMAPS: self.lit, SR.SHADOWS: self.shadows})

    def test_nothing_edited(self):
        self.write({SR.LIGHTMAPS: self.lit, SR.SHADOWS: self.shadows})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor"])
        self.assertEqual(self.file["shadows"]["planes"], self.shadows["planes"])

    def test_a_setting_edited_by_hand_ships_as_it_is_now(self):
        now = {"planes": [dict(self.shadows["planes"][0], intensity=0.25)]}
        self.write({SR.LIGHTMAPS: self.lit, SR.SHADOWS: now})
        self.assertEqual(self.file["shadows"]["planes"][0]["intensity"], 0.25)

    def test_a_renamed_node_ships_under_its_name_once(self):
        _Scene.nodes = {"Wand" if k == "Wall" else k: v for k, v in _Scene.nodes.items()}
        self.write({SR.LIGHTMAPS: {"objects": [_lit("Wand"), _lit("Floor", 0.5)]}})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wand", "Floor"])

    def test_a_renamed_node_with_no_mark_keeps_its_own(self):
        """A delivery opened again, one of its nodes renamed."""
        self.open()
        _Scene.nodes = {"Wand" if k == "Wall" else k: v for k, v in _Scene.nodes.items()}
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wand", "Floor"])
        self.assertEqual(self.file["lightmaps"]["objects"][0]["hierarchy"], ["Wand"])

    def test_a_duplicate_ships_its_own(self):
        _Scene.nodes["Wall1"] = "w1"
        now = {"objects": [*self.lit["objects"], _lit("Wall1")]}
        self.write({SR.LIGHTMAPS: now})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor", "Wall1"])

    def test_a_node_deleted_by_hand_ships_none(self):
        del _Scene.nodes["P_shadow"]
        self.write({SR.LIGHTMAPS: self.lit, SR.SHADOWS: None})
        self.assertNotIn("shadows", self.file)
        _Scene.nodes["P_shadow"] = "p"  # an undo
        self.write({SR.LIGHTMAPS: self.lit, SR.SHADOWS: None})
        self.assertEqual(self.names(SR.SHADOWS), ["P_shadow"])

    def test_a_delivery_opened_again_keeps_its_lightmaps_and_each_planes_light(self):
        """No mark of the bake rides a file, and no link of a plane to its light."""
        self.open()
        bare = {"planes": [_plane("P_shadow", source_size=0.0002)]}
        self.write({SR.LIGHTMAPS: None, SR.SHADOWS: bare})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor"])
        plane = self.file["shadows"]["planes"][0]
        self.assertEqual((plane["source"], plane["contact"]), ("Sun", "P_contact_loc"))
        # What the plane reads off its light came with it: a light shining one
        # way is no point.
        self.assertEqual(
            (plane["source_type"], plane["source_size"], plane["source_angle"]),
            ("directional", 0.0, 0.02),
        )

    def test_a_mark_deleted_by_hand_keeps_its_lightmap(self):
        self.write({SR.LIGHTMAPS: {"objects": [_lit("Floor", 0.5)]}})
        self.assertEqual(sorted(self.names(SR.LIGHTMAPS)), ["Floor", "Wall"])


class TestWhatStands(_Case):
    def test_only_an_authored_record_that_names_its_nodes_can_stand(self):
        """A derived record is computed whole from the scene, so its stored
        copy never stands."""
        self.assertEqual(
            {s.key for s in SR.deliverable() if StoredEntries.applies(s)},
            {"lightmaps", "shadows", "articulation"},
        )
        self.assertEqual({s.kind for s in SR.deliverable() if StoredEntries.applies(s)}, {Kind.AUTHORED})
        _Scene.nodes = {"A": "a"}
        SR.VISIBILITY.save(_Scene, {"tracks": [{"node": "A"}]})
        self.write({SR.VISIBILITY: None})
        self.assertNotIn("render_effects", self.file)

    def test_a_write_no_exporter_stands_behind_ships_a_derived_one_as_stored(self):
        """A delivery opened again has no shots tool to compute its shots from:
        File > Export ships what it holds, as before."""
        SR.SHOTS.save(_Scene, {"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 5}]})
        self.write({SR.SHOTS: None}, stored=True)
        self.assertEqual(len(self.file[SR.SHOTS.key]["shots"]), 1)
        now = {"fps": 24.0, "shots": [{"clip": c, "start": 1, "end": 5} for c in "ab"]}
        self.write({SR.SHOTS: now}, stored=True)
        self.assertEqual(len(self.file[SR.SHOTS.key]["shots"]), 2, "its producer's word first")
        self.write({SR.SHOTS: None})
        self.assertNotIn(SR.SHOTS.key, self.file)

    def test_another_node_that_took_the_name_never_gets_the_entry(self):
        """The wall is deleted and an unbaked one made under its name: the old
        wall's lightmap is not drawn on it."""
        _Scene.nodes = {"Wall": "w", "Floor": "f"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}})
        _Scene.nodes["Wall"] = "another"
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Floor"])
        _Scene.nodes["Wall"] = "w"  # all of it undone
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor"])

    def test_a_tools_next_publish_drops_the_entry_of_a_node_that_is_gone(self):
        """In the tool's own undo step, so the entry is back before its node is: a
        rig deleted leaves nothing of itself in the scene the person saves next."""
        _Scene.nodes = {"Wall": "w", "Floor": "f"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}})
        before = copy.deepcopy(_Scene.data)
        del _Scene.nodes["Wall"]
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Floor", 0.5)]}})
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Floor"])
        del _Scene.nodes["Floor"]
        self.publish({SR.LIGHTMAPS: None})
        self.assertIsNone(SR.LIGHTMAPS.read_text(_Scene))
        _Scene.nodes, _Scene.data = {"Wall": "w", "Floor": "f"}, before  # both steps undone
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor"])

    def test_another_light_that_took_the_name_is_not_the_planes(self):
        _Scene.nodes = {"P_shadow": "p", "Sun": "s"}
        self.publish({SR.SHADOWS: {"planes": [_plane("P_shadow", source="Sun")]}})
        _Scene.nodes["Sun"] = "another"
        self.write({SR.SHADOWS: {"planes": [_plane("P_shadow")]}})
        self.assertEqual(self.file["shadows"]["planes"][0]["source"], "")

    def test_a_delivery_brought_into_an_emptied_scene_keeps_its_entries(self):
        """Everything deleted by hand, the carrier too, then a delivery of the same
        scene brought in: its nodes are the ones its records mean."""
        _Scene.nodes = {"Wall": "w", "Floor": "f", "data_export": "e1"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}})
        _Scene.nodes = {"Wall": "w2", "Floor": "f2", "data_export": "e2"}
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor"])

    def _reopened(self, names):
        """The file saved and opened again, its nodes *names*: ids last one session."""
        _Scene.nodes = {name: f"{uid} again" for name, uid in names.items()}
        self.open()

    def test_a_save_says_what_another_node_would_inherit(self):
        """A host whose ids last one session tells them apart until the save, which
        drops nothing: an undo after it brings a node back."""
        _Scene.nodes = {"Wall": "w", "Floor": "f", "Door": "d"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5), _lit("Door")]}})
        _Scene.nodes = {"Wall": "another", "Floor": "f"}  # the door deleted
        self.assertEqual(_Scene.settle_nodes(), ["lightmaps"])
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Wall", "Floor", "Door"], "none dropped")
        self.assertEqual(_Scene.settle_nodes(), [], "said")
        saved = copy.deepcopy(_Scene.data)
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Floor"])
        _Scene.nodes = {"Wall": "w", "Floor": "f", "Door": "d"}  # undone after the save
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "Floor", "Door"])
        self.assertNotIn("gone", json.dumps(self.file), "the scene's word alone")
        self.assertEqual(_Scene.settle_nodes(), ["lightmaps"])
        self.assertNotIn("gone", SR.LIGHTMAPS.read_text(_Scene), "the next save takes it back")

        _Scene.data = saved
        self._reopened({"Wall": "w", "Floor": "f", "Door": "d"})
        self.assertEqual(_Scene.data, saved, "opening edits nothing")
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Floor"])
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Floor", 0.25)]}})
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Floor"], "its tool's next word drops them")

    def test_an_entry_that_named_no_node_when_the_scene_opened_is_no_later_nodes(self):
        """A session without the save hook said nothing of it."""
        _Scene.nodes = {"Wall": "w", "Floor": "f"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}})
        self._reopened({"Floor": "f"})
        _Scene.nodes["Wall"] = "made since"
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Floor"])

    def test_a_save_leaves_a_module_that_is_not_loaded(self):
        _Scene.nodes = {"NS:Wall": "w", "mod_Door": "d", "Floor": "f"}
        lit = {"objects": [_lit("NS:Wall"), _lit("mod_Door"), _lit("Floor", 0.5)]}
        self.publish({SR.LIGHTMAPS: lit})
        text = SR.LIGHTMAPS.read_text(_Scene)
        _Scene.loaded = False
        self._reopened({"Floor": "f"})  # both references unloaded, one with a prefix
        self.assertEqual(_Scene.settle_nodes(), [])
        self.assertEqual(SR.LIGHTMAPS.read_text(_Scene), text)
        _Scene.nodes.update({"NS:Wall": "w2", "mod_Door": "d2"})
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["NS:Wall", "mod_Door", "Floor"])

    def test_a_save_names_a_renamed_node_as_it_is_now(self):
        _Scene.nodes = {"Wall": "w"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall")]}})
        _Scene.nodes = {"grp|Wand": "w"}
        _Scene.settle_nodes()
        self._reopened({"grp|Wand": "w"})
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.file["lightmaps"]["objects"][0]["hierarchy"], ["grp", "Wand"])

    def test_a_save_after_two_nodes_traded_names(self):
        """Each entry names its node as the save does, in the session that goes on too."""
        _Scene.nodes = {"Wall": "w", "Floor": "f"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall", 0.25), _lit("Floor", 0.5)]}})
        _Scene.nodes = {"Floor": "w", "Wall": "f"}
        _Scene.settle_nodes()
        self.write({SR.LIGHTMAPS: None})
        stated = {e["name"]: e["scaleOffset"][2] for e in self.file["lightmaps"]["objects"]}
        self.assertEqual(stated, {"Floor": 0.25, "Wall": 0.5})

    def test_two_nodes_of_one_name_are_told_apart_by_where_they_stand(self):
        _Scene.nodes = {"A|Wall": "a", "B|Wall": "b"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("A|Wall"), _lit("B|Wall", 0.5)]}})
        self.write({SR.LIGHTMAPS: {"objects": [_lit("A|Wall")]}})
        self.assertEqual([o["hierarchy"][0] for o in self.file["lightmaps"]["objects"]], ["A", "B"])
        del _Scene.nodes["B|Wall"]
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual([o["hierarchy"][0] for o in self.file["lightmaps"]["objects"]], ["A"])

    def test_a_node_moved_in_the_hierarchy_ships_once(self):
        _Scene.nodes = {"A|Wall": "a"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("A|Wall")]}})
        _Scene.nodes = {"B|Wall": "a"}
        self.write({SR.LIGHTMAPS: {"objects": [_lit("B|Wall")]}})
        self.assertEqual([o["hierarchy"][0] for o in self.file["lightmaps"]["objects"]], ["B"])
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual([o["hierarchy"][0] for o in self.file["lightmaps"]["objects"]], ["B"], "still its own")

    def test_a_scoped_write_ships_what_it_ships_and_the_scene_keeps_it_all(self):
        _Scene.nodes = {"Wall": "w", "Floor": "f", "Door": "d"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}})
        self.write(
            {SR.LIGHTMAPS: {"objects": [_lit("Door")]}},
            scope=("|Wall",),
            nodes=frozenset({"Wall", "WallShape"}),
        )
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall"])

    def test_a_write_narrows_by_the_node_never_by_its_name(self):
        """Another node of a shipped one's name keeps its entry to itself.
        Added: 2026-12-26"""
        for other in ("A|Wall", "Wall"):
            _Scene.nodes = {other: "a", "B|Wall": "b"}
            lit = [_lit(other), _lit("B|Wall", 0.5)]
            self.publish({SR.LIGHTMAPS: {"objects": lit}})
            for made in (None, {"objects": lit}):
                with self.subTest(other=other, made=bool(made)):
                    self.write({SR.LIGHTMAPS: made}, scope=("|B",), nodes=frozenset({"|B", "|B|Wall"}))
                    self.assertEqual([o["hierarchy"][0] for o in self.file["lightmaps"]["objects"]], ["B"])

    def test_the_room_a_standing_entry_was_baked_in_stands_with_it(self):
        _Scene.nodes = {"Wall": "w", "Floor": "f"}
        probe = {"map": "probe.exr", "position": [0, 1, 0]}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)], "probe": probe}})
        self.write({SR.LIGHTMAPS: {"objects": [_lit("Floor", 0.5)]}})
        self.assertEqual(self.file["lightmaps"].get("probe", {}).get("map"), "probe.exr")
        # The tool states every object of the bake: its word on the probe is whole.
        self.write({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}})
        self.assertNotIn("probe", self.file["lightmaps"])

    def test_a_rig_stands_by_its_joints(self):
        _Scene.nodes = {"hinge": "h", "leaf": "l", "lid": "d"}
        self.publish({SR.ARTICULATION: {"rigs": [_rig("door", "hinge", "leaf"), _rig("box", "lid")]}})
        self.write({SR.ARTICULATION: {"rigs": [_rig("door", "hinge")]}})
        self.assertEqual(self.names(SR.ARTICULATION), ["door", "box"], "one rig a joint")

    def test_a_record_of_another_version_does_not_stand(self):
        _Scene.nodes = {"Wall": "w"}
        SR.LIGHTMAPS.write_text(_Scene, '{"version": 3, "objects": [{"name": "Wall"}]}')
        self.write({SR.LIGHTMAPS: None})
        self.assertNotIn("lightmaps", self.file)

    def test_one_no_reader_takes_any_more_or_a_newer_one_ships_none(self):
        """A send wiped an older version's record off the scene for good.
        Added: 2026-12-25"""
        _Scene.nodes = {"Wall": "w"}
        for version in (1, 99):
            SR.LIGHTMAPS.write_text(_Scene, '{"version": %d, "objects": [{"name": "Wall"}]}' % version)
            self.write({SR.LIGHTMAPS: None})
            self.assertNotIn("lightmaps", self.file)

    def test_a_reader_of_the_record_reads_what_the_file_will_hold(self):
        """The materials leave the occlusion map out of what a lightmap lights."""
        _Scene.nodes = {"Wall": "w"}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall")]}})
        seen = []
        ExportSnapshot.assemble(
            {
                SR.LIGHTMAPS: lambda ctx: None,
                SR.MATERIALS: lambda ctx: seen.append(ctx.record(SR.LIGHTMAPS, store=_Scene)),
            },
            ExportContext(),
        )
        self.assertEqual(self.names(SR.LIGHTMAPS, seen[0]), ["Wall"])


class TestASceneSavedByTheReleaseBefore(_Case):
    """A scene is a person's: what an earlier release stored in it is read, where a file it
    delivered is refused (``RecordSpec.stored``). Bug (2026-12-29): the records that moved
    to ids were refused in both, so a scene that held a delivery exported none of its
    lightmaps, and the next bake wrote over them.

    The texts are the ones pythontk 0.32.0 and a host library of its day stored of an FBX delivery
    brought in: a room lit whole, an arm on its hinge, a shadow plane, an LOD group and
    two fades."""

    HELD = json.loads((Path(__file__).parent / "fixtures" / "stored_records_0_32.json").read_text("utf-8"))

    def _opened(self, ids=True):
        """The scene opened, its entries with the *ids* of their nodes, or by name as a
        tool of the scene states them."""
        room = {"Base": 2, "crate": 1, "arm_RIG|arm_Arm_jnt": 3, "arm_RIG|arm_Arm_jnt|Arm": 4}
        at = {**{f"Room|{path}": n for path, n in room.items()}, "wall": 5, "Box_contact_loc": 6, "shadow_source": 7}
        at.update({"Box_shadow": 8, "chair": 9, "chair|chair_LOD0": 10, "chair|chair_LOD1": 11, "held": 12})
        _Scene.nodes = {path: f"id of {path}" for path in at}
        _Scene.carried = {f"id of {path}": f"234186c6e06c.{n}" for path, n in at.items()} if ids else {}
        for spec in filter(lambda spec: spec.names, SR.deliverable()):
            held = self.HELD[spec.key] if ids else spec.without_ids(self.HELD[spec.key])
            spec.write_text(_Scene, json.dumps(held))
        self.open()

    def test_each_record_that_names_nodes_is_read_off_the_scene_and_refused_in_a_file(self):
        self._opened()
        for spec in filter(lambda spec: spec.names, SR.deliverable()):
            with self.subTest(spec.key):
                held = self.HELD[spec.key]
                for read in (spec.load(_Scene), spec.stored_in(_Scene.values(spec.scope))):
                    self.assertTrue(spec.is_current(read))
                    self.assertEqual({**read, "version": held["version"]}, held)
                delivered, _why = SR.accepted(spec, held)
                self.assertEqual(delivered is None, held["version"] != spec.version)

    def test_the_next_file_holds_them(self):
        lit = {"base.exr": "Base", "arm.exr": "Arm", "crate.exr": "crate", "wall.exr": "wall"}
        for ids in (True, False):
            with self.subTest(ids=ids):
                self._opened(ids)
                self.write({SR.LIGHTMAPS: None, SR.SHADOWS: None, SR.ARTICULATION: None})
                self.assertEqual({e["map"]: e["name"] for e in self.file["lightmaps"]["objects"]}, lit)
                (plane,), (rig,) = self.file["shadows"]["planes"], self.file["articulation"]["rigs"]
                self.assertEqual((plane["source"], plane["contact"]), ("shadow_source", "Box_contact_loc"))
                self.assertEqual((rig["joints"][0]["name"], rig["grab"][0]["node"]), ("arm_Arm_jnt", "Arm"))
                for spec in (SR.LIGHTMAPS, SR.SHADOWS, SR.ARTICULATION):
                    self.assertEqual(self.file[spec.key]["version"], spec.version)

    def test_baking_one_object_keeps_the_others(self):
        for ids in (True, False):
            with self.subTest(ids=ids):
                self._opened(ids)
                self.publish({SR.LIGHTMAPS: {"objects": [_lit("wall", 0.5)]}})
                self.assertEqual(sorted(self.stored(SR.LIGHTMAPS)), ["Arm", "Base", "crate", "wall"])
                self.assertEqual(SR.LIGHTMAPS.load(_Scene)["version"], SR.LIGHTMAPS.version)

    def test_a_save_keeps_them(self):
        self._opened()
        _Scene.nodes["Room|crate_2"] = _Scene.nodes.pop("Room|crate")
        _Scene.settle_nodes()
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Base", "Arm", "crate_2", "wall"])

    def test_a_write_no_exporter_stands_behind_ships_the_derived_ones(self):
        self._opened()
        self.write({SR.LODS: None, SR.VISIBILITY: None}, stored=True)
        self.assertEqual(self.file["lods"]["groups"][0]["levels"], ["chair_LOD0", "chair_LOD1"])
        self.assertEqual([c["target"] for c in self.file["render_effects"]["curves"]], ["crate", "held"])
        for spec in (SR.LODS, SR.VISIBILITY):
            self.assertEqual(self.file[spec.key]["version"], spec.version)


class TestWhereANodeStands(_Case):
    """What stands says it of each node it names, as a producer does of its own: the
    file's writer gives an id to no other. Bug (2026-12-28): it said nothing, so no
    entry of a delivery opened again pointed at its object."""

    def setUp(self):
        super().setUp()
        _Scene.nodes = {"A|Crate": "a", "B|Crate": "b", "B|P": "p", "Sun": "s", "C|Sun": "s", "B|Low": "l"}

    def test_each_node_an_entry_names_or_points_at(self):
        probe = {"map": "p.exr", "highlights": [{"map": "h.exr", "objects": [{"name": "Crate", "hierarchy": ["A", "Crate"]}]}]}
        self.publish(
            {
                SR.LIGHTMAPS: {"objects": [_lit("B|Crate"), _lit("A|Crate")], "probe": probe},
                SR.SHADOWS: {"planes": [_plane("P", source="Sun", contact="Low")]},
            }
        )
        self.write({SR.LIGHTMAPS: None, SR.SHADOWS: None})
        maps, (plane,) = self.file["lightmaps"], self.file["shadows"]["planes"]
        self.assertEqual([entry["name_path"] for entry in maps["objects"]], [["|B|Crate"], ["|A|Crate"]])
        self.assertEqual(maps["probe"]["highlights"][0]["objects"][0]["name_path"], ["|A|Crate"])
        self.assertEqual(plane["name_path"], ["|B|P"])
        self.assertEqual(plane["source_path"], ["|Sun", "|C|Sun"], "an instance's, each")
        self.assertEqual(plane["contact_path"], ["|B|Low"])

    def test_a_link_its_producer_finds_none_of_says_it_beside_the_producers_own(self):
        self.publish({SR.SHADOWS: {"planes": [_plane("P", source="Sun")]}})
        self.write({SR.SHADOWS: {"planes": [_plane("P", name_path=["what it says"])]}})
        (plane,) = self.file["shadows"]["planes"]
        self.assertEqual((plane["name_path"], plane["source_path"]), (["what it says"], ["|Sun", "|C|Sun"]))

    def test_a_name_that_may_be_either_node_says_nothing(self):
        """No id is better than another object's."""
        self.publish({SR.SHADOWS: {"planes": [_plane("P", source="Crate")]}})
        self.write({SR.SHADOWS: None})
        self.assertNotIn("source_path", self.file["shadows"]["planes"][0])


class TestANodeIsFoundByTheIdItCarries(_Case):
    """A delivery brought in keeps the id of each object its entries point at, and none
    of the names: the host numbers a name it has, or cannot hold it. Bug (2026-12-28):
    an entry looked for its node by name alone, so two of one name in two rooms, which
    another host tells apart by a number, both had the first's lightmap, and the
    scene's own object of the name had an imported one's."""

    @staticmethod
    def _entry(path, number, **fields):
        return _lit(path, name_id=f"abc.{number}", **fields)

    def _brought(self, nodes, entries, carrier="data_export", **record):
        """A delivery of *entries* brought in with *nodes*, ``{path: number of its id}``."""
        _Scene.nodes = {**_Scene.nodes, **{path: f"{carrier} {path}" for path in nodes}}
        _Scene.carried = {**_Scene.carried, **{f"{carrier} {path}": f"abc.{n}" for path, n in nodes.items() if n}}
        text = json.dumps({"version": SR.LIGHTMAPS.version, "objects": entries, **record})
        if carrier == "data_export":
            _Scene.data = {Scope.DELIVERABLE: {"lightmaps": text}}
        else:
            _Scene.modules[carrier] = {"lightmaps": text}
        _Scene.learn_nodes()

    def _lit_at(self):
        """What a write states: ``{an entry's map offset: where it says its node stands}``."""
        self.write({SR.LIGHTMAPS: None})
        held = self.file.get("lightmaps", {})
        entries = held.get("objects", [])
        self.assertNotIn("name_id", json.dumps(held), "no id of another file")
        return {e["scaleOffset"][2]: "|".join(e.get("name_path", ["none"])) for e in entries}

    def test_two_of_one_name_a_host_numbers(self):
        two = [self._entry("RoomA|fan", 1, offset=0.25), self._entry("RoomB|fan", 2, offset=0.5)]
        lamps = [{"name": "fan", "hierarchy": [f"Room{r}", "fan"], "name_id": f"abc.{n}"} for r, n in (("B", 2), ("A", 1))]
        probe = {"map": "p.exr", "highlights": [{"map": "h.exr", "objects": lamps}]}
        self._brought({"RoomA|fan": 1, "RoomB|fan.001": 2}, two, probe=probe)
        for reopened in (False, True):
            with self.subTest(reopened=reopened):
                if reopened:
                    _Scene.settle_nodes()
                    self.open()
                self.assertEqual(self._lit_at(), {0.25: "|RoomA|fan", 0.5: "|RoomB|fan.001"})
                lit = self.file["lightmaps"]
                self.assertEqual([e["hierarchy"] for e in lit["objects"]], [["RoomA", "fan"], ["RoomB", "fan.001"]])
                self.assertEqual([e["name"] for e in lit["objects"]], ["fan", "fan.001"])
                lamps = lit["probe"]["highlights"][0]["objects"]
                self.assertEqual([e["name_path"] for e in lamps], [["|RoomB|fan.001"], ["|RoomA|fan"]])

    def test_highlights_that_name_two_of_one_name_in_two_rooms(self):
        """Of an older file, whose entries say where each stands and have no id."""
        _Scene.nodes = {"A|lamp": "a", "B|lamp": "b", "Wall": "w"}
        lamps = [{"name": "lamp", "hierarchy": [room, "lamp"]} for room in "AB"]
        probe = {"map": "p.exr", "highlights": [{"map": "h.exr", "objects": lamps}]}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall")], "probe": probe}})
        self.write({SR.LIGHTMAPS: None})
        lamps = self.file["lightmaps"]["probe"]["highlights"][0]["objects"]
        self.assertEqual([e["name_path"] for e in lamps], [["|A|lamp"], ["|B|lamp"]])

    def test_highlights_of_another_scene_by_the_names_it_gets_here(self):
        """Bug (2026-12-28): both followed the name alone, which one of the two kept."""
        lamps = [{"name": "lamp", "hierarchy": [room, "lamp"]} for room in "AB"]
        probe = {"map": "p.exr", "highlights": [{"map": "h.exr", "objects": lamps}]}
        given = {"|A|lamp": "|A1|lamp1"}
        body = StoredEntries.renamed(SR.LIGHTMAPS, {"objects": [_lit("Wall")], "probe": probe}, lambda n: given.get(n, n))
        found = [(e["name"], e["hierarchy"]) for e in body["probe"]["highlights"][0]["objects"]]
        self.assertEqual(found, [("lamp1", ["A1", "lamp1"]), ("lamp", ["B", "lamp"])])
        self.assertEqual(lamps[0]["name"], "lamp", "the other scene's own is read alone")

    def test_a_name_alone_of_two_nodes_points_at_neither(self):
        """Which one an entry means that says neither its id nor where it stands, none can tell."""
        _Scene.nodes = {"fan": "a", "Room|fan": "b"}
        entry = {key: value for key, value in _lit("fan").items() if key != "hierarchy"}
        self.publish({SR.LIGHTMAPS: {"objects": [entry]}})
        self.assertEqual(self._lit_at(), {0.0: "none"})

    def test_the_scenes_own_object_where_an_imported_one_stood(self):
        _Scene.nodes = {"Room|fan": "own"}
        self._brought({"Room1|fan": 1, "Room1|lamp": 2}, [self._entry("Room|fan", 1), self._entry("Room|lamp", 2, offset=0.5)])
        self.assertEqual(self._lit_at(), {0.0: "|Room1|fan", 0.5: "|Room1|lamp"})
        del _Scene.nodes["Room1|fan"]
        self.assertEqual(self._lit_at(), {0.5: "|Room1|lamp"}, "deleted")
        self.open()  # and saved by a session that says nothing of it
        self.assertEqual(self._lit_at(), {0.5: "|Room1|lamp"})

    def test_a_carrier_in_the_scene_before_the_nodes_that_came_with_it(self):
        """A host can say the scene changed in the middle of an import. Bug (2026-12-29):
        the entry was then the scene's own object's of that name for the session."""
        _Scene.nodes = {"Room|fan": "own"}
        self._brought({}, [self._entry("Room|fan", 1)])
        self.assertEqual(self._lit_at(), {})
        self._brought({"Room1|fan": 1}, [self._entry("Room|fan", 1)])
        self.assertEqual(self._lit_at(), {0.0: "|Room1|fan"})

    def test_a_newer_delivery_in_place_of_an_older(self):
        """The older one's objects are gone, its entries are not. Bug (2026-12-29): they
        were the newer one's objects' by name, and the newer one's own shipped nowhere."""
        self._brought({"Room|fan": 1}, [self._entry("Room|fan", 1, offset=0.25)])
        _Scene.nodes = {"data_export1": "id of data_export1"}
        self.open()
        newer = [_lit("Room|fan", 0.5, name_id="def.1")]
        self._brought({"Room|fan": 0}, newer, carrier="data_export1")
        _Scene.carried = {"data_export1 Room|fan": "def.1"}
        self.open()
        self.assertEqual(self._lit_at(), {0.5: "|Room|fan"})

    def test_a_name_the_host_cannot_hold(self):
        self._brought({"fanFBXASC046001": 1}, [self._entry("fan.001", 1)])
        self.assertEqual(self._lit_at(), {0.0: "|fanFBXASC046001"})

    def test_a_delivery_brought_in_twice(self):
        """By an importer that is not ours, its ids are in the scene twice, and so is each
        entry, which says the same of them: every object has it, once."""
        entry = self._entry("A|fan", 1, offset=0.25)
        self._brought({"Root|A|fan": 1}, [entry])
        self._brought({"Root1|A1|fan": 1}, [entry], carrier="data_export1")
        _Scene.imported = frozenset({"data_export1"})
        for opened in (False, True):
            with self.subTest(opened=opened):
                self.write({SR.LIGHTMAPS: None})
                stated = [(e["name_path"], e["scaleOffset"][2]) for e in self.file["lightmaps"]["objects"]]
                self.assertEqual(stated, [(["|Root1|A1|fan"], 0.25), (["|Root|A|fan"], 0.25)])
                _Scene.settle_nodes()
                self.open()
        del _Scene.nodes["Root|A|fan"]
        self.assertEqual(self._lit_at(), {0.25: "|Root1|A1|fan"}, "the first deleted")
        self.publish({SR.LIGHTMAPS: None}, taken_back={SR.LIGHTMAPS: ["|Root1|A1|fan"]})
        self.assertEqual(self._lit_at(), {}, "and taken back of the second, of either list")

    def test_a_delivery_brought_in_twice_and_one_of_the_two_baked_again(self):
        """Then its lists differ: the tool's word is of the one, the delivery's of the other."""
        entry = self._entry("fan", 1, offset=0.25)
        for baked, kept in (("fan", "fan1"), ("fan1", "fan")):
            with self.subTest(baked=baked):
                self.setUp()
                self._brought({"fan": 1}, [entry])
                self._brought({"fan1": 1}, [entry], carrier="data_export1")
                _Scene.imported = frozenset({"data_export1"})
                self.publish({SR.LIGHTMAPS: {"objects": [_lit(baked, 0.75)]}})
                for opened in (False, True):
                    self.assertEqual(self._lit_at(), {0.75: f"|{baked}", 0.25: f"|{kept}"})
                    self.assertEqual(len(self.file["lightmaps"]["objects"]), 2)
                    _Scene.settle_nodes()
                    self.open()

    def test_an_importer_of_ours_gives_each_a_stamp_of_its_own(self):
        """Then nothing tells them apart by where they stand: not even one moved into the
        other's place."""
        for carrier, room, offset in (("data_export1", "A", 0.25), ("data_export2", "B", 0.5)):
            _Scene.nodes[carrier] = f"id of {carrier}"
            self._brought({f"{room}|fan": 1}, [self._entry("A|fan", 1, offset=offset)], carrier=carrier)
            _Scene.note_nodes(brought=[carrier, f"{room}|fan"])
        self.assertEqual(len(set(_Scene.carried.values())), 2)
        for uid, id in _Scene.carried.items():
            self.assertIn(id, _Scene.modules[uid.split(" ")[0]]["lightmaps"])
        _Scene.nodes = {**_Scene.nodes, "A|fan": _Scene.nodes["B|fan"], "B|fan": _Scene.nodes["A|fan"]}
        self.open()
        self.assertEqual(self._lit_at(), {0.25: "|B|fan", 0.5: "|A|fan"})

    def test_an_import_whose_ids_cannot_all_be_written_keeps_its_files(self):
        """Bug (2026-12-29): a locked id stopped the new stamp midway, so what was written
        named objects that kept the old one, and the next file held none of their
        lightmaps, unsaid."""
        _Scene.nodes["data_export1"] = "id of data_export1"
        entries = [self._entry(f"A|{name}", n, offset=n / 4) for n, name in enumerate(("fan", "lamp"), 1)]
        self._brought({"A|fan": 1, "A|lamp": 2}, entries, carrier="data_export1")
        before = copy.deepcopy((_Scene.carried, _Scene.modules))
        for locked in _Scene.carried:
            _Scene.locked = frozenset({locked})
            with self.assertLogs("pythontk", "WARNING") as said:
                _Scene.note_nodes(brought=["data_export1", "A|fan", "A|lamp"])
            self.assertIn("is locked", said.output[0])
            self.assertEqual((_Scene.carried, _Scene.modules), before)
            self.assertEqual(self._lit_at(), {0.25: "|A|fan", 0.5: "|A|lamp"})

    def test_a_delivery_referenced_twice(self):
        self._brought({"M:fan": 1}, [self._entry("fan", 1, offset=0.25)], carrier="M:data_export")
        self._brought({"N:fan": 1}, [self._entry("fan", 1, offset=0.5)], carrier="N:data_export")
        self.open()
        self.assertEqual(self._lit_at(), {0.25: "|M:fan", 0.5: "|N:fan"})

    def test_an_import_that_keeps_no_id(self):
        """Its entries mean no object of the scene: a name says nothing."""
        self._brought({"Room|fan": 0}, [self._entry("Room|fan", 1)])
        self.assertEqual(self._lit_at(), {})

    def test_a_tools_word_on_a_modules_node_is_that_nodes(self):
        """Its own entry names a node as the scene does, whichever a module's means."""
        self._brought({"A|fan": 1}, [self._entry("fan", 1, offset=0.25)], carrier="data_export1")
        _Scene.nodes["B|fan"] = "b"
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("A|fan", 0.5)]}})
        self.assertEqual(self._lit_at(), {0.5: "|A|fan"})


class TestAnObjectAnArtistCopied(_Case):
    """A copy carries the id of the object it is made of, and is that object: a delivery's
    entry is of each that carries its id. The scene keeps the one entry; a file has one for
    each object, for an object has one id there. Bug (2026-12-29): it was its first
    object's alone, so with that deleted it was gone for good."""

    def _bring(self, spec, entries, nodes, carrier="data_export"):
        """A delivery's *entries* and *nodes*, ``{path: number of its id}``."""
        text = json.dumps({"version": spec.version, spec.nodes[0]: entries})
        if carrier == "data_export":
            _Scene.data.setdefault(Scope.DELIVERABLE, {})[spec.key] = text
        else:
            _Scene.modules.setdefault(carrier, {})[spec.key] = text
        self._add(nodes)
        _Scene.learn_nodes()

    def _add(self, nodes):
        for path, number in nodes.items():
            _Scene.nodes[path] = f"node {path}"
            _Scene.carried.update({f"node {path}": f"abc.{number}"} if number else {})

    def _fan(self):
        self._bring(SR.LIGHTMAPS, [_lit("fan", name_id="abc.1")], {"fan": 1})

    def _undo_to(self, *paths):
        _Scene.nodes = {path: f"node {path}" for path in paths}

    def _places(self, made=None, field="name", spec=SR.LIGHTMAPS):
        self.write({spec: made})
        return [e.get(field + spec.PATH) for e in self.file.get(spec.key, {}).get(spec.nodes[0], [])]

    def test_beside_the_original(self):
        self._fan()
        self._add({"fan1": 1, "Room|fan2": 1})
        self.assertEqual(self._places(), [["|Room|fan2"], ["|fan"], ["|fan1"]])
        self.assertEqual(self.names(SR.LIGHTMAPS), ["fan2", "fan", "fan1"], "each by its own name")
        self.assertEqual(self.file["lightmaps"]["objects"][0]["hierarchy"], ["Room", "fan2"])
        self.assertEqual(_Scene.settle_nodes(), [])
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["fan"], "one entry, by the name it had")

    def test_what_stands_beside_the_entries_is_stated_once(self):
        lamps = [{"name": "lamp", "hierarchy": ["lamp"], "name_id": "abc.2"}]
        probe = {"map": "p.exr", "highlights": [{"map": "h.exr", "objects": lamps}]}
        self._fan()
        held = json.loads(_Scene.data[Scope.DELIVERABLE]["lightmaps"])
        _Scene.data[Scope.DELIVERABLE]["lightmaps"] = json.dumps({**held, "probe": probe})
        self._add({"lamp": 2, "fan1": 1, "lamp1": 2})
        self.assertEqual(self._places(), [["|fan"], ["|fan1"]])
        (lamp,) = self.file["lightmaps"]["probe"]["highlights"][0]["objects"]
        self.assertEqual(lamp["name_path"], ["|lamp"], "the one it says, while that is there")
        del _Scene.nodes["lamp"]
        self.write({SR.LIGHTMAPS: None})
        (lamp,) = self.file["lightmaps"]["probe"]["highlights"][0]["objects"]
        self.assertEqual(lamp["name_path"], ["|lamp1"])

    def test_the_original_deleted_and_brought_back_by_an_undo(self):
        for saved in (False, True):
            with self.subTest(saved=saved):
                self.setUp()
                self._fan()
                self._add({"c1": 1, "c2": 1})
                del _Scene.nodes["fan"]
                self.assertEqual(self._places(), [["|c1"], ["|c2"]])
                if saved:
                    self.assertEqual(_Scene.settle_nodes(), ["lightmaps"])
                    self.assertEqual(self.stored(SR.LIGHTMAPS), ["c1"])
                    self.assertNotIn("gone", SR.LIGHTMAPS.read_text(_Scene))
                self._undo_to("fan", "c1", "c2")
                self.assertEqual(self._places(), [["|c1"], ["|c2"], ["|fan"]])
                self._undo_to("fan")
                self.assertEqual(self._places(), [["|fan"]])
                self._undo_to()
                self.assertEqual(self._places(), [])
                _Scene.settle_nodes()
                self._undo_to("fan")
                self.assertEqual(self._places(), [["|fan"]], "all deleted at a save, and undone")

    def test_a_new_object_of_the_old_name_gets_nothing(self):
        self._fan()
        self._add({"c1": 1})
        _Scene.nodes["fan"] = "new"
        self.assertEqual(self._places(), [["|c1"]])
        del _Scene.nodes["c1"]
        self.assertEqual(self._places(), [])
        self.open()
        self.assertEqual(self._places(), [])

    def test_a_copy_beside_the_same_delivery_brought_in_again(self):
        """Ours gives each import a stamp of its own, so a copy is of the one it is made of."""
        entries = [_lit("fan", name_id="abc.1")]
        for carrier, fan in (("data_export1", "fan"), ("data_export2", "fan1")):
            self._bring(SR.LIGHTMAPS, entries, {fan: 1}, carrier)
            _Scene.note_nodes(brought=[carrier, fan])
        _Scene.nodes["copy"], _Scene.carried["node copy"] = "node copy", _Scene.carried["node fan"]
        self.assertEqual(self._places(), [["|copy"], ["|fan"], ["|fan1"]])
        del _Scene.nodes["fan"]
        self.assertEqual(self._places(), [["|copy"], ["|fan1"]])

    def test_a_tools_word_on_one_of_them_is_of_that_one(self):
        """One baked again, or taken back: the others keep what they have, by their names
        from here, for they are that object no more."""
        for made in ([_lit("Room|fan1", 0.5)], []):
            with self.subTest(made=bool(made)):
                self.setUp()
                self._fan()
                self._add({"Room|fan1": 1, "fan2": 1})
                back = {} if made else {SR.LIGHTMAPS: ["|Room|fan1"]}
                self.publish({SR.LIGHTMAPS: {"objects": made} if made else None}, taken_back=back)
                for opened in (False, True):
                    kept = {e["name"]: e["scaleOffset"][2] for e in SR.LIGHTMAPS.load(_Scene)["objects"]}
                    self.assertEqual(kept, {**({"fan1": 0.5} if made else {}), "fan": 0.0, "fan2": 0.0})
                    self.assertEqual(self._places(), [*([["|Room|fan1"]] if made else []), ["|fan"], ["|fan2"]])
                    _Scene.settle_nodes()
                    self.open()

    def test_one_kept_by_its_name_is_found_when_renamed(self):
        self._fan()
        self._add({"fan1": 1, "fan2": 1})
        self.publish({SR.LIGHTMAPS: None}, taken_back={SR.LIGHTMAPS: ["fan1"]})
        _Scene.nodes["Room|blower"] = _Scene.nodes.pop("fan2")
        for step in ("renamed", "saved", "opened"):
            with self.subTest(step):
                self.assertEqual(self._places(), [["|fan"], ["|Room|blower"]])
                _Scene.settle_nodes()
                self.assertEqual(self.stored(SR.LIGHTMAPS), ["fan", "blower"])
                if step == "saved":
                    self.open()

    def test_what_a_producer_states_of_one_leaves_the_others_theirs(self):
        self._fan()
        self._add({"fan1": 1})
        self.assertEqual(self._places({"objects": [_lit("fan", 0.5, name_path=["|fan"])]}), [["|fan"], ["|fan1"]])

    def test_what_a_copy_points_at_is_the_nearest(self):
        """A chain copied whole, and a light between two that no tree tells from another."""
        plane = _plane("P", source="Sun", contact="Low", name_id="abc.1", source_id="abc.2", contact_id="abc.3")
        self._bring(SR.SHADOWS, [plane], {"A|P": 1, "A|Sun": 2, "Low": 3})
        self._add({"B|P1": 1, "B|Sun": 2})
        self.assertEqual(self._places(spec=SR.SHADOWS), [["|A|P"], ["|B|P1"]])
        pointed = [(e["source_path"], e["contact_path"]) for e in self.file["shadows"]["planes"]]
        self.assertEqual(pointed, [(["|A|Sun"], ["|Low"]), (["|B|Sun"], ["|Low"])])
        made = {"planes": [_plane("P1", name_path=["|B|P1"])]}
        self.assertEqual(self._places(made, spec=SR.SHADOWS), [["|B|P1"], ["|A|P"]])
        self.assertEqual([e["source_path"] for e in self.file["shadows"]["planes"]], [["|B|Sun"], ["|A|Sun"]], "each its own")
        self._add({"Low1": 3})
        self.assertEqual(self._places(field="contact", spec=SR.SHADOWS), [None, None], "neither")

    def test_a_rig_copied_is_a_rig_of_its_own_joints(self):
        rig = _rig("door", "hinge", "leaf")
        for number, joint in enumerate(rig["joints"], 1):
            joint["name_id"] = f"abc.{number}"
        rig["grab"] = [{"node": "knob", "node_id": "abc.3"}]
        self._bring(SR.ARTICULATION, [rig], {"hinge": 1, "hinge|leaf": 2, "hinge|leaf|knob": 3})
        self._add({"hinge1": 1, "hinge1|leaf": 2, "hinge1|leaf|knob": 3})

        def held(made=None):
            self.write({SR.ARTICULATION: {"rigs": made} if made else None})
            rigs = self.file["articulation"]["rigs"]
            return [[p["name_path"] for p in r["joints"]] + [g["node_path"] for g in r["grab"]] for r in rigs]

        self.assertEqual(held(), [[[f"|{at}{part}"] for part in ("", "|leaf", "|leaf|knob")] for at in ("hinge", "hinge1")])
        own = _rig("door", "hinge")  # one of the two a tool's now
        own["joints"][0]["name_path"] = ["|hinge"]
        self.assertEqual(held([own])[1:], [[["|hinge1"], ["|hinge1|leaf"], ["|hinge1|leaf|knob"]]])

    def test_a_copy_of_a_modules_object_out_of_its_namespace(self):
        self._bring(SR.LIGHTMAPS, [_lit("fan", name_id="abc.1")], {"M:fan": 1}, "M:data_export")
        self._add({"fan": 1})
        self.assertEqual(self._places(), [["|M:fan"], ["|fan"]])

    def test_no_entry_is_of_another_deliverys_object(self):
        """The delivery brought in, and a module it was brought into before, whose tool took
        the lightmap back: the module's object has none."""
        self._fan()
        _Scene.modules["M:data_export"] = {}
        self._add({"M:fan": 1})
        self.assertEqual(self._places(), [["|fan"]])
        _Scene.modules["M:data_export"]["lightmaps"] = SR.LIGHTMAPS.make({"objects": [_lit("fan", 0.5)]}).text
        self.open()
        self.assertEqual(self._places(), [["|fan"], ["|M:fan"]])


class TestAnEntryItsProducerRefuses(_Case):
    """A producer that refuses one node (a shadow plane whose horizon map is
    gone and cannot be drawn again) says so: silence would leave what the scene
    stored of it standing, and the file naming a map that is not there."""

    def _write(self, **ctx):
        def shadows(ctx):
            ctx.withhold(SR.SHADOWS, "A_shadow has no map", nodes=["A_shadow"])
            return SR.SHADOWS.make({"planes": [_plane("B_shadow")]})

        snap = ExportSnapshot.assemble({SR.SHADOWS: shadows}, ExportContext(**ctx))
        read = snap.ctx.record(SR.SHADOWS, store=_Scene)
        shipped = json.loads(snap.compose(_Scene)["shadows"])
        return snap, self.names(SR.SHADOWS, shipped), self.names(SR.SHADOWS, read)

    def setUp(self):
        super().setUp()
        _Scene.nodes = {"A_shadow": "a", "B_shadow": "b", "C_shadow": "c"}
        self.publish({SR.SHADOWS: {"planes": [_plane(n) for n in _Scene.nodes]}})

    def test_the_write_ships_none_of_it_and_the_scene_keeps_it(self):
        with self.assertLogs("pythontk", "WARNING"):
            snap, shipped, read = self._write()
        self.assertEqual(shipped, ["B_shadow", "C_shadow"])
        self.assertEqual(read, shipped, "what another producer reads")
        self.assertEqual(sorted(self.stored(SR.SHADOWS)), sorted(_Scene.nodes))
        self.assertEqual(snap.noted["shadows"], ["A_shadow has no map"])

    def test_a_scoped_write_too(self):
        with self.assertLogs("pythontk", "WARNING"):
            _snap, shipped, _read = self._write(nodes=frozenset({"A_shadow", "C_shadow"}))
        self.assertEqual(shipped, ["C_shadow"])
        self.assertEqual(sorted(self.stored(SR.SHADOWS)), sorted(_Scene.nodes))

    def test_a_refusal_is_one_assemblys(self):
        ctx = ExportContext(reported=True)
        ctx.withhold(SR.SHADOWS, "no map", nodes=["A_shadow"])
        snap = ExportSnapshot.assemble({SR.SHADOWS: lambda ctx: None}, ctx)
        shipped = json.loads(snap.compose(_Scene)["shadows"])
        self.assertEqual(sorted(self.names(SR.SHADOWS, shipped)), sorted(_Scene.nodes))


class TestWhatTakesAnEntryBack(_Case):
    def setUp(self):
        super().setUp()
        _Scene.nodes = {"Wall": "w", "Floor": "f"}
        self.both = {"objects": [_lit("Wall"), _lit("Floor", 0.5)]}
        self.publish({SR.LIGHTMAPS: self.both})

    def test_a_tools_revert_names_what_it_takes_back(self):
        self.publish(
            {SR.LIGHTMAPS: {"objects": [_lit("Floor", 0.5)]}}, taken_back={SR.LIGHTMAPS: ["|Wall"]}
        )
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Floor"])
        self.publish({SR.LIGHTMAPS: None}, taken_back={SR.LIGHTMAPS: ["Floor"]})
        self.assertFalse(SR.LIGHTMAPS.is_present(_Scene))

    def test_a_tool_can_take_back_the_record_whole(self):
        self.publish({SR.LIGHTMAPS: None}, taken_back={SR.LIGHTMAPS: None})
        self.assertFalse(SR.LIGHTMAPS.is_present(_Scene))

    def test_a_tools_other_publish_leaves_the_rest_standing(self):
        """A delivery opened again, one more object baked in it."""
        _Scene.nodes["Door"] = "d"
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Door")]}})
        self.assertEqual(sorted(self.stored(SR.LIGHTMAPS)), ["Door", "Floor", "Wall"])

    def test_an_excluded_record_ships_none_and_stays_in_the_scene(self):
        self.write({SR.LIGHTMAPS: self.both}, excluded=frozenset({"lightmaps"}))
        self.assertNotIn("lightmaps", self.file)
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Wall", "Floor"])

    def test_a_refused_or_failed_record_ships_none_and_stays_in_the_scene(self):
        def refused(ctx):
            ctx.withhold(SR.LIGHTMAPS, "Lightmaps not published: Wall.")

        def failing(ctx):
            raise ValueError("broke")

        for producer in (refused, failing):
            with self.subTest(producer=producer.__name__):
                with self.assertLogs("pythontk", "WARNING") as logs:
                    snap = ExportSnapshot.assemble({SR.LIGHTMAPS: producer}, ExportContext())
                self.assertEqual(len(logs.output), 1, "said once")
                self.assertNotIn("lightmaps", snap.compose(_Scene))
                self.assertEqual(self.stored(SR.LIGHTMAPS), ["Wall", "Floor"])

    def test_which_of_some_nodes_a_stored_entry_describes(self):
        _Scene.nodes["Door"] = "d"
        self.assertEqual(
            _Scene.described(SR.LIGHTMAPS, ["|Wall", "Door"]), ["|Wall"]
        )


class TestEveryCarrier(_Case):
    """A module merged beside the scene's own record, referenced or left by an
    import, keeps its entries on its own carrier: a file states them all, on one."""

    def setUp(self):
        super().setUp()
        _Scene.nodes = {"Wall": "w", "M:Crate": "c", "M:Wall": "mw", "N:Lid": "l"}
        lit = {"version": SR.LIGHTMAPS.version}
        _Scene.modules = {
            "M:data_export": {"lightmaps": json.dumps({**lit, "objects": [_lit("Crate"), _lit("Wall", 0.5)], "probe": {"map": "m.exr"}})},
            "N:data_export": {"lightmap_metadata": json.dumps({**lit, "objects": [_lit("Lid")]})},
        }
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall")]}})
        self.open()

    def test_each_ones_entries_ship_beside_the_scenes_own(self):
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "M:Crate", "M:Wall", "N:Lid"])
        crate = self.file["lightmaps"]["objects"][1]
        self.assertEqual(crate["hierarchy"], ["M:Crate"], "by the name its file has")
        self.assertEqual(self.file["lightmaps"]["probe"]["map"], "m.exr")
        self.write({SR.LIGHTMAPS: {"objects": [_lit("M:Wall", 0.75)], "probe": {"map": "own.exr"}}})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["M:Wall", "Wall", "M:Crate", "N:Lid"])
        self.assertEqual(self.file["lightmaps"]["objects"][0]["scaleOffset"][2], 0.75, "its producer's word first")
        self.assertEqual(self.file["lightmaps"]["probe"]["map"], "own.exr")

    def test_a_file_without_the_data_node_says_whose_records_it_lacks(self):
        def said(*nodes):
            return _Scene.unshipped(ExportContext(nodes=frozenset(nodes) if nodes else None))

        self.assertIsNone(said(), "the whole scene")
        self.assertIsNone(said("Wall", "data_export"))
        self.assertIsNone(said("M:Crate", "M:data_export"))
        self.assertIn("(Lightmap Baker)", said("Wall"))
        _Scene.data, _Scene.modules = {}, {}
        self.assertIsNone(said("Wall"), "nothing recorded")

    def test_two_that_state_one_node_ship_the_first(self):
        _Scene.modules["M:data_export1"] = {"lightmaps": _Scene.modules["M:data_export"]["lightmaps"]}
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall"), _lit("M:Crate", 0.25)]}})
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "M:Crate", "M:Wall", "N:Lid"])
        self.assertEqual(self.file["lightmaps"]["objects"][1]["scaleOffset"][2], 0.25, "the scene's own")

    def test_a_write_leaves_out_what_it_does_not_ship_of_a_module(self):
        self.write({SR.LIGHTMAPS: None}, scope=("|M:Crate",), nodes=frozenset({"M:Crate"}))
        self.assertEqual(self.names(SR.LIGHTMAPS), ["M:Crate"])
        self.write({SR.LIGHTMAPS: None}, excluded=frozenset({"lightmaps"}))
        self.assertNotIn("lightmaps", self.file)

    def test_a_module_brought_in_under_a_group_keeps_each_node_its_own_entry(self):
        """Where an entry stood in its own file is read without the namespace its nodes
        were given since, beneath whatever they were brought in under."""
        shelf = {"version": SR.LIGHTMAPS.version, "objects": [_lit("Rack|Crate", 0.25), _lit("Crate", 0.5)]}
        _Scene.modules = {"M:data_export": {"lightmaps": json.dumps(shelf)}}
        _Scene.nodes = {"Set|M:Crate": "alone", "Set|M:Rack": "r", "Set|M:Rack|M:Crate": "racked"}
        self.open()
        for node, offset in (("Set|M:Rack|M:Crate", 0.25), ("Set|M:Crate", 0.5)):
            with self.subTest(node=node):
                self.write({SR.LIGHTMAPS: None}, scope=(f"|{node}",), nodes=frozenset({node}))
                entries = self.file["lightmaps"]["objects"]
                self.assertEqual([e["scaleOffset"][2] for e in entries], [offset])
                self.assertEqual(entries[0]["hierarchy"], node.split("|"), "as the scene has it")

    def test_a_module_an_import_brings_is_learned_as_it_came(self):
        """An import's own names are what its entries mean, renamed right after or not:
        the carrier may be in the scene before the nodes are (a node made, then
        grouped), so a name with no node yet is asked for again."""
        _Scene.modules["L:data_export"] = {
            "lightmaps": json.dumps({"version": SR.LIGHTMAPS.version, "objects": [_lit("Lamp")]})
        }
        _Scene.learn_nodes()
        _Scene.nodes["L:Lamp"] = "p"
        _Scene.learn_nodes()
        _Scene.nodes["L:Desk"] = _Scene.nodes.pop("L:Lamp")
        _Scene.learn_nodes()
        self.write({SR.LIGHTMAPS: None}, scope=("|L:Desk",), nodes=frozenset({"L:Desk"}))
        self.assertEqual(self.names(SR.LIGHTMAPS), ["L:Desk"])

    def test_a_save_keeps_the_entry_of_a_modules_node_renamed_since(self):
        """In its namespace or out of it. Its module's record can only name what its own
        file did, so the entry is the scene's own from that save."""
        _Scene.imported = frozenset({"M:data_export"})
        for name in ("M:Box", "Box"):
            with self.subTest(name=name):
                self.setUp()
                _Scene.imported = frozenset({"M:data_export"})
                _Scene.nodes[name] = _Scene.nodes.pop("M:Crate")
                self.assertEqual(_Scene.settle_nodes(), ["lightmaps"])
                self.assertEqual(_Scene.settle_nodes(), [], "said")
                self.assertEqual(self.stored(SR.LIGHTMAPS), ["Wall", name])
                left = json.loads(_Scene.modules["M:data_export"]["lightmaps"])
                self.assertEqual([e["name"] for e in left["objects"]], ["Wall"], "as its file names it")
                for opened in (False, True):
                    if opened:
                        self.open()
                    self.write({SR.LIGHTMAPS: None})
                    self.assertEqual(sorted(self.names(SR.LIGHTMAPS)), sorted(["Wall", name, "M:Wall", "N:Lid"]))
                    self.assertEqual(self.file["lightmaps"]["probe"]["map"], "m.exr")

    def test_a_save_leaves_a_module_nothing_when_all_its_nodes_are_renamed(self):
        lit = {"version": SR.LIGHTMAPS.version, "objects": [_lit("Lamp")]}
        _Scene.data, _Scene.imported = {}, frozenset({"M:data_export"})
        _Scene.modules = {"M:data_export": {"lightmaps": json.dumps(lit)}}
        _Scene.nodes = {"M:Lamp": "p"}
        self.open()
        _Scene.nodes = {"Desk": "p"}
        _Scene.settle_nodes()
        self.assertEqual(_Scene.modules, {"M:data_export": {}})
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Desk"])
        self.assertEqual(SR.LIGHTMAPS.load(_Scene)["version"], SR.LIGHTMAPS.version)

    def test_a_module_brought_in_twice_keeps_each_ones_own(self):
        """Each in a group of its own, both spelled alike: the second's names mean the
        nodes the first's do not."""
        rack = {"version": SR.LIGHTMAPS.version, "objects": [_lit("Rack", 0.25)]}
        _Scene.modules = {"data_export": {"lightmaps": json.dumps(rack)}}
        _Scene.nodes = {"A|Rack": "a"}
        self.open()
        rack["objects"] = [_lit("Rack", 0.75)]
        _Scene.modules["data_export1"] = {"lightmaps": json.dumps(rack)}
        _Scene.nodes["B|Rack"] = "b"
        _Scene.learn_nodes()
        for node, offset in (("A|Rack", 0.25), ("B|Rack", 0.75)):
            with self.subTest(node=node):
                self.write({SR.LIGHTMAPS: None}, scope=(f"|{node}",), nodes=frozenset({node}))
                self.assertEqual([e["scaleOffset"][2] for e in self.file["lightmaps"]["objects"]], [offset])

    def test_a_modules_derived_records_are_never_the_files(self):
        _Scene.modules["M:data_export"][SR.SHOTS.key] = SR.SHOTS.make({"fps": 24.0, "shots": [{"clip": "a", "start": 1, "end": 2}]}).text
        self.write({SR.SHOTS: None}, stored=True)
        self.assertNotIn(SR.SHOTS.key, self.file)

    def test_a_module_deleted_ships_none(self):
        _Scene.nodes = {"Wall": "w"}
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall"])

    def test_a_tools_publish_leaves_a_module_and_its_revert_takes_from_it(self):
        self.publish({SR.LIGHTMAPS: {"objects": [_lit("Wall", 0.5)]}})
        self.assertEqual(self.stored(SR.LIGHTMAPS), ["Wall"], "no copy of a module's")
        self.assertEqual(_Scene.described(SR.LIGHTMAPS, ["M:Crate", "N:Lid"]), ["M:Crate", "N:Lid"])
        self.publish({SR.LIGHTMAPS: None}, taken_back={SR.LIGHTMAPS: ["M:Crate"]})
        self.write({SR.LIGHTMAPS: None})
        self.assertEqual(self.names(SR.LIGHTMAPS), ["Wall", "M:Wall", "N:Lid"])


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""A delivered file's records point at its objects by the id each object carries.

The pass that writes the ids, each on the object where its entry says one stands
(``RecordIds``), then each format's writer of them: FBX (``FbxMedia.state_records``), GLB
(``finish_glb`` and the converter) and USD (``UsdDelivery.package``)."""

import copy
import json
import os
import unittest
import zipfile
from unittest import mock

from pythontk import Conformance, FbxMedia, HandoffRecord, MeshConvert, RecordSpec, TempArtifacts, UsdDelivery, UsdLayers, UsdObjects
from pythontk import SceneRecords as SR
from pythontk.core_utils.engines.scene_export import scene_records
from pythontk.core_utils.engines.scene_export.record_ids import RecordIds
from pythontk.file_utils.mesh_convert.glb.edit import GlbEdit
import test_fbx_media as fbx_fixtures
import test_mesh_convert as glb_fixtures

#: ``(name, parent, id)``: what every record below names, each name once, but for
#: ``Crate``, which each of two rooms holds.
OBJECTS = [
    ("RoomA", None, None),  # 0
    ("Crate", 0, None),  # 1
    ("RoomB", None, None),  # 2
    ("Crate", 2, None),  # 3
    ("Lamp", None, None),  # 4
    ("Crate_shadow", 0, None),  # 5
    ("Floor", None, None),  # 6
    ("Chair", None, None),  # 7
    ("Chair_LOD0", 7, None),  # 8
    ("Chair_LOD1", 7, None),  # 9
    ("Hinge", None, None),  # 10
    ("Handle", 10, None),  # 11
    ("Unnamed", None, None),  # 12: no record names it
]


def payloads():
    """Every record that points at a node of the file, over :data:`OBJECTS`."""
    unit = {"t": [0.0, 0.0, 0.0], "q": [0.0, 0.0, 0.0, 1.0]}
    records = {
        "lightmaps": {
            "objects": [
                {"name": "Crate", "map": "a.exr", "scaleOffset": [1, 1, 0, 0], "hierarchy": ["RoomA", "Crate"]},
                {"name": "Crate", "map": "a.exr", "scaleOffset": [1, 1, 0, 0], "hierarchy": ["RoomB", "Crate"]},
            ],
            "probe": {
                "map": "p.exr",
                "position": [0, 0, 0],
                "box": {"min": [0, 0, 0], "max": [1, 1, 1]},
                "highlights": [{"map": "h.exr", "objects": [{"name": "Crate", "hierarchy": ["RoomB", "Crate"]}]}],
            },
        },
        "shadows": {
            "planes": [
                {
                    "name": "Crate_shadow", "source": "Lamp", "contact": "Floor", "intensity": 1.0,
                    "source_type": "point", "source_size": 0.1, "source_angle": 0.0, "follow_source": True,
                    "ground": 0.0, "radius": 1.0, "height": 1.0, "max_stretch": 2.0, "canvas": [-1.0, 1.0, -1.0, 1.0],
                    "falloff_power": 1.0, "fade_height": 1.0, "source_ramp": 1.0,
                    "horizon": {
                        "size": 8, "spans": 1, "bounds": [0.0, 0.0, 1.0, 1.0], "height_scale": 1.0,
                        "frame_a": [1.0, 0.0, 0.0], "frame_b": [0.0, 0.0, 1.0],
                        "texture": "horizon.png", "rect": [1.0, 1.0, 0.0, 0.0],
                    },
                }
            ]
        },
        "lods": {"groups": [{"name": "Chair", "levels": ["Chair_LOD0", "Chair_LOD1"], "heights": [0.5, 0.1]}]},
        "articulation": {
            "rigs": [
                {
                    "name": "Door",
                    "joints": [{"parent": -1, **unit, "anchor": unit, "rotate_order": "xyz", "channels": [], "name": "Hinge"}],
                    "grab": [{"node": "Handle", "joint": 0}],
                }
            ]
        },
        "render_effects": {
            "tracks": [{"node": "Lamp"}],
            "materials": [{"material": "Lamp"}],
            "curves": [
                {"clip": "Open", "target": "Lamp", "channel": "visibility", "keys": [[0.0, 1.0, "step"]]},
                {"clip": "Open", "target": "Lamp", "channel": "emission", "keys": [[0.0, 1.0, "step"]]},
            ],
        },
    }
    return {key: {"version": SR.by_key(key).version, **payload} for key, payload in records.items()}


#: Each place :func:`payloads` points at a node, and the object (of
#: :data:`OBJECTS`) it means.
MEANT = {
    ("lightmaps", "objects", 0, "name_id"): 1,
    ("lightmaps", "objects", 1, "name_id"): 3,
    ("lightmaps", "probe", "highlights", 0, "objects", 0, "name_id"): 3,
    ("shadows", "planes", 0, "name_id"): 5,
    ("shadows", "planes", 0, "source_id"): 4,
    ("shadows", "planes", 0, "contact_id"): 6,
    ("lods", "groups", 0, "name_id"): 7,
    ("lods", "groups", 0, "levels_id", 0): 8,
    ("lods", "groups", 0, "levels_id", 1): 9,
    ("articulation", "rigs", 0, "joints", 0, "name_id"): 10,
    ("articulation", "rigs", 0, "grab", 0, "node_id"): 11,
    ("render_effects", "tracks", 0, "node_id"): 4,
    ("render_effects", "curves", 0, "target_id"): 4,
}


def placed(objects=None, meant=MEANT):
    """:func:`payloads` as their producers state them: beside each name the places of its object."""
    records = payloads()
    for place, index in meant.items():
        *steps, field = place if isinstance(place[-1], str) else place[:-1]
        entry = records
        for step in steps:
            entry = entry[step]
        at, beside = [RecordSpec.place(path(index, objects or OBJECTS))], field.removesuffix("_id") + "_path"
        if isinstance(place[-1], str):
            entry[beside] = at
        else:
            entry.setdefault(beside, []).append(at)
    return records


def path(index, objects=OBJECTS):
    """The names of *index* of *objects* from the root down."""
    name, parent, *_ = objects[index]
    return (*(path(parent, objects) if parent is not None else ()), name)


def ids_of(objects):
    """:class:`RecordIds` over ``(name, parent, id)`` of each of *objects*, as its file has it."""
    return RecordIds.of_tree((*row, False) for row in objects)


def held(records):
    """``{place: id}`` of every id *records* hold, whatever holds it; none that is empty."""
    found = {}

    def walk(value, at):
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, (*at, key))
        elif isinstance(value, list):
            for index, item in enumerate(value):
                walk(item, (*at, index))
        elif value and any(str(step).endswith("_id") for step in at):
            found[at] = value

    walk(records, ())
    return found


class TestTheLookup(unittest.TestCase):
    """The object of an id (``find``), and the one at a place (``at``)."""

    def test_an_id_is_each_object_that_carries_it(self):
        ids = ids_of([("Crate", None, "aa.1"), ("Crate1", None, "aa.1"), ("Lamp", None, "aa.10"), ("Sign", None, None)])
        asked = {"aa.1": [0, 1], "aa.10": [2], "aa": [], "AA.1": [], "bb.1": [], "": []}
        self.assertEqual({id: ids.find(id) for id in asked}, asked)

    def test_the_shared_cases(self):
        """What every port is held to: beside its entry's own object, the nearest of several."""
        for case in Conformance.cases("record_ids", seed=3)["cases"]:
            objects, asks = case["input"]["objects"], case["input"]["asks"]
            ids = RecordIds(((o["id"], ()) for o in objects), [o["parent"] for o in objects])
            self.assertEqual([ids.find(ask["id"], ask["beside"]) for ask in asks], case["expected"], case["name"])

    def test_a_trees_cycle_ends_beside_an_object_too(self):
        ids = ids_of([("A", 1, "aa.1"), ("B", 0, "aa.2"), ("C", None, "aa.2")])
        self.assertEqual(ids.find("aa.2", 0), [1])

    def test_a_place_from_the_root_is_that_object_alone(self):
        ids = ids_of(OBJECTS)
        asked = {"|RoomB|Crate": [3], "|RoomA|Crate": [1], "|Crate": [], "|RoomC|Crate": [], "|roomb|Crate": []}
        self.assertEqual({at: ids.at(at) for at in asked}, asked)
        self.assertEqual(ids_of([("Crate", None, None)] * 2).at("|Crate"), [], "never one of two")
        self.assertEqual(ids_of([("ns:Crate", None, None)]).at("|Crate"), [], "a namespace is part of the name")

    def test_a_place_alone_is_the_object_wherever_the_file_hangs_it(self):
        """Of a host where no two objects share a name, a parent outside the write is dropped,
        a skinned mesh goes to the root and an instanced collection's under the Empty that
        shows it (measured, 5.1). Bugs (2026-12-28): that last had no id, and a bone of an
        object's name took the id or kept it from being given."""
        rows = [("Room", None), ("Rig", 0), ("hip", 1), ("Door", 2), ("Door", 3), ("Lamp", 2), ("inst", None), ("fan", 6)]
        ids = RecordIds.of_tree((name, above, None, name in ("hip", "Lamp") or at == 3) for at, (name, above) in enumerate(rows))
        asked = {"||Door": [4], "||Rig|hip|Door": [3], "||Rig|hip": [2], "||Lamp": [], "||fan": [7], "||Rig": [1], "||hip": []}
        self.assertEqual({at: ids.at(at) for at in asked}, asked)
        self.assertEqual(ids.at("|Room|Rig|hip|Door|Door"), [4], "from the root too")

    def test_copies_of_one_object_are_all_it(self):
        ids = ids_of([("inst0", None, None), ("fan", 0, None), ("inst1", None, None), ("fan", 2, None)])
        self.assertEqual((ids.at("||fan"), ids.at("|fan")), ([1, 3], []))

    def test_a_name_may_hold_what_parts_a_place(self):
        """Bug (2026-12-28): ``a|b`` was read as ``b`` under ``a``."""
        ids = ids_of([("a|b", None, None), ("a", None, None), ("b", 1, None)])
        self.assertEqual([ids.at(RecordSpec.place(names)) for names in (["a|b"], ["a", "b"])], [[0], [2]])

    def test_a_cycle_ends(self):
        self.assertEqual([places[0] for places in ids_of([("A", 1, None), ("B", 0, None)]).places], ["|B|A", "|A|B"])


class TestBroughtIn(unittest.TestCase):
    def test_a_delivery_gets_a_stamp_of_its_own_objects_and_lists_together(self):
        """Each text that holds an id is given together; what only looks like one stays."""
        record = {"groups": [{"name": "aa.1 lod", "name_id": "aa.1", "levels_id": ["aa.10", ""], "map": "aab.1"}]}
        texts = ["aa", "aa.1", "aa.10", json.dumps(record), json.dumps({"aa.2": "root/hip"})]
        first, second = RecordIds.renewed(texts), RecordIds.renewed(texts)
        for made in (first, second):
            stamp = made[0]
            self.assertEqual((len(stamp), stamp == "aa"), (12, False))
            entry = {"name": "aa.1 lod", "name_id": f"{stamp}.1", "levels_id": [f"{stamp}.10", ""], "map": "aab.1"}
            self.assertEqual(made[1:3], [f"{stamp}.1", f"{stamp}.10"])
            self.assertEqual([json.loads(text) for text in made[3:]], [{"groups": [entry]}, {f"{stamp}.2": "root/hip"}])
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(RecordIds.renewed([]), [])

    def test_a_stamp_another_file_holds_stays(self):
        """A copy of a reference's object, and a plane whose light is that reference's: the
        list, or the light, is the other file's to change, whether that file is there or not."""
        ours = ["abc.1", "def", "def.1", '{"planes": [{"name_id": "def.1", "source_id": "abc.2"}]}']
        copy, stamp, plane, held = RecordIds.renewed(ours)
        self.assertEqual(copy, "abc.1")
        self.assertNotEqual(stamp, "def")
        self.assertEqual((plane, held), (f"{stamp}.1", f'{{"planes": [{{"name_id": "{stamp}.1", "source_id": "abc.2"}}]}}'))

    def test_a_list_and_its_objects_with_no_stamp_beside_them(self):
        """What a merge of two data nodes leaves: entries of a file whose own node is gone."""
        stamp, copy, held = RecordIds.renewed(["def", "abc.1", '{"objects": [{"name_id": "abc.1"}]}'])
        self.assertEqual(json.loads(held), {"objects": [{"name_id": copy}]})
        self.assertFalse({stamp, copy.partition(".")[0]} & {"abc", "def"})


class TestThePass(unittest.TestCase):
    def setUp(self):
        self.records = placed()

    def test_the_payloads_are_ones_the_standard_accepts(self):
        for key, payload in self.records.items():
            self.assertEqual(SR.problems(SR.by_key(key), ids_of(OBJECTS).state({key: payload}).records[key]), [], key)

    def test_every_record_that_points_at_a_node_is_covered(self):
        """The ``materials`` record names no node."""
        self.assertEqual({spec.key for spec in SR.all() if spec.names} - {"materials"}, set(self.records))

    def test_each_place_holds_the_id_its_object_carries(self):
        stated = ids_of(OBJECTS).state(self.records)
        self.assertEqual(stated.lacking, [])
        self.assertEqual(held(stated.records), {place: stated.ids[index] for place, index in MEANT.items()})
        self.assertEqual(set(stated.ids), set(MEANT.values()), "an object no record names has none")

    def test_the_numbers_count_the_objects_pointed_at(self):
        stated = ids_of(OBJECTS).state(self.records)
        self.assertRegex(stated.stamp, r"^[0-9a-f]{12}$")
        self.assertEqual(list(stated.ids.values()), [f"{stated.stamp}.{n}" for n in range(1, len(stated.ids) + 1)])
        self.assertEqual(list(stated.ids), sorted(stated.ids), "in the file's own order")

    def test_a_record_says_what_it_did(self):
        given = copy.deepcopy(self.records)
        stated = ids_of(OBJECTS).state(self.records)
        self.assertEqual(self.records, given, "what was handed in is untouched")
        for key, payload in stated.records.items():
            spec = SR.by_key(key)
            self.assertEqual(spec.without_ids(payload), payloads()[key])
            self.assertEqual(list(spec.without_ids(payload)), list(payloads()[key]))
            self.assertNotIn("_path", json.dumps(payload), "where a node stands is told once: by its id")
            self.assertIsNone(SR.accepted(spec, payload)[1], "still the version every reader reads")
            self.assertEqual(spec.make(payload).payload, payload, "and its ids survive its declaration")

    def test_each_file_is_its_own_stamp(self):
        ids = ids_of(OBJECTS)
        self.assertNotEqual(ids.state(self.records).stamp, ids.state(self.records).stamp)
        self.assertEqual(ids.state(self.records, stamp="aa").ids[1], "aa.1")

    def test_a_file_whose_records_point_at_nothing_holds_no_id(self):
        for records in ({}, {"materials": {"version": 1, "materials": [{"name": "Crate"}]}}, {"unknown": 3}):
            stated = ids_of(OBJECTS).state(records)
            self.assertEqual((stated.stamp, stated.ids, stated.lacking), ("", {}, []))
            self.assertLessEqual(stated.records.items(), records.items())

    def test_an_object_left_out_gives_its_id_to_no_other_of_its_name(self):
        """Bug (2026-12-27): its record's name was searched for, and the one of the name
        the file did hold got the id."""
        tracks = [{"node": "Crate", "node_path": ["|Attic|Crate"]}, {"node": "Lamp", "node_path": ["|Lamp"]}]
        stated = ids_of(OBJECTS).state({"render_effects": {"version": 1, "tracks": tracks}})
        self.assertEqual(held(stated.records), {("render_effects", "tracks", 1, "node_id"): stated.ids[4]})
        self.assertEqual(set(stated.ids), {4})
        self.assertEqual(stated.lacking, ["render_effects 'Crate'"])

    def test_two_groups_of_one_name_have_an_id_each(self):
        """Bug (2026-12-27): several answered to the name, so none had one."""
        objects = [("RoomA", None, None), ("Chair", 0, None), ("L0", 1, None), ("RoomB", None, None), ("Chair", 3, None), ("L0", 4, None)]
        groups = [
            {"name": "Chair", "name_path": [f"|{room}|Chair"], "levels": ["L0"], "levels_path": [[f"|{room}|Chair|L0"]]}
            for room in ("RoomB", "RoomA")
        ]
        stated = ids_of(objects).state({"lods": {"groups": groups}})
        found = [(group["name_id"], *group["levels_id"]) for group in stated.records["lods"]["groups"]]
        self.assertEqual(found, [(stated.ids[4], stated.ids[5]), (stated.ids[1], stated.ids[2])])
        self.assertEqual(stated.lacking, [])

    def test_some_levels_of_a_group_are_not_in_the_file(self):
        paths = [["|Chair|Chair_LOD0"], ["|Chair|Chair_LOD9"]]
        lods = {"groups": [{"name": "Chair", "levels": ["Chair_LOD0", "Chair_LOD9"], "levels_path": paths}]}
        stated = ids_of(OBJECTS).state({"lods": lods})
        self.assertEqual(stated.records["lods"]["groups"][0]["levels_id"], [stated.ids[8], ""])

    def test_a_name_alone_is_never_searched_for_and_is_said(self):
        """Bug (2026-12-28): an entry that said neither where its node stands nor an id had
        none in the file, and the log told of nothing."""
        stated = ids_of(OBJECTS).state(payloads())
        self.assertEqual((stated.ids, stated.records), ({}, payloads()))
        self.assertEqual(len(stated.lacking), len({(at[0], OBJECTS[index][0]) for at, index in MEANT.items()}))
        self.assertIn("shadows 'Lamp'", stated.lacking)
        self.assertNotIn("Lamp'", " ".join(row for row in stated.lacking if "effects" in row).replace("effects 'Lamp'", "", 1))

    def test_an_object_in_several_places_shares_one_id(self):
        """An instance's: whichever of them the file holds. Bug (2026-12-28): the first
        alone was stated, so a write of the second gave none."""
        track = {"node": "Crate", "node_path": ["|RoomA|Crate", "|RoomB|Crate", "|RoomC|Crate"]}
        stated = ids_of(OBJECTS).state({"render_effects": {"version": 1, "tracks": [track]}})
        self.assertEqual((set(stated.ids), len(set(stated.ids.values()))), ({1, 3}, 1))
        self.assertEqual(stated.records["render_effects"]["tracks"][0]["node_id"], stated.ids[1])
        self.assertEqual(stated.lacking, [])

    def test_an_id_the_format_does_not_have_is_no_objects(self):
        """A file from anywhere may hold one: the write says it and goes on."""
        for given in (7, [7], {}, None, "", "aa.1"):
            tracks = [{"node": "Lamp", "node_id": given}, {"node": 7}, "Lamp"]
            stated = ids_of(OBJECTS).state({"render_effects": {"version": 1, "tracks": tracks}})
            self.assertEqual((stated.ids, stated.lacking), ({}, ["render_effects 'Lamp'"]), given)

    def test_an_entry_of_a_record_holds_what_was_stated_for_it(self):
        """A key the record does not declare is left out; no entry of a list is, so each id
        stays beside its name."""
        track = {"node": "Lamp", "node_path": ["|Lamp"], "mine": 1}
        lods = {"groups": [{"name": "Chair", "levels": ["Chair_LOD0", "Chair_LOD1"], "heights": [0.5, 0.1], "mine": 1}]}
        lods["groups"][0]["levels_path"] = [["|Gone"], ["|Chair|Chair_LOD1"]]
        given = {"render_effects": {"version": 4, "tracks": [track]}, "lods": {"version": 2, **lods}}
        made = {key: SR.by_key(key).make(payload).payload for key, payload in given.items()}
        stated = ids_of(OBJECTS).state(made)
        self.assertEqual(stated.records["lods"]["groups"][0]["levels_id"], ["", stated.ids[9]])
        self.assertEqual(stated.records["render_effects"]["tracks"][0]["node_id"], stated.ids[4])

    def test_a_name_an_entry_no_longer_gives_keeps_nothing_beside_it(self):
        """A light its maker finds no more, in an entry that said which it was: told of as no
        field the record does not declare, and in no file."""
        shadows = placed()["shadows"]
        shadows["planes"][0].update(source="", source_id="old.1")
        with mock.patch.object(scene_records.logger, "warning") as warned:
            made = SR.by_key("shadows").make(shadows).payload
        warned.assert_not_called()
        entry = ids_of(OBJECTS).state({"shadows": made}).records["shadows"]["planes"][0]
        self.assertFalse({"source_id", "source_path"} & entry.keys())


class TestWrittenAgain(unittest.TestCase):
    """A scene holding what a file brought in, ids and all, writes its own file."""

    def setUp(self):
        self.first = ids_of(OBJECTS).state(placed())

    def objects(self, change=lambda index, name, parent: (name, parent)):
        """The first file's objects as a scene holds them, each through *change*."""
        return [(*change(i, name, parent), self.first.ids.get(i)) for i, (name, parent, _id) in enumerate(OBJECTS)]

    def test_a_renamed_and_reparented_object_is_still_its_entrys(self):
        ids = ids_of(self.objects(lambda i, name, parent: (f"node{i}", None)))
        again = ids.state(self.first.records)
        self.assertNotEqual(again.stamp, self.first.stamp)
        self.assertEqual(held(again.records), {place: again.ids[index] for place, index in MEANT.items()})

    def test_the_id_outranks_the_name(self):
        """Two objects swapped names since: each entry's stays its own."""
        swap = {1: "Lamp", 4: "Crate"}
        again = ids_of(self.objects(lambda i, name, parent: (swap.get(i, name), parent))).state(self.first.records)
        self.assertEqual(again.records["shadows"]["planes"][0]["source_id"], again.ids[4])

    def test_an_object_twice_in_the_scene_shares_one_id(self):
        again = ids_of([*self.objects(), ("Lamp", 0, self.first.ids[4])]).state(self.first.records)
        self.assertEqual(again.ids[4], again.ids[13])
        self.assertEqual(again.records["shadows"]["planes"][0]["source_id"], again.ids[4])
        self.assertEqual(len(set(again.ids.values())), len(set(MEANT.values())))

    def test_an_entry_by_id_is_the_copy_another_entry_says(self):
        """An imported object and the copy an artist made of it carry one id: what is said
        of it by that id alone is the one's a place says. Bug (2026-12-29): the two went
        first as one object, and the entry that says its place had no id."""
        lit = {"version": 1, "objects": [{"name": "Lamp", "name_path": ["|RoomA|Lamp"]}]}
        fade = {"version": 1, "tracks": [{"node": "Lamp", "node_id": self.first.ids[4]}]}
        copies = [("RoomA", None, None), ("Lamp", 0, self.first.ids[4]), ("Lamp.001", 0, self.first.ids[4])]
        stated = ids_of(copies).state({"lightmaps": lit, "render_effects": fade})
        self.assertEqual((set(stated.ids), stated.lacking), ({1}, []))
        self.assertEqual(set(held(stated.records).values()), {stated.ids[1]})

    def test_the_whole_object_goes_before_one_place_of_it(self):
        """An instance's entries mean it wherever it stands, by place or by id; a highlight
        one place of it. Bug (2026-12-28): the highlight's went first, and the object's
        lightmap and fade had no id."""
        crate = ["|RoomA|Crate", "|RoomB|Crate"]
        copies = [{"name": "Crate", "name_path": [place]} for place in crate]
        lit = {"version": 1, "objects": [{"name": "Crate", "name_path": crate}], "probe": {"highlights": [{"objects": copies}]}}
        fade = {"version": 1, "tracks": [{"node": "Crate", "node_path": crate}]}
        first = ids_of(OBJECTS).state({"lightmaps": lit, "render_effects": fade})
        objects = [(name, parent, first.ids.get(i)) for i, (name, parent, _id) in enumerate(OBJECTS)]
        lit = {**first.records["lightmaps"], "probe": lit["probe"]}  # a converter's own word, by place
        for stated in (first, ids_of(objects).state({**first.records, "lightmaps": lit})):
            maps, effects = stated.records["lightmaps"], stated.records["render_effects"]
            self.assertEqual({1: stated.ids[1], 3: stated.ids[1]}, stated.ids)
            self.assertEqual([e.get("name_id") for e in maps["objects"]], [stated.ids[1]])
            self.assertEqual([e.get("node_id") for e in effects["tracks"]], [stated.ids[1]])
            self.assertNotIn("name_id", json.dumps(maps["probe"]))
            self.assertEqual(stated.lacking, ["lightmaps 'Crate'"])

    def test_the_path_outranks_the_id(self):
        """What its producer says now, over what the entry held of a file before."""
        effects = {"version": 1, "tracks": [{"node": "Lamp", "node_path": ["|Floor"], "node_id": self.first.ids[4]}]}
        again = ids_of(self.objects()).state({"render_effects": effects})
        self.assertEqual(set(again.ids), {6})

    def test_a_stale_id_no_object_carries_is_said(self):
        again = ids_of(OBJECTS).state(self.first.records)
        self.assertEqual((again.ids, held(again.records)), ({}, {}))
        self.assertIn("lods 'Chair_LOD1'", again.lacking)


class FileCase(unittest.TestCase):
    """What every format's file is held to: :meth:`ids` and :meth:`records` read it."""

    def setUp(self):
        self.temp = TempArtifacts("test_record_ids", policy="scoped")
        self.addCleanup(self.temp.cleanup)
        self.dir = self.temp.dir_path()

    def assertPointed(self, ids, records, meant=MEANT, stamp=True):
        """*records* point at the objects of a file holding *ids*, ``{name path: id}``."""
        paths = {index: "|".join(path(index)) for index in range(len(OBJECTS))}
        self.assertEqual(held(records), {place: ids[paths[index]] for place, index in meant.items()})
        carried = {at: id for at, id in ids.items() if id}
        of_file = {id.partition(".")[0] for id in carried.values()}
        self.assertEqual(len(of_file), 1)
        self.assertEqual({carried.pop("data_export")}, of_file, "and the stamp alone on data_export")
        self.assertEqual(set(carried), {paths[index] for index in meant.values()})


def texts(records):
    """*records* as a host hands them to a writer."""
    return {key: SR.by_key(key).encode(payload) for key, payload in records.items()}


class TestFbx(FileCase):
    """``FbxMedia.state_records`` and ``set_record``."""

    def build(self, name="scene.fbx", objects=OBJECTS):
        """A binary FBX of *objects*, as a host writes one: no carrier yet."""
        models = [
            ("Model", [1000 + i, name.encode() + b"\x00\x01Model", b"Null"], []) for i, (name, _p, _i) in enumerate(objects)
        ]
        wires = [
            ("C", [b"OO", 1000 + i, 0 if parent is None else 1000 + parent], [])
            for i, (_n, parent, _i) in enumerate(objects)
        ]
        file = os.path.join(self.dir, name)
        return fbx_fixtures._write_fbx(file, [("Objects", [], models), ("Connections", [], wires)])

    @staticmethod
    def ids(file):
        """``{name path: id}`` of every Model, as any FBX reader finds a user property."""
        with open(file, "rb") as fh:
            _version, roots, _fid, _magic = FbxMedia._load(fh.read())
        found = {}
        graph = FbxMedia._model_graph(*(next(r for r in roots if r.name == n) for n in (b"Objects", b"Connections")))
        for uid, model in graph["records"].items():
            chain = [uid]
            while chain[-1] in graph["parent"]:
                chain.append(graph["parent"][chain[-1]])
            rows = FbxMedia._find_properties(model)
            heads = map(FbxMedia._scalars, rows.children if rows else ())
            held = [head for head in heads if head[0] == RecordIds.KEY.encode()]
            assert all(head[1:4] == [b"KString", b"", b"U"] for head in held) and len(held) < 2, held
            found["|".join(graph["names"][u] for u in reversed(chain))] = held[0][4].decode() if held else ""
        return found

    def test_every_record_points_by_the_ids_its_models_hold(self):
        file = self.build()
        self.assertTrue(FbxMedia.state_records(file, texts(placed())))
        records = FbxMedia.records(file)
        self.assertPointed(self.ids(file), records)
        for key, payload in payloads().items():
            self.assertEqual(SR.by_key(key).without_ids(records[key]), payload, "as a reader by name reads it")

    def test_a_file_written_again_holds_its_new_ids_alone(self):
        file = self.build()
        FbxMedia.state_records(file, texts(placed()))
        first = self.ids(file)
        FbxMedia.state_records(file, texts(placed()))
        self.assertPointed(self.ids(file), FbxMedia.records(file))
        self.assertNotEqual(self.ids(file)["data_export"], first["data_export"])
        FbxMedia.state_records(file, {})
        self.assertEqual(set(self.ids(file).values()), {""}, "no record left to point at one")
        self.assertNotIn("data_export", self.ids(file))

    def test_a_record_replaced_after_the_write_points_too(self):
        """The highlight copies and the recut records go in by ``set_record``."""
        file = self.build()
        given = placed()
        probe = given["lightmaps"].pop("probe")
        FbxMedia.state_records(file, texts(given))
        FbxMedia.set_record(file, "lightmaps", {**FbxMedia.record(file, "lightmaps"), "probe": probe})
        self.assertPointed(self.ids(file), FbxMedia.records(file))

    def test_the_note_states_the_sizes_the_file_holds(self):
        file = self.build()
        given = texts(placed())
        note = {"version": 1, "records": HandoffRecord.sizes(given)}
        FbxMedia.state_records(file, {**given, "handoff": json.dumps(note)})
        with open(file, "rb") as fh:
            _version, roots, _fid, _magic = FbxMedia._load(fh.read())
        rows = FbxMedia._find_properties(dict(FbxMedia._models(roots))["data_export"]).children
        held = {head[0].decode(): head[4] for head in map(FbxMedia._scalars, rows) if len(head) > 4}
        self.assertEqual(json.loads(held["handoff"])["records"], {key: len(held[key]) for key in given})

    def test_a_file_whose_records_are_dropped_holds_no_id(self):
        file = self.build()
        FbxMedia.state_records(file, texts(placed()))
        FbxMedia.drop_records(file)
        self.assertEqual(set(self.ids(file).values()), {""})

    def test_what_a_host_copied_onto_an_objects_data_goes_too(self):
        """Bug (2026-12-29): a host brought a USD in and gave a mesh's data the id, an
        armature's the table, a GLB each bone's; its FBX held them beside the Models'."""
        file = self.build()
        with open(file, "rb") as fh:
            version, roots, footer_id, magic = FbxMedia._load(fh.read())
        s, hlen = FbxMedia._pack_string, FbxMedia._header_fmt(True)[1]
        for uid, kind, name in ((1, b"Geometry", RecordIds.KEY), (2, b"NodeAttribute", RecordIds.KEY), (3, b"NodeAttribute", RecordIds.JOINTS)):
            node = FbxMedia._new_record(kind, [FbxMedia._pack_long(uid), s(b"x\x00\x01" + kind), s(b"Mesh")], (), hlen)
            for key, text in ((name, "0ld.7"), ("mine", "my own")):
                cells = (key.encode(), b"KString", b"", b"U", text.encode())
                FbxMedia._properties(node, hlen).children.append(FbxMedia._new_record(b"P", tuple(map(s, cells)), (), hlen))
            roots[0].children.append(node)
        FbxMedia._promote(FbxMedia._write_part(file, version, roots, footer_id, magic), file)
        for write in (lambda: FbxMedia.state_records(file, texts(placed())), lambda: FbxMedia.drop_records(file)):
            write()
            with open(file, "rb") as fh:
                data = fh.read()
            self.assertEqual((data.count(b"0ld.7"), data.count(b"my own")), (0, 3))

    def test_what_a_delivery_brought_in_is_written_with_ids_of_this_file(self):
        """Its objects carry their ids out, renamed since, and its records hold them."""
        file = self.build()
        FbxMedia.state_records(file, texts(placed()))
        old, brought = self.ids(file), FbxMedia.records(file)
        with open(file, "rb") as fh:
            version, roots, footer_id, magic = FbxMedia._load(fh.read())
        lamp = dict(FbxMedia._models(roots))["Lamp"]
        FbxMedia._replace_prop(lamp, 1, FbxMedia._pack_string(b"Spot\x00\x01Model"))
        FbxMedia._promote(FbxMedia._write_part(file, version, roots, footer_id, magic), file)
        FbxMedia.state_records(file, texts(brought))
        ids = self.ids(file)
        ids["Lamp"] = ids.pop("Spot")
        self.assertPointed(ids, FbxMedia.records(file))
        self.assertFalse(set(old.values()) - {""} & set(ids.values()))

    def test_an_object_left_out_is_said_by_the_files_own_name(self):
        file = self.build()
        track = {"node": "Crate", "node_path": ["|Attic|Crate"]}
        effects = {"version": SR.VISIBILITY.version, "tracks": [track]}
        with self.assertLogs("pythontk", level="INFO") as said:
            FbxMedia.state_records(file, texts({"render_effects": effects}))
        self.assertEqual(len(said.records), 1)
        self.assertEqual(said.records[0].levelname, "WARNING")
        self.assertIn("scene.fbx: ", said.output[0])
        self.assertIn("render_effects 'Crate'", said.output[0])
        self.assertNotIn(self.dir, said.output[0])
        self.assertEqual(FbxMedia.record(file, "render_effects"), {**effects, "tracks": [{"node": "Crate"}]})

    def test_a_text_file_holds_no_id_and_says_so(self):
        file = os.path.join(self.dir, "text.fbx")
        with open(file, "w", encoding="utf-8", newline="") as fh:
            fh.write(fbx_fixtures.StateRecordsTestCase.ASCII)
        with self.assertLogs("pythontk", level="INFO") as said:
            self.assertTrue(FbxMedia.state_records(file, texts(placed())))
        self.assertIn("holds no object ids", said.output[0])
        with open(file, encoding="utf-8") as fh:
            text = fh.read()
        self.assertNotIn("_id&quot;", text)
        self.assertNotIn("_path&quot;", text)
        self.assertNotIn(RecordIds.KEY, text)
        with self.assertNoLogs("pythontk", level="INFO"):  # none of them points at an object
            FbxMedia.state_records(file, {"audio": '{"version": 2}'})

    def test_a_file_of_fbx_2010_holds_none_and_says_so(self):
        file = os.path.join(self.dir, "old.fbx")
        with open(file, "w", encoding="utf-8", newline="") as fh:
            fh.write("; FBX 6.1.0 project file\nFBXHeaderExtension:  {\n\tFBXVersion: 6100\n}\n")
        with self.assertLogs("pythontk", level="WARNING") as said:
            self.assertFalse(FbxMedia.state_records(file, texts(placed())))
        self.assertIn("no object ids", said.output[0])


class TestGlb(FileCase):
    """``finish_glb`` on a host's own GLB, and the GLB an FBX is converted to."""

    def build(self, name="scene.glb", ids=None):
        """A GLB of :data:`OBJECTS`, as a host's exporter writes one, each node
        holding the property of *ids* a scene gave it."""
        nodes = [{"name": name} for name, _parent, _id in OBJECTS]
        for index, (_name, parent, _id) in enumerate(OBJECTS):
            if parent is not None:
                nodes[parent].setdefault("children", []).append(index)
            if ids and index in ids:
                nodes[index]["extras"] = {RecordIds.KEY: ids[index], "mine": 1}
        roots = [index for index, (_n, parent, _i) in enumerate(OBJECTS) if parent is None]
        file = os.path.join(self.dir, name)
        doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": roots}], "nodes": nodes}
        glb_fixtures._write_glb_file(file, doc)
        return file

    @staticmethod
    def read(file):
        """``({name path: id}, records)`` as any glTF reader finds them."""
        gltf = GlbEdit.read(file, records=False).gltf
        parents = MeshConvert._media.node_parents(gltf)
        ids = {}
        for index, node in enumerate(gltf["nodes"]):
            chain = reversed(MeshConvert._media.node_lineage(parents, index))
            ids["|".join(gltf["nodes"][at]["name"] for at in chain)] = node.get("extras", {}).get(RecordIds.KEY, "")
        return ids, SR.glb_held(gltf)

    #: A GLB holds its LOD groups natively (``MSFT_lod``): their record stays behind.
    MEANT = {place: index for place, index in MEANT.items() if place[0] != "lods"}

    def payloads(self):
        return {key: payload for key, payload in payloads().items() if key != "lods"}

    def placed(self):
        return {key: payload for key, payload in placed().items() if key != "lods"}

    def test_every_record_points_by_the_ids_its_nodes_hold(self):
        file = self.build()
        self.assertTrue(MeshConvert.finish_glb(file, records=texts(self.placed())))
        ids, records = self.read(file)
        self.assertPointed(ids, records, self.MEANT)
        for key, payload in self.payloads().items():
            self.assertEqual(SR.by_key(key).without_ids(records[key]), payload, "as a reader by name reads it")

    def test_a_node_whose_extras_are_no_object_keeps_them(self):
        """Legal glTF. Bug (2026-12-27): ``finish_glb`` raised ``TypeError`` over it."""
        for own in ([1, 2], "mine"):
            with self.subTest(own):
                file = self.build()
                doc = json.loads(json.dumps(GlbEdit.read(file, records=False).gltf))
                for node in doc["nodes"]:
                    if node["name"] != "data_export":
                        node["extras"] = own
                glb_fixtures._write_glb_file(file, doc)
                self.assertTrue(MeshConvert.finish_glb(file, records=texts(self.placed())))
                nodes = GlbEdit.read(file, records=False).gltf["nodes"]
                kept = [node["extras"] for node in nodes if node["name"] != "data_export"]
                self.assertEqual(kept, [own] * len(kept))

    def test_what_the_converter_adds_is_none_of_the_scenes_objects(self):
        """The light it holds on a child ``Lamp_light`` is no object of that name left out."""
        file = self.build()
        doc = json.loads(json.dumps(GlbEdit.read(file, records=False).gltf))
        at = MeshConvert._lights.place(doc, 4, {"light": 0}, set())
        self.assertEqual(doc["nodes"][at]["name"], "Lamp_light")
        for alone, names in ((True, ["Lamp_light"]), (False, ["Lamp", "Lamp_light"])):
            with self.subTest(alone=alone):
                self.assertEqual(MeshConvert._media.record_ids(doc).at(RecordSpec.place(names, alone)), [])

    def test_finishing_it_again_changes_nothing_and_a_new_statement_is_a_new_stamp(self):
        file = self.build()
        MeshConvert.finish_glb(file, records=texts(self.placed()))
        first = self.read(file)
        MeshConvert.finish_glb(file)
        self.assertEqual(self.read(file), first)
        MeshConvert.finish_glb(file, records=texts(self.placed()))
        self.assertPointed(*self.read(file), self.MEANT)
        self.assertNotEqual(self.read(file)[0]["data_export"], first[0]["data_export"])

    def test_the_ids_a_scene_held_give_way_to_the_files_own(self):
        """A delivery brought in and exported again: the host writes each property."""
        brought = ids_of(OBJECTS).state(self.placed())
        file = self.build(ids={**brought.ids, 12: "aa.7"})  # one no record points at now
        MeshConvert.finish_glb(file, records=texts(brought.records))
        ids, records = self.read(file)
        self.assertPointed(ids, records, self.MEANT)
        self.assertNotEqual(ids["data_export"], brought.stamp)
        self.assertEqual(GlbEdit.read(file).gltf["nodes"][12]["extras"], {"mine": 1}, "and no other property")

    def test_what_a_host_copied_onto_a_mesh_goes_too(self):
        """Bug (2026-12-29): a host gives the data of a mesh a USD brought in its id too."""
        file = self.build()
        doc = json.loads(json.dumps(GlbEdit.read(file, records=False).gltf))
        doc["meshes"] = [{"primitives": [], "extras": {RecordIds.KEY: "0ld.7", **own}} for own in ({"mine": 1}, {})]
        glb_fixtures._write_glb_file(file, doc)
        for write in (lambda: MeshConvert.finish_glb(file, records=texts(self.placed())), lambda: MeshConvert.finish_glb(file)):
            self.assertTrue(write())
            self.assertEqual([m.get("extras") for m in GlbEdit.read(file).gltf["meshes"]], [{"mine": 1}, None])
            glb_fixtures._write_glb_file(file, doc)  # of a scene with no record

    def test_an_fbx_without_the_records_holds_no_id(self):
        """Bug (2026-12-29): its models had the GLB's, which no record there points by."""
        file = self.build()
        MeshConvert.finish_glb(file, records=texts(self.placed()))
        fbx = MeshConvert.gltf_to_fbx(file, os.path.join(self.dir, "bare.fbx"))
        self.assertEqual(set(TestFbx.ids(fbx).values()), {""})

    def test_a_file_converted_from_another_points_by_ids_of_its_own(self):
        """GLB to FBX and back: the ids ride each file's nodes as user properties, so an
        entry's object is found whatever the conversion made of its name."""
        file = self.build()
        MeshConvert.finish_glb(file, records=texts(self.placed()))
        fbx = MeshConvert.gltf_to_fbx(file, os.path.join(self.dir, "there.fbx"), records=True)
        stamps = [self.read(file)[0]["data_export"], TestFbx.ids(fbx)["data_export"]]
        self.assertPointed(TestFbx.ids(fbx), FbxMedia.records(fbx), self.MEANT)
        if not MeshConvert.resolve_binary(required=False, auto_install=False):
            self.skipTest("FBX2glTF absent: the way back needs the real converter")
        back = MeshConvert.fbx_to_glb(fbx, os.path.join(self.dir, "back.glb"))
        ids, records = self.read(back)
        ids = {at.replace(f"{SR.GLB_CONVERTER_ROOT}|", ""): id for at, id in ids.items()}
        self.assertPointed(ids, records, self.MEANT)
        self.assertEqual(len({*stamps, ids["data_export"]}), 3)
        self.assertNotIn(stamps[1], json.dumps(GlbEdit.read(back).gltf))

    def test_a_file_whose_records_are_dropped_holds_no_id(self):
        file = self.build()
        MeshConvert.finish_glb(file, records=texts(self.placed()))
        MeshConvert.drop_records(file)
        self.assertEqual(set(self.read(file)[0].values()), {""})


@unittest.skipUnless(UsdLayers.available(), "pxr is not importable (pythontk[usd])")
class TestUsd(FileCase):
    """``UsdDelivery.package``: a prim holds its id, a ``Skeleton`` its joints'."""

    def build(self, name="scene.usda", ids=None):
        """A host's layer of :data:`OBJECTS` under one root, its chair's levels in variants,
        each prim holding the property of *ids* a scene gave it."""
        from pxr import Sdf, Usd, UsdGeom, UsdShade

        file = os.path.join(self.dir, name)
        stage = Usd.Stage.CreateNew(file)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/set").GetPrim())
        for index in range(len(OBJECTS)):
            at = "/set/" + "/".join(path(index))
            prim = UsdGeom.Xform.Define(stage, at).GetPrim()
            if ids and index in ids:
                attr = prim.CreateAttribute(f"userProperties:{RecordIds.KEY}", Sdf.ValueTypeNames.String, True)
                attr.Set(ids[index])
        UsdShade.Material.Define(stage, "/set/mtl/Lamp")  # a material of an object's name
        UsdGeom.Mesh.Define(stage, "/set/Floor/Floor").GetPrim().SetCustomDataByKey(UsdObjects.DATA_KEY, True)
        stage.GetRootLayer().Save()
        plan = [{"group": "Chair", "levels": ["Chair_LOD0", "Chair_LOD1"], "variants": ["LOD0", "LOD1"]}]
        self.assertEqual(UsdLayers.author_lod_variants(file, plan), ["/set/Chair"])
        return file

    def package(self, records, **options):
        out = os.path.join(self.dir, "out.usdz")
        UsdDelivery.package(self.file, out, texts(records), **{"places": self.places, **options})
        return out

    @staticmethod
    def ids(file, select=()):
        """``{name path: id}`` of every prim of the stage with *select* its variants, a joint's under its skeleton."""
        from pxr import Usd

        stage = Usd.Stage.Open(file)
        for prim, variant in select:
            stage.GetPrimAtPath(prim).GetVariantSets().SetSelection("LOD", variant)
        found = {}
        for prim in stage.TraverseAll():
            at = str(prim.GetPath())[1:].replace("/", "|")
            at = at[4:] if at.startswith("set|") else at
            found[at] = prim.GetAttribute(f"userProperties:{RecordIds.KEY}").Get() or ""
            table = prim.GetAttribute(f"userProperties:{RecordIds.JOINTS}").Get()
            found.update((f"{at}:{joint}", id) for id, joint in json.loads(table or "{}").items())
        return found

    #: Where each prim's object stands in its scene, as the exporter that wrote it says.
    places = {"/set/" + "/".join(path(index)): RecordSpec.place(path(index)) for index in range(len(OBJECTS))}

    def setUp(self):
        super().setUp()
        self.file = self.build()

    def assertPackaged(self, out):
        ids = self.ids(out)
        ids.update((at, id) for at, id in self.ids(out, [("/set/Chair", "LOD1")]).items() if "LOD1" in at)
        self.assertPointed(ids, UsdDelivery.records(out))
        return ids

    def test_a_scene_whose_records_point_at_nothing_holds_no_id(self):
        """Bug (2026-12-28): what a delivery brought in gave the data node, its file's
        stamp, went with its records into a file that has no id."""
        out = os.path.join(self.dir, "out.usdz")
        UsdDelivery.package(self.file, out, {**texts({"rendering": {}}), RecordIds.KEY: "abc"}, places=self.places)
        self.assertEqual(set(self.ids(out).values()), {""})

    def test_every_record_points_by_the_ids_its_prims_hold(self):
        out = self.package(placed())
        self.assertPackaged(out)
        records = UsdDelivery.records(out)
        for key, payload in payloads().items():
            self.assertEqual(SR.by_key(key).without_ids(records[key]), payload, "as a reader by name reads it")
        with open(self.file, encoding="utf-8") as fh:
            self.assertNotIn(RecordIds.KEY, fh.read(), "the host's own layer is read alone")

    def test_the_ids_stand_in_the_text_beside_the_records(self):
        """Bug (2026-12-29): they stood in the host's layer, a binary one in most packages,
        and a reader of the root layer's text alone (an engine's) found no object."""
        out = self.package(placed())
        with zipfile.ZipFile(out) as held_files:
            root, layer = (held_files.read(name).decode() for name in held_files.namelist()[:2])
        ids = {id for id in self.assertPackaged(out).values() if id}
        self.assertEqual({id for id in ids if f'{RecordIds.KEY} = "{id}"' in root}, ids)
        self.assertNotIn(RecordIds.KEY, layer)

    def test_the_ids_a_scene_held_give_way_to_the_files_own(self):
        brought = ids_of(OBJECTS).state(placed())
        self.file = self.build("again.usda", {**brought.ids, 12: "aa.7"})
        ids = self.assertPackaged(self.package(brought.records))
        self.assertNotEqual(ids["data_export"], brought.stamp)

    def test_a_package_without_its_records_holds_no_id(self):
        brought = ids_of(OBJECTS).state(placed())
        self.file = self.build("again.usda", brought.ids)
        self.assertEqual(set(self.ids(self.package(brought.records, plain=True)).values()), {""})

    def test_the_note_states_the_sizes_the_package_holds(self):
        note = HandoffRecord.block("fbx", payloads())
        out = self.package({**placed(), "handoff": note})
        sizes = {key: len(SR.by_key(key).encode(record)) for key, record in UsdDelivery.records(out).items()}
        self.assertEqual(UsdDelivery.note(out)["records"], sizes)

    def test_a_joint_is_found_in_its_skeletons_table(self):
        from pxr import Gf, Usd, UsdGeom, UsdSkel

        stage = Usd.Stage.Open(self.file)
        for prop in ("PropA", "PropB"):
            UsdGeom.Xform.Define(stage, f"/set/{prop}")
            skeleton = UsdSkel.Skeleton.Define(stage, f"/set/{prop}/{prop}_base")
            skeleton.CreateJointsAttr([f"{prop}_base", f"{prop}_base/tip"])
            skeleton.CreateBindTransformsAttr([Gf.Matrix4d(1.0)] * 2)
            skeleton.CreateRestTransformsAttr([Gf.Matrix4d(1.0)] * 2)
        stage.GetRootLayer().Save()
        rig = {**payloads()["articulation"]["rigs"][0], "grab": []}
        joint = rig["joints"][0]
        rig["joints"] = [
            {**joint, "name": "PropB_base", "name_path": ["|PropB|PropB_base"]},
            {**joint, "name": "tip", "parent": 0, "name_path": ["|PropC|PropB_base|tip"]},
        ]
        lit = {"map": "a.exr", "scaleOffset": [1, 1, 0, 0]}
        records = {
            "articulation": {"version": SR.ARTICULATION.version, "rigs": [rig]},
            "lightmaps": {
                "version": SR.LIGHTMAPS.version,
                "objects": [
                    {"name": "tip", **lit, "hierarchy": ["PropA", "PropA_base", "tip"], "name_path": ["||PropA_base|tip"]}
                ],
            },
        }
        places = {
            "/set/PropB/PropB_base": "|PropB|PropB_base:not the joint",
            "/set/PropB/PropB_base/PropB_base": "|PropB|PropB_base",
            "/set/PropA/PropA_base/PropA_base/tip": "||PropA_base|tip",
        }
        with self.assertLogs("pythontk", level="INFO") as said:
            out = self.package(records, places=places)
        self.assertTrue(any("articulation 'tip'" in line for line in said.output), "no such prop here")
        ids, held_ids = self.ids(out), held(UsdDelivery.records(out))
        self.assertEqual(
            held_ids,
            {
                ("articulation", "rigs", 0, "joints", 0, "name_id"): ids["PropB|PropB_base:PropB_base"],
                ("lightmaps", "objects", 0, "name_id"): ids["PropA|PropA_base:PropA_base/tip"],
            },
        )
        self.assertEqual(len(set(held_ids.values())), 2)

        # And the GLB of it: a joint is a node there, which holds its own id.
        glb = MeshConvert.usd_to_glb(out, os.path.join(self.dir, "joints.glb"))
        ids, records = TestGlb.read(glb)
        self.assertEqual(
            held(records),
            {
                ("articulation", "rigs", 0, "joints", 0, "name_id"): ids["set|PropB|PropB_base"],
                ("lightmaps", "objects", 0, "name_id"): ids["set|PropA|PropA_base|tip"],
            },
        )
        self.assertNotIn(RecordIds.JOINTS, json.dumps(GlbEdit.read(glb).gltf))

    def test_a_prim_is_the_object_its_exporter_says_and_no_other(self):
        """Bug (2026-12-28): each step of a place was respelled by a guess, so ``ns:Lamp``,
        left out, gave its id to the prim ``Lamp``, another object's. A prim the exporter
        does not tell of is nobody's, whatever it is called."""
        track = {"node": "ns:Lamp", "node_path": ["|RoomB|ns:Lamp"]}
        records = {"render_effects": {"version": SR.VISIBILITY.version, "tracks": [track]}}
        for places, held_by in (({"/set/Lamp": "|RoomB|ns:Lamp", "/gone": "|gone"}, {"Lamp", "data_export"}), (None, {""})):
            ids = self.ids(self.package(records, places=places))
            self.assertEqual({at for at, id in ids.items() if id} or {""}, held_by)
        with open(self.file, encoding="utf-8") as fh:
            self.assertNotIn("ns:Lamp", fh.read(), "nothing of a place is written, not even into the host's layer")

    def test_a_table_that_is_none_names_no_joint(self):
        for text in (None, "", "no table", "[1]", '{"a.1": 1}'):
            self.assertEqual(RecordIds.joints(text), {}, text)

    def test_the_glb_of_a_package_points_by_ids_of_its_own(self):
        out = self.package(placed())
        glb = MeshConvert.usd_to_glb(out, os.path.join(self.dir, "out.glb"))
        ids, records = TestGlb.read(glb)
        ids = {at.replace("set|", "", 1): id for at, id in ids.items()}
        self.assertPointed(ids, records, TestGlb.MEANT)
        self.assertNotEqual(ids["data_export"], self.ids(out)["data_export"])


if __name__ == "__main__":
    unittest.main()

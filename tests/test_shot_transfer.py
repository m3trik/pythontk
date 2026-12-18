# !/usr/bin/python
# coding=utf-8
"""Tests for the shot transfer codec (``core_utils/engines/shots/shot_transfer.py``).

Pure: every scene contact is a callable the test hands in, standing in for the
two DCC adapters.  The Maya stand-in keys ledger claims by animCurve name and
spells long DAG paths to leaves; the Blender stand-in keys them by
``object|data_path|index``.
"""

import os
import sys
import unittest
from copy import deepcopy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pythontk as ptk
from pythontk.core_utils.engines.shots.shot_ledger import ShotEditLedger
from pythontk.core_utils.engines.shots.shot_model import ShotBlock, ShotStore
from pythontk.core_utils.engines.shots.shot_transfer import ShotTransfer


# ---------------------------------------------------------------- stand-ins
_MAYA_CURVES = {
    "pCube1_translateX": ("|grp|pCube1", "translateX"),
    "pCube1_rotateY": ("|grp|pCube1", "rotateY"),
    "orphan_curve": None,  # nothing downstream: the claim cannot travel
    "pSphere1_translateZ": ("|pSphere1", "translateZ"),
}
_BLENDER_LABELS = {
    "translateX": ("location", 0),
    "translateZ": ("location", 2),
    "rotateY": ("rotation_euler", 1),
}


def _leaf(name):
    return str(name).split("|")[-1]


def _maya_curve_ref(curve):
    return _MAYA_CURVES.get(curve)


def _blender_curve_key(obj, label):
    path = _BLENDER_LABELS.get(label)
    return f"{obj}|{path[0]}|{path[1]}" if path else None


def _store_state():
    """A store with every kind of state the transfer must carry."""
    store = ShotStore()
    store.define_shot("Intro", 0.0, 48.0, objects=["|grp|pCube1", "|pSphere1"])
    store.define_shot("Walk", 60.0, 120.0, objects=["|grp|pCube1"])
    store.shots[0].description = "opening"
    store.shots[0].metadata = {
        "csv_objects": ["pCube1", {"name": "pSphere1", "role": "prop"}],
        "object_status": {"|grp|pCube1": "valid"},
    }
    store.shots[1].locked = True
    store.hidden_objects = {"|pSphere1", "|grp|pCube1"}
    store.pinned_objects = {"|missing_thing"}
    store.markers = [{"time": 12.0, "note": "beat", "color": "#ff0000"}]
    store.gap = 6.0
    store.detection_threshold = 3.0
    store.snap_whole_frames = True
    store.lock_gap(0, 1)  # ids are assigned from 0
    store.scene_fps = 24.0
    led = store.edit_ledger
    led.record_key("pCube1_translateX", 48.0, 0, "end")
    led.record_key("pCube1_translateX", 60.0, 1, "start")
    led.record_step("pCube1_rotateY", 48.0, "linear", "linear")
    led.record_key("orphan_curve", 48.0, 0, "end")
    led.record_key("pSphere1_translateZ", 48.0, 0, "end")
    return store.to_dict()


class TestEncode(unittest.TestCase):
    def test_public_name(self):
        self.assertIs(ptk.ShotTransfer, ShotTransfer)

    def test_nothing_to_say_is_none(self):
        self.assertIsNone(ShotTransfer.encode(ShotStore().to_dict()))
        self.assertIsNone(ShotTransfer.encode({}))

    def test_names_are_spelled_and_ledger_regrouped(self):
        section = ShotTransfer.encode(
            _store_state(), spell=_leaf, curve_ref=_maya_curve_ref
        )
        self.assertEqual(section["version"], ShotTransfer.VERSION)
        store = section["store"]
        self.assertEqual(store["shots"][0]["objects"], ["pCube1", "pSphere1"])
        self.assertEqual(store["shots"][0]["description"], "opening")
        self.assertTrue(store["shots"][1]["locked"])
        self.assertEqual(store["hidden_objects"], ["pCube1", "pSphere1"])
        self.assertEqual(store["pinned_objects"], ["missing_thing"])
        self.assertEqual(store["locked_gaps"], [[0, 1]])
        self.assertEqual(store["scene_fps"], 24.0)
        self.assertNotIn("edit_ledger", store)
        meta = store["shots"][0]["metadata"]
        self.assertEqual(meta["csv_objects"][0], "pCube1")
        self.assertEqual(meta["csv_objects"][1]["name"], "pSphere1")
        self.assertEqual(meta["object_status"], {"pCube1": "valid"})
        ledger = section["ledger"]
        self.assertEqual(
            ledger["keys"]["pCube1"]["translateX"],
            [[48.0, 0, "end"], [60.0, 1, "start"]],
        )
        self.assertEqual(
            ledger["steps"]["pCube1"]["rotateY"], [[48.0, "linear", "linear"]]
        )
        self.assertEqual(ledger["keys"]["pSphere1"]["translateZ"], [[48.0, 0, "end"]])
        # The orphan curve resolves to nothing, so its claim stays behind.
        for by_object in ledger.values():
            for by_label in by_object.values():
                self.assertNotIn("orphan_curve", by_label)

    def test_objects_scope_filters_members_and_claims_but_keeps_shots(self):
        section = ShotTransfer.encode(
            _store_state(),
            spell=_leaf,
            curve_ref=_maya_curve_ref,
            objects=["pCube1"],  # short form: scoping compares through spell
        )
        store = section["store"]
        self.assertEqual([s["name"] for s in store["shots"]], ["Intro", "Walk"])
        self.assertEqual(store["shots"][0]["objects"], ["pCube1"])
        self.assertEqual(store["hidden_objects"], ["pCube1"])
        self.assertEqual(store["pinned_objects"], [])
        self.assertNotIn("pSphere1", section["ledger"]["keys"])

    def test_no_curve_ref_means_no_ledger(self):
        section = ShotTransfer.encode(_store_state(), spell=_leaf)
        self.assertEqual(section["ledger"], {"steps": {}, "keys": {}, "authored": {}})

    def test_a_step_claims_halves_stay_home(self):
        """Ledger format 2's halves are the sending DCC's own numbers (a Maya
        angle, a Blender handle): the claim crosses as format 1."""
        state = _store_state()
        led = ShotStore.from_dict(state).edit_ledger
        led.release_step("pCube1_rotateY", 48.0)
        led.record_step(
            "pCube1_rotateY",
            48.0,
            "auto",
            "fixed",
            2.0,
            in_half=[5, 1],
            out_half=[7, 1],
        )
        state["edit_ledger"] = led.to_dict()
        section = ShotTransfer.encode(state, spell=_leaf, curve_ref=_maya_curve_ref)
        self.assertEqual(
            section["ledger"]["steps"]["pCube1"]["rotateY"],
            [[48.0, "auto", "fixed", 2.0]],
        )

    def test_a_curve_several_objects_share_crosses_for_each(self):
        """A Blender linked duplicate's curve is one ledger key that two
        objects play (curve identity, ledger format 2): ``curve_ref`` names
        both, and the carrier -- one curve per object -- gets the claims on
        each.  Before, a ref was one pair, and the sharer was left out."""
        refs = dict(_MAYA_CURVES)
        refs["pCube1_translateX"] = [
            ("|grp|pCube1", "translateX"),
            ("|pSphere1", "translateX"),
        ]
        section = ShotTransfer.encode(
            _store_state(), spell=_leaf, curve_ref=refs.get, objects=["|pSphere1"]
        )
        self.assertEqual(
            section["ledger"]["keys"]["pSphere1"]["translateX"],
            [[48.0, 0, "end"], [60.0, 1, "start"]],
        )
        self.assertNotIn("pCube1", section["ledger"]["keys"])

    def test_a_ref_naming_no_object_leaves_its_claims_behind(self):
        """A ``(None, label)`` answer -- one pair, its object unnamed -- is a
        curve the far side cannot find, as a ``None`` answer is.  Read as a
        list of pairs, it raised a TypeError and no section was written."""
        refs = dict(_MAYA_CURVES)
        refs["pCube1_translateX"] = (None, "translateX")
        refs["pCube1_rotateY"] = ("", "rotateY")
        section = ShotTransfer.encode(_store_state(), spell=_leaf, curve_ref=refs.get)
        self.assertNotIn("translateX", section["ledger"]["keys"].get("pCube1", {}))
        self.assertNotIn("pCube1", section["ledger"]["steps"])
        self.assertEqual(
            section["ledger"]["keys"]["pSphere1"]["translateZ"], [[48.0, 0, "end"]]
        )

    def test_the_scenes_member_ids_stay_home(self):
        """``member_ids`` are the sending scene's node ids (Maya UUIDs), keyed
        by its own spelling of every member, whatever *objects* scopes: like a
        step claim's halves, they mean nothing on the far side."""
        state = _store_state()
        state["member_ids"] = {"|grp|pCube1": "u1", "|pSphere1": "u2"}
        section = ShotTransfer.encode(
            state, spell=_leaf, curve_ref=_maya_curve_ref, objects=["pCube1"]
        )
        self.assertNotIn("member_ids", section["store"])

    def test_encode_does_not_mutate_the_state(self):
        state = _store_state()
        before = ShotStore.from_dict(state).to_dict()
        ShotTransfer.encode(state, spell=_leaf, curve_ref=_maya_curve_ref, objects=[])
        self.assertEqual(state, before)


class TestDecode(unittest.TestCase):
    def setUp(self):
        self.section = ShotTransfer.encode(
            _store_state(), spell=_leaf, curve_ref=_maya_curve_ref
        )

    def test_round_trip_is_the_same_store(self):
        decoded = ShotTransfer.decode(
            self.section,
            resolve=lambda leaf: {"pCube1": "|grp|pCube1", "pSphere1": "|pSphere1"}.get(
                leaf
            ),
            curve_key=lambda node, label: next(
                (c for c, ref in _MAYA_CURVES.items() if ref == (node, label)), None
            ),
            scene_fps=24.0,
        )
        original = _store_state()
        store = ShotStore.from_dict(decoded)
        self.assertEqual(
            [(s.shot_id, s.name, s.start, s.end, s.objects) for s in store.shots],
            [
                (0, "Intro", 0.0, 48.0, ["|grp|pCube1", "|pSphere1"]),
                (1, "Walk", 60.0, 120.0, ["|grp|pCube1"]),
            ],
        )
        self.assertEqual(store.hidden_objects, {"|grp|pCube1", "|pSphere1"})
        # An unresolvable pinned name is kept as spelled: pinning tracks the missing.
        self.assertEqual(store.pinned_objects, {"missing_thing"})
        self.assertEqual(store.locked_gaps, {(0, 1)})
        self.assertEqual(store.gap, 6.0)
        self.assertEqual(store.detection_threshold, 3.0)
        self.assertEqual(store.markers, original["markers"])
        led = store.edit_ledger
        self.assertEqual(led.key_times("pCube1_translateX"), [48.0, 60.0])
        self.assertEqual(led.step_times("pCube1_rotateY"), [48.0])
        self.assertEqual(led.key_times("pSphere1_translateZ"), [48.0])
        self.assertEqual(led.key_times("orphan_curve"), [])

    def test_objects_sharing_a_curve_here_land_its_claims_once(self):
        """Two arrivals whose curves are one here (a Blender linked
        duplicate, a Maya ``duplicate -ic``) both bring the claims: once on
        the curve, not doubled."""
        section = ShotTransfer.encode(
            _store_state(), spell=_leaf, curve_ref=_maya_curve_ref
        )
        section["ledger"]["keys"]["pSphere1"]["translateX"] = [
            [48.0, 0, "end"],
            [60.0, 1, "start"],
        ]
        decoded = ShotTransfer.decode(
            section,
            resolve=lambda leaf: leaf if leaf in ("pCube1", "pSphere1") else None,
            curve_key=lambda node, label: (
                "shared|location|0" if label == "translateX" else None
            ),
            scene_fps=24.0,
        )
        self.assertEqual(
            decoded["edit_ledger"]["keys"]["shared|location|0"],
            [[48.0, 0, "end"], [60.0, 1, "start"]],
        )

    def test_blender_side_keys_and_frame_offset(self):
        decoded = ShotTransfer.decode(
            self.section,
            resolve=lambda leaf: leaf if leaf in ("pCube1", "pSphere1") else None,
            curve_key=_blender_curve_key,
            scene_fps=24.0,
            frame_offset=1.0,
        )
        self.assertEqual(
            [(s["start"], s["end"]) for s in decoded["shots"]],
            [(1.0, 49.0), (61.0, 121.0)],
        )
        self.assertEqual(decoded["markers"][0]["time"], 13.0)
        self.assertEqual(
            decoded["edit_ledger"]["keys"]["pCube1|location|0"],
            [[49.0, 0, "end"], [61.0, 1, "start"]],
        )
        self.assertEqual(
            decoded["edit_ledger"]["steps"]["pCube1|rotation_euler|1"],
            [[49.0, "linear", "linear"]],
        )
        self.assertEqual(decoded["hidden_objects"], ["pCube1", "pSphere1"])

    def test_fps_rescale_matches_the_store_rule(self):
        decoded = ShotTransfer.decode(
            self.section,
            curve_key=_blender_curve_key,
            scene_fps=30.0,
        )
        self.assertEqual(
            [(s["start"], s["end"]) for s in decoded["shots"]],
            [(0.0, 60.0), (75.0, 150.0)],
        )
        self.assertEqual(decoded["gap"], 7.5)
        self.assertEqual(decoded["markers"][0]["time"], 15.0)
        self.assertEqual(decoded["scene_fps"], 30.0)
        self.assertEqual(
            [r[0] for r in decoded["edit_ledger"]["keys"]["pCube1|location|0"]],
            [60.0, 75.0],
        )
        # A store rebuilt from it does NOT rescale again on load.
        store = ShotStore.from_dict(decoded)
        self.assertEqual(store.scene_fps, 30.0)

    def test_sub_frame_bounds_survive_without_snap(self):
        section = ShotTransfer.encode(_store_state(), spell=_leaf)
        section["store"]["snap_whole_frames"] = False
        decoded = ShotTransfer.decode(section, scene_fps=30.0)
        self.assertEqual(decoded["shots"][1]["start"], 75.0)
        section["store"]["shots"][0]["end"] = 47.0
        decoded = ShotTransfer.decode(section, scene_fps=30.0)
        self.assertEqual(decoded["shots"][0]["end"], 58.75)

    def test_a_claim_without_its_key_is_dropped(self):
        decoded = ShotTransfer.decode(
            self.section,
            curve_key=_blender_curve_key,
            key_exists=lambda key, t: t != 60.0,  # the reducer removed frame 60
            scene_fps=24.0,
        )
        self.assertEqual(
            decoded["edit_ledger"]["keys"]["pCube1|location|0"], [[48.0, 0, "end"]]
        )

    def test_unresolvable_object_drops_its_claims_and_membership(self):
        decoded = ShotTransfer.decode(
            self.section,
            resolve=lambda leaf: leaf if leaf == "pCube1" else None,
            curve_key=_blender_curve_key,
        )
        self.assertEqual(decoded["shots"][0]["objects"], ["pCube1"])
        self.assertNotIn("pSphere1|location|2", decoded["edit_ledger"].get("keys", {}))

    def test_a_converted_root_swaps_its_up_axis_channels(self):
        # pSphere1 is a root the importer put through the Y-up / Z-up crossing:
        # its translateZ claim must look for the receiving Y channel.
        seen = []

        def curve_key(node, label):
            seen.append((node, label))
            return f"{node}|{label}"

        ShotTransfer.decode(
            self.section,
            curve_key=curve_key,
            converted=lambda node: node == "pSphere1",
        )
        self.assertIn(("pSphere1", "translateY"), seen)
        self.assertNotIn(("pSphere1", "translateZ"), seen)
        # A child keeps its parent-space channels.
        self.assertIn(("pCube1", "rotateY"), seen)
        self.assertEqual(ShotTransfer.swap_up_axis("scaleY"), "scaleZ")
        self.assertEqual(ShotTransfer.swap_up_axis("translateX"), "translateX")
        self.assertEqual(ShotTransfer.swap_up_axis("visibility"), "visibility")

    def test_no_curve_key_means_no_ledger(self):
        decoded = ShotTransfer.decode(self.section)
        self.assertEqual(decoded["edit_ledger"], {})
        self.assertFalse(ShotStore.from_dict(decoded).edit_ledger)

    def test_newer_schema_is_refused(self):
        with self.assertRaises(ValueError):
            ShotTransfer.decode({"version": ShotTransfer.VERSION + 1, "store": {}})

    def test_decoded_ledger_is_canonical(self):
        section = ShotTransfer.encode(
            _store_state(), spell=_leaf, curve_ref=_maya_curve_ref
        )
        # Records arriving out of order and as a bare time list still load.
        section["ledger"]["keys"]["pCube1"]["translateX"] = [[60.0, 1, "start"], 48.0]
        decoded = ShotTransfer.decode(section, curve_key=_blender_curve_key)
        led = ShotEditLedger.from_dict(decoded["edit_ledger"])
        self.assertEqual(led.key_times("pCube1|location|0"), [48.0, 60.0])


class TestStandIns(unittest.TestCase):
    """A member the far side holds only inside another node (a joint: a bone of an armature
    there) is listed by that node, and is a member by its own name again back home."""

    JOINTS = {"hip": "Rig", "knee": "Rig", "toe": "Foot"}
    HERE = ("prop", "Rig", "Foot")

    def _sent(self, *objects):
        store = ShotStore()
        store.define_shot("Intro", 0.0, 48.0, objects=list(objects))
        store.shots[0].metadata = {"note": "kept"}
        return ShotTransfer.encode(store.to_dict())

    def _there(self, section):
        return ShotTransfer.decode(
            section, resolve=lambda name: name if name in self.HERE else None, stand_in=self.JOINTS.get
        )

    def test_the_node_that_holds_a_member_stands_in_for_it(self):
        there = self._there(self._sent("prop", "hip", "knee", "toe", "a_constraint"))
        shot = there["shots"][0]
        self.assertEqual(sorted(shot["objects"]), ["Foot", "Rig", "prop"])
        self.assertEqual(
            shot["metadata"][ShotStore.STANDS_FOR], {"Rig": ["hip", "knee"], "Foot": ["toe"], "": ["a_constraint"]}
        )

    def test_the_members_come_home_as_they_were(self):
        sent = self._sent("prop", "hip", "knee", "toe", "a_constraint")
        store = ShotStore.from_dict(self._there(sent))
        back = ShotTransfer.encode(store.to_dict())
        self.assertEqual(sorted(back["store"]["shots"][0]["objects"]), sorted(sent["store"]["shots"][0]["objects"]))
        self.assertEqual(back["store"]["shots"][0]["metadata"], {"note": "kept"})

    def test_one_listed_itself_too_stays_a_member(self):
        store = ShotStore.from_dict(self._there(self._sent("Rig", "hip")))
        self.assertEqual(store.shots[0].objects, ["Rig"])
        self.assertEqual(ShotTransfer.encode(store.to_dict())["store"]["shots"][0]["objects"], ["Rig", "hip"])

    def test_one_taken_out_there_takes_its_members_with_it(self):
        store = ShotStore.from_dict(self._there(self._sent("prop", "hip", "toe")))
        store.update_shot(store.shots[0].shot_id, objects=["prop", "Foot"])
        self.assertEqual(
            sorted(ShotTransfer.encode(store.to_dict())["store"]["shots"][0]["objects"]), ["prop", "toe"]
        )

    def test_one_renamed_there_stands_for_the_same_members(self):
        store = ShotStore.from_dict(self._there(self._sent("prop", "hip", "toe")))
        store.rename_members({"Rig": "Hero", "Foot": "Hero"})
        self.assertEqual(store.shots[0].objects, ["Hero", "prop"])
        self.assertEqual(
            sorted(ShotTransfer.encode(store.to_dict())["store"]["shots"][0]["objects"]), ["hip", "prop", "toe"]
        )

    def test_a_scoped_send_leaves_out_what_stays(self):
        store = ShotStore.from_dict(self._there(self._sent("prop", "hip", "toe")))
        back = ShotTransfer.encode(store.to_dict(), objects=["Rig"])
        self.assertEqual(back["store"]["shots"][0]["objects"], ["hip"])

    def test_it_is_asked_only_where_the_far_side_gives_one(self):
        shot = ShotTransfer.decode(self._sent("prop", "hip"), resolve=lambda n: n if n == "prop" else None)["shots"][0]
        self.assertEqual((shot["objects"], shot["metadata"]), (["prop"], {"note": "kept"}))


class TestChannelsAndAudio(unittest.TestCase):
    CHANNELS = {
        "|grp|pCube1": {
            "opacity": {
                "value": 1.0,
                "keys": [[24.0, 1.0, "linear"], [48.0, 0.0, "step"]],
            },
            "highlightColorR": {"value": 0.5, "keys": []},
        },
        "|pSphere1": {"opacity": {"value": 0.0, "keys": [[12.0, 0.0, "smooth"]]}},
    }
    AUDIO = [
        {
            "name": "footstep",
            "file": "C:/a.wav",
            "start": 24.0,
            "end": 60.0,
            "offset": 8.0,
        }
    ]

    def test_encode_spells_and_scopes_channels_and_carries_audio(self):
        section = ShotTransfer.encode(
            _store_state(),
            spell=_leaf,
            channels=self.CHANNELS,
            audio=self.AUDIO,
            objects=["pCube1"],
        )
        self.assertEqual(section["version"], 2)
        self.assertEqual(list(section["channels"]), ["pCube1"])
        self.assertEqual(
            section["channels"]["pCube1"]["opacity"]["keys"],
            [[24.0, 1.0, "linear"], [48.0, 0.0, "step"]],
        )
        self.assertEqual(section["audio"], self.AUDIO)

    def test_channels_or_audio_alone_make_a_section(self):
        self.assertIsNotNone(
            ShotTransfer.encode(ShotStore().to_dict(), channels=self.CHANNELS)
        )
        self.assertIsNotNone(ShotTransfer.encode({}, audio=self.AUDIO))
        self.assertNotIn("channels", ShotTransfer.encode(_store_state()))

    def test_decode_lands_channels_before_claims_and_retimes_everything(self):
        section = ShotTransfer.encode(
            _store_state(), spell=_leaf, channels=self.CHANNELS, audio=self.AUDIO
        )
        # A claim on the opacity channel the transfer itself is about to create.
        section["ledger"]["keys"]["pCube1"] = {"opacity": [[48.0, 0, "end"]]}
        landed = {}
        clips = []

        def write_channels(node, records):
            landed[node] = records

        ShotTransfer.decode(
            section,
            curve_key=lambda node, label: f"{node}|{label}",
            key_exists=lambda key, t: any(
                k[0] == t
                for k in landed.get(key.split("|")[0], {})
                .get(key.split("|")[1], {})
                .get("keys", [])
            ),
            write_channels=write_channels,
            write_audio=clips.extend,
            scene_fps=30.0,  # the section was authored at 24: x1.25
            frame_offset=1.0,
        )
        self.assertEqual(
            landed["pCube1"]["opacity"]["keys"],
            [[31.0, 1.0, "linear"], [61.0, 0.0, "step"]],
        )
        self.assertEqual(
            landed["pCube1"]["highlightColorR"], {"value": 0.5, "keys": []}
        )
        self.assertEqual(landed["pSphere1"]["opacity"]["keys"], [[16.0, 0.0, "smooth"]])
        self.assertEqual(
            clips,
            [
                {
                    "name": "footstep",
                    "file": "C:/a.wav",
                    "start": 31.0,
                    "end": 76.0,
                    "offset": 10.0,
                }
            ],
        )
        # The claim found its key only because the channel landed first.
        decoded = ShotTransfer.decode(
            section,
            curve_key=lambda node, label: f"{node}|{label}",
            key_exists=lambda key, t: t == 61.0,
            write_channels=lambda node, records: None,
            scene_fps=30.0,
            frame_offset=1.0,
        )
        self.assertEqual(
            decoded["edit_ledger"]["keys"]["pCube1|opacity"], [[61.0, 0, "end"]]
        )

    def test_land_channels_lands_them_alone_on_the_receiving_clock(self):
        section = ShotTransfer.encode(
            _store_state(), spell=_leaf, channels=self.CHANNELS, audio=self.AUDIO
        )
        landed = {}
        count = ShotTransfer.land_channels(
            section,
            write_channels=landed.__setitem__,
            resolve=lambda name: None if name == "pSphere1" else name,
            scene_fps=30.0,  # the section was authored at 24: x1.25
            frame_offset=1.0,
        )
        self.assertEqual(count, 1, "an object that does not resolve is skipped")
        self.assertEqual(
            landed["pCube1"]["opacity"]["keys"],
            [[31.0, 1.0, "linear"], [61.0, 0.0, "step"]],
        )
        self.assertEqual(ShotTransfer.land_channels({}, write_channels=print), 0)

    def test_a_v1_section_still_decodes(self):
        section = ShotTransfer.encode(_store_state(), spell=_leaf)
        section["version"] = 1
        called = []
        decoded = ShotTransfer.decode(
            section,
            write_channels=lambda *a: called.append(a),
            write_audio=called.append,
        )
        self.assertEqual([s["name"] for s in decoded["shots"]], ["Intro", "Walk"])
        self.assertEqual(called, [])

    def test_merge_keeps_the_scene_store_for_a_content_only_section(self):
        existing = _store_state()
        incoming = ShotTransfer.decode(
            ShotTransfer.encode(ShotStore().to_dict(), channels=self.CHANNELS)
        )
        self.assertEqual(ShotTransfer.merge(existing, incoming), existing)
        self.assertEqual(ShotTransfer.merge(None, incoming), incoming)


class TestMerge(unittest.TestCase):
    def test_a_scene_without_shots_adopts_the_incoming_store(self):
        incoming = _store_state()
        existing = ShotStore().to_dict()
        existing["gap"] = 99.0
        merged = ShotTransfer.merge(existing, incoming)
        self.assertEqual(merged, incoming)
        self.assertEqual(ShotTransfer.merge(None, incoming), incoming)

    def test_a_scene_with_shots_appends_under_fresh_ids(self):
        existing = ShotStore()
        existing.define_shot("Existing", 0.0, 30.0, objects=["a"])
        existing.shots[0].shot_id = 5
        existing.gap = 2.0
        existing.edit_ledger.record_key("a_tx", 30.0, 5, "end")
        incoming = _store_state()
        merged = ShotTransfer.merge(existing.to_dict(), incoming)
        store = ShotStore.from_dict(merged)
        self.assertEqual(
            [(s.shot_id, s.name) for s in store.sorted_shots()],
            [(5, "Existing"), (6, "Intro"), (7, "Walk")],
        )
        self.assertEqual(store.gap, 2.0)  # the scene's own settings stand
        self.assertIn((6, 7), store.locked_gaps)
        self.assertEqual(store.hidden_objects, {"|pSphere1", "|grp|pCube1"})
        self.assertEqual(store.markers, incoming["markers"])
        led = store.edit_ledger
        self.assertEqual(led.key_times("a_tx"), [30.0])
        # A claim's owner follows the shot it was remapped to.
        owners = {rec[0]: rec[1] for rec in led.to_dict()["keys"]["pCube1_translateX"]}
        self.assertEqual(owners, {48.0: 6, 60.0: 7})
        self.assertEqual(led.step_times("pCube1_rotateY"), [48.0])

    def test_an_incoming_name_the_scene_already_has_is_numbered(self):
        """Each store is unique on its own; merged, ``Intro`` and ``intro``
        would be one clip (an engine joins ignoring case) -- so the arrival is
        numbered, as the scene's own tools would have had it named."""
        existing = ShotStore()
        existing.define_shot("intro", 0.0, 30.0)
        merged = ShotTransfer.merge(existing.to_dict(), _store_state())
        store = ShotStore.from_dict(merged)
        names = [s.name for s in store.sorted_shots()]
        self.assertEqual(names, ["intro", "Intro_2", "Walk"])
        for shot in store.shots:
            self.assertIsNone(store.name_error(shot.name, shot.shot_id), shot.name)

    def test_a_shot_the_scene_already_has_arrives_as_itself(self):
        """A store that went out and came home unchanged changes nothing: each
        shot that arrives as one of the scene's own (all but its id) is that
        shot, and its markers, gaps and claims are the ones already here. A
        Maya scene sent to Blender and back gained a second ``props`` shot
        (2026-12-15). One changed there still arrives beside it, numbered."""
        existing = _store_state()
        id_map = {}
        self.assertEqual(ShotTransfer.merge(existing, deepcopy(existing), id_map=id_map), existing)
        self.assertEqual(id_map, {int(s["shot_id"]): int(s["shot_id"]) for s in existing["shots"]})
        # Its members by their short names, where the scene's hold paths: the
        # same nodes.
        spelled = deepcopy(existing)
        for shot in spelled["shots"]:
            shot["objects"] = [str(o).rsplit("|", 1)[-1] for o in shot.get("objects") or []]
        self.assertNotEqual(spelled["shots"], existing["shots"])
        self.assertEqual(ShotTransfer.merge(existing, spelled), existing)
        changed = deepcopy(existing)
        changed["shots"][0]["end"] = float(changed["shots"][0]["end"]) + 5
        names = [s["name"] for s in ShotTransfer.merge(existing, changed)["shots"]]
        self.assertEqual(len(names), len(existing["shots"]) + 1, names)

    def test_an_incoming_legacy_name_that_clashes_is_numbered_legal(self):
        """A store from before names were validated can bring ``"Shot 1"``,
        which exports as the scene's ``Shot_1`` does: numbered, it must become
        a name the store accepts (``Shot_1_2``), never ``"Shot 1_2"``.  A
        blank one clashes with nothing and arrives blank, as a store adopted
        whole keeps it (its export names it ``shot`` either way)."""
        existing = ShotStore()
        existing.define_shot("Shot_1", 0.0, 30.0)
        incoming = ShotStore([ShotBlock(0, "Shot 1", 40, 50), ShotBlock(1, "", 60, 70)])
        merged = ShotTransfer.merge(existing.to_dict(), incoming.to_dict())
        store = ShotStore.from_dict(merged)
        self.assertEqual(
            [s.name for s in store.sorted_shots()], ["Shot_1", "Shot_1_2", ""]
        )
        numbered = store.sorted_shots()[1]
        self.assertIsNone(store.name_error(numbered.name, numbered.shot_id))

    def test_an_incoming_name_that_clashes_with_nothing_keeps_its_spelling(self):
        """A legacy name the rule refuses is still the shot's name: the store
        keeps it and the sequencer marks it.  A merge renames only to resolve
        a clash, so a scene with shots of its own receives such a name as a
        scene without any does -- as it was saved."""
        existing = ShotStore()
        existing.define_shot("Host", 0.0, 30.0)
        incoming = ShotStore(
            [ShotBlock(0, "Take 2.1", 40, 50), ShotBlock(1, "Act 3.4-5", 60, 70)]
        )
        merged = ShotTransfer.merge(existing.to_dict(), incoming.to_dict())
        names = [s.name for s in ShotStore.from_dict(merged).sorted_shots()]
        self.assertEqual(names, ["Host", "Take 2.1", "Act 3.4-5"])
        adopted = ShotTransfer.merge(None, incoming.to_dict())
        self.assertEqual(names[1:], [s["name"] for s in adopted["shots"]])

    def test_a_merge_puts_the_incoming_times_on_the_scene_clock(self):
        """A 30 fps module merged into a 24 fps scene with shots: the DCC lands
        the module's keys at the same seconds, so its shots, markers and
        ledger claims land there too (the key stash's merge rescales its clips
        the same way).  The scene's own shots, gap and clock stand."""
        existing = ShotStore()
        existing.scene_fps = 24.0
        existing.gap = 2.0
        existing.define_shot("Host", 0.0, 30.0)
        incoming = ShotStore()
        incoming.scene_fps = 30.0
        incoming.define_shot("Late", 300.0, 600.0)
        incoming.markers = [{"time": 450.0, "note": "beat"}]
        incoming.edit_ledger.record_key("a_tx", 600.0, incoming.shots[0].shot_id, "end")
        merged = ShotTransfer.merge(existing.to_dict(), incoming.to_dict())
        store = ShotStore.from_dict(merged)
        self.assertEqual(store.scene_fps, 24.0)
        self.assertEqual(store.gap, 2.0)
        self.assertEqual(
            [(s.name, s.start, s.end) for s in store.sorted_shots()],
            [("Host", 0.0, 30.0), ("Late", 240.0, 480.0)],
        )
        self.assertEqual(store.markers, [{"time": 360.0, "note": "beat"}])
        self.assertEqual(store.edit_ledger.key_times("a_tx"), [480.0])

    def test_the_rescale_snaps_by_the_receiving_scene_not_the_module(self):
        """The merge keeps the scene's settings, so its snap policy decides
        whether a rescaled bound may sit between frames -- a module saved
        without snapping must not land fractional bounds in a scene that
        guarantees whole frames."""
        existing = ShotStore()
        existing.scene_fps = 24.0
        existing.define_shot("Host", 0.0, 30.0)
        incoming = ShotStore()
        incoming.scene_fps = 30.0
        incoming.snap_whole_frames = False
        incoming.define_shot("Late", 301.0, 330.0)
        merged = ShotTransfer.merge(existing.to_dict(), incoming.to_dict())
        store = ShotStore.from_dict(merged)
        self.assertTrue(store.snap_whole_frames)
        late = next(s for s in store.sorted_shots() if s.name == "Late")
        self.assertEqual((late.start, late.end), (241.0, 264.0))

    def test_a_clock_change_scales_the_takes_with_their_shot(self):
        """Bug: a frame-rate change across a transfer scaled a shot's bounds
        but not its takes' spans (counted from its start), so a take's tail
        lay in no clip (a 30 fps take of frames 20-30 in a 30-frame shot
        landed at 20-30 of a 24-frame shot).
        Fixed: 2026-11-26 -- each edge scaled and snapped as the bounds are
        (``ShotStore.rescale_to_fps``'s rule)."""
        existing = ShotStore()
        existing.scene_fps = 24.0
        existing.define_shot("Host", 0.0, 30.0)
        incoming = ShotStore()
        incoming.scene_fps = 30.0
        late = incoming.define_shot("A01", 301.0, 331.0)
        incoming.set_takes(late.shot_id, [("A01_open", 301.0, 321.0), ("A01_close", 321.0, 331.0), ("A01_all", None, None)])
        store = ShotStore.from_dict(ShotTransfer.merge(existing.to_dict(), incoming.to_dict()))
        shot = store.shot_by_name("A01")
        self.assertEqual((shot.start, shot.end), (241.0, 265.0))
        self.assertEqual(
            ShotStore.takes_of(shot),
            [("A01_open", 241.0, 257.0), ("A01_all", 241.0, 265.0), ("A01_close", 257.0, 265.0)],
            "on whole frames, ending with the shot",
        )

    def test_a_merged_shot_named_as_another_shots_take_is_numbered(self):
        """Bug: the merge numbered an incoming shot only against the scene's
        shot names, so one named as a scene shot's take arrived as a second
        clip of that name.
        Fixed: 2026-11-26 -- take names are clips too (as ``ShotStore.unique_name``)."""
        existing = ShotStore()
        host = existing.define_shot("A01", 0.0, 30.0)
        existing.set_takes(host.shot_id, [("A01_open", 0.0, 10.0)])
        incoming = ShotStore()
        incoming.define_shot("a01_open", 40.0, 50.0)
        store = ShotStore.from_dict(ShotTransfer.merge(existing.to_dict(), incoming.to_dict()))
        self.assertEqual([s.name for s in store.sorted_shots()], ["A01", "a01_open_2"])

    def test_merge_record_notes_a_rescale_and_only_a_real_rename(self):
        """The report says what the merge changed and why: a clash's
        numbering and a clock change -- never a rename that did not happen."""
        existing = ShotStore()
        existing.scene_fps = 24.0
        existing.define_shot("Shot_1", 0.0, 30.0)
        incoming = ShotStore(
            [ShotBlock(0, "Shot 1", 300, 330), ShotBlock(1, "Take 2.1", 400, 430)]
        )
        incoming.scene_fps = 30.0
        ctx = ptk.TransferContext()
        ShotTransfer.merge_record(existing.to_dict(), incoming.to_dict(), ctx)
        self.assertEqual(len(ctx.notes), 2, ctx.notes)
        renamed, rescaled = ctx.notes
        self.assertIn("'Shot 1' arrives as 'Shot_1_2'", renamed)
        self.assertNotIn("Take 2.1", renamed)
        self.assertIn("2 shot(s) rescaled from 30 to 24 fps", rescaled)

    def test_a_ledger_in_its_legacy_shape_merges(self):
        """A bare time is the ledger's legacy record (an unowned sample) and
        the ledger loads it, so a merge must too: a raise here cost the whole
        store -- the crossing notes the record "not merged" and moves on."""
        existing = ShotStore()
        existing.define_shot("A", 0.0, 10.0)
        existing.edit_ledger.record_key("mine", 5.0, 0, "end")
        incoming = _store_state()
        incoming["edit_ledger"] = {"keys": {"c": [48.0, 60.0]}}
        merged = ShotTransfer.merge(existing.to_dict(), incoming)
        led = ShotEditLedger.from_dict(merged["edit_ledger"])
        self.assertEqual(led.key_times("c"), [48.0, 60.0])
        self.assertEqual(led.key_times("mine"), [5.0])

    def test_merge_is_idempotent_on_ledger_records(self):
        existing = _store_state()
        merged = ShotTransfer.merge(existing, _store_state())
        led = ShotEditLedger.from_dict(merged["edit_ledger"])
        # Same curve, same records: no duplicates, the remapped owners aside.
        self.assertEqual(len(led.to_dict()["steps"]["pCube1_rotateY"]), 1)

    def test_merge_does_not_mutate_inputs(self):
        existing = _store_state()
        incoming = _store_state()
        before = (
            ShotStore.from_dict(existing).to_dict(),
            ShotStore.from_dict(incoming).to_dict(),
        )
        ShotTransfer.merge(existing, incoming)
        self.assertEqual((existing, incoming), before)


class TestAuthoredClaims(unittest.TestCase):
    """The manifest's behavior keys cross WITH their claims.

    A claim is how a build knows a key is its own: without one the far side
    reads the manifest's fade as an animator's key, Assess calls it a conflict
    and every Build leaves it alone. The codec carried the ``steps`` and
    ``keys`` registers and dropped ``authored``.
    """

    CURVES = {"pCube1_opacity": ("|grp|pCube1", "opacity")}

    def _state(self):
        store = ShotStore()
        store.define_shot("Intro", 0.0, 48.0, objects=["|grp|pCube1"])
        led = store.edit_ledger
        led.record_authored("pCube1_opacity", 0.0, 0, "show", "Cube", "a1b2")
        led.record_authored("pCube1_opacity", 15.0, 0, "show", "Cube", "a1b2")
        return store.to_dict()

    def _section(self):
        return ShotTransfer.encode(
            self._state(), spell=_leaf, curve_ref=self.CURVES.get
        )

    def test_encode_carries_the_authored_register(self):
        ledger = self._section()["ledger"]
        self.assertEqual(
            ledger["authored"]["pCube1"]["opacity"],
            [[0.0, 0, "show", "Cube", "a1b2"], [15.0, 0, "show", "Cube", "a1b2"]],
        )

    def test_decoded_claims_are_owned_with_their_stamp(self):
        decoded = ShotTransfer.decode(
            self._section(),
            resolve=lambda leaf: leaf,
            curve_key=lambda node, label: f'{node}|["{label}"]|-1',
            scene_fps=24.0,
            frame_offset=1.0,
        )
        led = ShotStore.from_dict(decoded).edit_ledger
        curve = 'pCube1|["opacity"]|-1'
        self.assertEqual(
            led.authored(owner=0, obj="Cube", behavior="show"),
            [(curve, 1.0), (curve, 16.0)],
        )
        self.assertEqual(led.authored_stamps(0, "Cube", "show"), {"a1b2"})

    def test_merge_renumbers_a_claims_owner_with_its_shot(self):
        existing = ShotStore()
        existing.define_shot("Mine", 100.0, 200.0)
        incoming = ShotStore.from_dict(self._state()).to_dict()
        id_map = {}
        merged = ShotTransfer.merge(existing.to_dict(), incoming, id_map=id_map)
        led = ShotEditLedger.from_dict(merged["edit_ledger"])
        new_id = id_map[0]
        self.assertNotEqual(new_id, 0)
        self.assertEqual(len(led.authored(owner=new_id)), 2)
        self.assertEqual(led.authored(owner=0), [])

    def test_merge_renumbers_the_shot_a_tools_marker_names(self):
        """A Build's marker names its shot as a claim names its owner: merged
        under a fresh id, it must name the new one -- or a rebuild here takes
        out, and Assess misreads, the markers of whichever shot holds the old
        number."""
        existing = ShotStore()
        existing.define_shot("Mine", 100.0, 200.0)
        incoming = ShotStore()
        incoming.define_shot("In", 0.0, 48.0)
        tag = {"owner": "shot_manifest", "behavior": "show", "objects": ["lid"]}
        incoming.markers = [
            {"time": 0.0, "note": "Fade In: lid", "data": dict(tag, shot_id=0)},
            {"time": 5.0, "note": "gone", "data": dict(tag, shot_id=9)},
            {"time": 9.0, "note": "the animator's"},
        ]
        id_map = {}
        merged = ShotTransfer.merge(
            existing.to_dict(), incoming.to_dict(), id_map=id_map
        )
        shot_ids = [(m.get("data") or {}).get("shot_id") for m in merged["markers"]]
        self.assertEqual(shot_ids, [id_map[0], None, None])
        self.assertNotEqual(id_map[0], 0)
        self.assertEqual(incoming.markers[0]["data"]["shot_id"], 0, "input untouched")

    def test_a_claim_no_incoming_shot_owns_arrives_owned_by_none(self):
        """Bug: a merged claim whose owner was no incoming shot -- a removed
        shot's, left on its id by a store saved before a removal disowned --
        kept that number, and so passed to the shot here that holds it.
        Fixed: 2026-10-04
        """
        from pythontk.core_utils.engines.shots.shot_ledger import NO_OWNER

        existing = ShotStore()
        for i, name in enumerate(("A", "B", "C")):
            existing.define_shot(name, i * 100.0, i * 100.0 + 50.0)
        incoming = ShotStore()
        incoming.define_shot("In", 0.0, 48.0)
        incoming.edit_ledger.record_authored("lid.v", 5.0, 2, "show", "lid")
        incoming.edit_ledger.record_key("lid.tx", 48.0, 2, "end")
        merged = ShotTransfer.merge(existing.to_dict(), incoming.to_dict())
        led = ShotEditLedger.from_dict(merged["edit_ledger"])
        self.assertEqual(led.authored_pairs(2), set(), "shot C inherits nothing")
        self.assertEqual(led.authored(owner=NO_OWNER), [("lid.v", 5.0)])
        self.assertEqual(led.key_records("lid.tx"), [(48.0, NO_OWNER, "")])


if __name__ == "__main__":
    unittest.main()

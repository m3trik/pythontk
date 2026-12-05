# !/usr/bin/python
# coding=utf-8
"""The hand-off sidecar's ``lights`` section: one entry per light, keyed by its node's path, holding its statement."""

import unittest

from pythontk import HandoffManifest
from pythontk.core_utils.engines.lighting.light_transfer import LightTransfer

POINT = {"type": "SphereLight", "intensity": 2.0, "normalize": True, "radius": 0.05}
SUN = {"type": "DistantLight", "intensity": 3.0, "normalize": True}


class TestEntry(unittest.TestCase):
    def test_an_entry_holds_the_path_and_the_statement(self):
        entry = LightTransfer.entry(("rig", "key"), POINT)
        self.assertEqual(entry, {"path": ["rig", "key"], "light": POINT})

    def test_hidden_and_placement_aids_ride_only_when_given(self):
        entry = LightTransfer.entry(
            ["key"], SUN, hidden=True, aim=(0, -1, 0), right=(1, 0, 0), axis_up="Y"
        )
        self.assertEqual(entry["hidden"], True)
        self.assertEqual(entry["aim"], [0, -1, 0])
        self.assertEqual(entry["right"], [1, 0, 0])
        self.assertEqual(entry["axis_up"], "Y")
        self.assertNotIn("hidden", LightTransfer.entry(["key"], SUN, hidden=False))

    def test_samples_ride_only_when_given(self):
        """An animated input's samples, in the statement's units. Added: 2026-12-05"""
        entry = LightTransfer.entry(["key"], POINT, samples={"intensity": [(1, 2.0), (10, 4.0)]})
        self.assertEqual(entry[LightTransfer.SAMPLES], {"intensity": [[1.0, 2.0], [10.0, 4.0]]})
        self.assertNotIn(LightTransfer.SAMPLES, LightTransfer.entry(["key"], POINT))

    def test_a_statement_that_does_not_validate_is_refused_naming_the_light(self):
        with self.assertRaises(ValueError) as caught:
            LightTransfer.entry(["rig", "key"], {"type": "DistantLight", "radius": 1.0})
        self.assertIn("rig|key", str(caught.exception))

    def test_an_empty_path_is_refused(self):
        with self.assertRaises(ValueError):
            LightTransfer.entry([], POINT)


class TestRead(unittest.TestCase):
    def test_entries_read_from_a_manifest(self):
        section = [LightTransfer.entry(["a"], POINT), LightTransfer.entry(["b"], SUN)]
        manifest = HandoffManifest.build(lights=section)
        entries, notices = LightTransfer.read(manifest)
        self.assertEqual([e["path"] for e in entries], [["a"], ["b"]])
        self.assertEqual(notices, [])

    def test_a_bad_entry_is_named_and_the_rest_read(self):
        section = [
            {"path": ["bad"], "light": {"type": "Teapot"}},
            {"light": POINT},
            LightTransfer.entry(["good"], POINT),
        ]
        entries, notices = LightTransfer.read(section)
        self.assertEqual([e["path"] for e in entries], [["good"]])
        self.assertEqual(len(notices), 2)
        self.assertTrue(any("bad" in n for n in notices))

    def test_nothing_to_read(self):
        self.assertEqual(LightTransfer.read(HandoffManifest()), ([], []))
        self.assertEqual(LightTransfer.read(None), ([], []))

    def test_a_bad_aim_right_or_up_axis_is_named_and_not_built(self):
        """Each of ``aim`` and ``right`` is three finite numbers and ``axis_up``
        is "Y" or "Z": an entry with another is named, not built, and the rest
        read. Added: 2026-12-05"""
        good = LightTransfer.entry(["good"], SUN, aim=(0, -1, 0), right=(1, 0, 0), axis_up="Z")
        section = [
            dict(LightTransfer.entry(["short"], SUN), aim=[0, -1]),
            dict(LightTransfer.entry(["word"], SUN), right=["x", 0, 0]),
            dict(LightTransfer.entry(["nan"], SUN), aim=[0, float("nan"), 0]),
            dict(LightTransfer.entry(["flag"], SUN), aim=[True, 0, 0]),
            dict(LightTransfer.entry(["text"], SUN), aim="down"),
            dict(LightTransfer.entry(["sideways"], SUN), axis_up="X"),
            good,
        ]
        entries, notices = LightTransfer.read(section)
        self.assertEqual([e["path"] for e in entries], [["good"]])
        self.assertEqual(len(notices), 6, notices)
        for name, key in (("short", "aim"), ("word", "right"), ("nan", "aim"), ("flag", "aim"), ("text", "aim"), ("sideways", "axis_up")):
            with self.subTest(entry=name):
                said = next((n for n in notices if name in n), "")
                self.assertIn(key, said, notices)
                self.assertIn("not built", said)

    def test_a_writer_refuses_what_the_reader_would(self):
        """Added: 2026-12-05"""
        for kwargs in ({"aim": (0, -1)}, {"right": (0, float("inf"), 0)}, {"axis_up": "x"}):
            with self.subTest(**{k: repr(v) for k, v in kwargs.items()}):
                with self.assertRaises(ValueError) as caught:
                    LightTransfer.entry(["rig", "key"], SUN, **kwargs)
                self.assertIn("rig|key", str(caught.exception))


class TestMatch(unittest.TestCase):
    def test_each_statement_meets_its_node_by_path(self):
        entries = [
            LightTransfer.entry(["left", "key"], POINT),
            LightTransfer.entry(["right", "key"], SUN),
        ]
        arrived = {"nodeA": ("right", "key"), "nodeB": ("left", "key")}
        matched = LightTransfer.match(entries, arrived)
        self.assertEqual(
            [(node, e["light"]["type"]) for node, e in matched.pairs],
            [("nodeB", "SphereLight"), ("nodeA", "DistantLight")],
            "two lights sharing a leaf name stay apart",
        )
        self.assertEqual(matched.notices, [])

    def test_a_statement_without_its_node_and_a_node_without_a_statement_are_named(self):
        entries = [LightTransfer.entry(["gone"], POINT)]
        arrived = {"extra": ("extra",), "mesh": ("mesh",)}
        matched = LightTransfer.match(entries, arrived, lights=["extra"])
        self.assertEqual(matched.pairs, [])
        self.assertEqual(len(matched.notices), 2, "a node not known to be a light is not named")
        self.assertTrue(any("gone" in n for n in matched.notices))
        self.assertTrue(any("extra" in n for n in matched.notices))

    def test_two_entries_on_one_path_are_named_and_neither_is_built(self):
        """Two statements for one node would build it twice, the second over
        the first: both are left unbuilt, named once, and the node is not
        reported as a light without a statement. Added: 2026-12-05"""
        entries = [
            LightTransfer.entry(["rig", "key"], POINT),
            LightTransfer.entry(["rig", "key"], SUN),
            LightTransfer.entry(["rig", "fill"], POINT),
        ]
        arrived = {"keyNode": ("rig", "key"), "fillNode": ("rig", "fill")}
        matched = LightTransfer.match(entries, arrived, lights=["keyNode", "fillNode"])
        self.assertEqual([node for node, _entry in matched.pairs], ["fillNode"])
        self.assertEqual(len(matched.notices), 1, matched.notices)
        self.assertIn("rig|key", matched.notices[0])
        self.assertIn("2", matched.notices[0])

    def test_two_nodes_on_one_path_are_named_and_neither_is_built(self):
        entries = [LightTransfer.entry(["key"], POINT)]
        arrived = {"key": ("key",), "key.001": ("key",)}
        matched = LightTransfer.match(entries, arrived)
        self.assertEqual(matched.pairs, [])
        self.assertTrue(any("key" in n for n in matched.notices))


if __name__ == "__main__":
    unittest.main()

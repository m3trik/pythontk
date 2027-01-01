# !/usr/bin/python
# coding=utf-8
"""SceneCensus: one shape for what a scene holds, and what a trip changed of it."""

import unittest

import pythontk as ptk


def census(**nodes):
    return ptk.SceneCensus({path.replace("__", "|"): entry for path, entry in nodes.items()})


class TestSceneCensus(unittest.TestCase):
    def test_a_scene_the_same_is_intact(self):
        """Added: 2026-12-20"""
        a = census(rig={"type": "transform", "parent": "", "channels": {"translate": [0.0, 1.0, 0.0]}})
        b = census(rig={"type": "transform", "parent": "", "channels": {"translate": [0.0, 1.0 + 1e-5, 0.0]}})
        self.assertEqual(b.differences(a), [])
        self.assertEqual(ptk.SceneCensus.report([]), "intact")

    def test_each_difference_is_classed(self):
        """Added: 2026-12-20"""
        before = census(
            rig={"type": "transform", "parent": ""},
            rig__arm={"type": "joint", "parent": "rig", "attributes": ["follow"], "keyed": ["rotateX"]},
            rig__hose={"type": "transform", "parent": "rig"},
            grp={"type": "transform", "parent": ""},
            grp__lamp={"type": "pointLight", "parent": "grp"},
            loose={"type": "locator", "parent": "", "channels": {"translate": [0.0, 0.0, 0.0]}},
            gone={"type": "mesh", "parent": ""},
        )
        after = census(
            rig={"type": "transform", "parent": ""},
            rig__arm={"type": "transform", "parent": "rig", "attributes": ["follow", "extra"], "keyed": []},
            hose={"type": "transform", "parent": ""},
            grp={"type": "transform", "parent": ""},
            grp__lamp1={"type": "pointLight", "parent": "grp"},
            loose={"type": "locator", "parent": "", "channels": {"translate": [0.0, 2.0, 0.0]}},
            new={"type": "nurbsCurve", "parent": "", "driven": ["visibility"]},
        )
        got = {(d.kind, d.node, d.detail) for d in after.differences(before)}
        self.assertEqual(
            got,
            {
                ("reparented", "hose", "rig -> (root)"),
                ("renamed", "grp|lamp1", "grp|lamp -> grp|lamp1"),
                ("retyped", "rig|arm", "joint -> transform"),
                ("attribute", "rig|arm", "+extra"),
                ("keyed", "rig|arm", "-rotateX"),
                ("channel", "loose", "translate: (0, 0, 0) -> (0, 2, 0)"),
                ("lost", "gone", "mesh"),
                ("added", "new", "nurbsCurve"),
            },
        )
        self.assertEqual(ptk.SceneCensus.tally(after.differences(before))["lost"], 1)

    def test_two_alike_are_never_paired_by_guess(self):
        """Two lost and two added of one type under one parent are lost and added,
        never paired by a guess. Added: 2026-12-20"""
        before = census(a={"type": "mesh", "parent": ""}, b={"type": "mesh", "parent": ""})
        after = census(c={"type": "mesh", "parent": ""}, d={"type": "mesh", "parent": ""})
        self.assertEqual(sorted(d.kind for d in after.differences(before)), ["added", "added", "lost", "lost"])

    def test_counted_and_shots(self):
        """Added: 2026-12-20"""
        before = ptk.SceneCensus(counted={"dagPose": 2}, shots={"A": "1-10 rig"})
        after = ptk.SceneCensus(counted={"dagPose": 1}, shots={"A": "1-12 rig", "B": "13-20 rig"})
        self.assertEqual(
            after.differences(before),
            [
                ptk.CensusDifference("counted", "dagPose", "2 -> 1"),
                ptk.CensusDifference("shot", "A", "1-10 rig -> 1-12 rig"),
                ptk.CensusDifference("shot", "B", "(none) -> 13-20 rig"),
            ],
        )

    def test_the_shape_round_trips_as_data(self):
        """Added: 2026-12-20"""
        a = census(rig={"type": "transform", "parent": "", "links": ["target>arm", "a>b"]})
        data = a.to_dict()
        self.assertEqual(data["nodes"]["rig"]["links"], ["a>b", "target>arm"])
        self.assertEqual(ptk.SceneCensus.from_dict(data).differences(a), [])
        with self.assertRaises(ValueError):
            ptk.SceneCensus.from_dict({"version": 99})

    def test_a_host_counts_through_its_binding(self):
        """Added: 2026-12-20"""

        class Fake:
            def count(self, scope=None):
                return {"nodes": {n: {"type": "transform", "parent": ""} for n in scope or ("all",)}, "app": "fake"}

        class Bound(ptk.SceneCensus):
            HOST = Fake()

        self.assertIsInstance(Fake(), ptk.CensusHost)
        self.assertEqual(sorted(Bound.of_scene(["a", "b"]).nodes), ["a", "b"])
        self.assertEqual(ptk.SceneCensus.of_scene().nodes, {})


    def test_a_turn_is_the_same_however_its_angles_are_written(self):
        """Added: 2026-12-20: a trip wrote -180 as 180, and a turn by its other solution."""

        class Turning(ptk.SceneCensus):
            TURNS = {"rotate": "rotateOrder", "jointOrient": None}

        def joint(**channels):
            return Turning({"j": {"type": "joint", "parent": "", "channels": channels}})

        alike = [
            ({"jointOrient": [-180, -90, 0]}, {"jointOrient": [180, -90, 0]}),
            ({"jointOrient": [180, 1.99643, 180]}, {"jointOrient": [0, 178.00357, 0]}),
            ({"rotate": [10, 20, 30], "rotateOrder": 4}, {"rotate": [170, 200, 210], "rotateOrder": 4}),
        ]
        for then, now in alike:
            self.assertEqual(joint(**now).differences(joint(**then)), [], (then, now))
        moved = joint(rotate=[0, 0, 0.01]).differences(joint(rotate=[0, 0, 0]))
        self.assertEqual([d.kind for d in moved], ["channel"])
        # Another order turns otherwise: the same angles are no longer the same turn.
        reordered = joint(rotate=[10, 20, 30], rotateOrder=1).differences(joint(rotate=[10, 20, 30], rotateOrder=0))
        self.assertEqual([d.detail.split(":")[0] for d in reordered], ["rotate", "rotateOrder"])

    def test_a_turn_in_radians_is_read_as_one(self):
        class Turning(ptk.SceneCensus):
            TURNS = {"rotation": "mode"}
            DEGREES = False

        def turned(*angles, mode="ZXY"):
            return Turning({"o": {"type": "EMPTY", "parent": "", "channels": {"rotation": list(angles), "mode": mode}}})

        half = 3.141592653589793
        # ZXY turns about X between the other two: its second solution mirrors X.
        self.assertEqual(turned(0.2, 0.3, 0.4).differences(turned(half - 0.2, 0.3 + half, 0.4 + half)), [])
        self.assertEqual([d.kind for d in turned(0.2, 0.3, 0.4).differences(turned(0.2, 0.3, 0.41))], ["channel"])


if __name__ == "__main__":
    unittest.main()

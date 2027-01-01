# !/usr/bin/python
# coding=utf-8
"""``RenderEffectsRecord`` (``file_utils/mesh_convert/render_effects_record.py``):
the ``render_effects`` record's payload, held to the producer both DCCs
publish through (``MeshConvert.build_visibility_tracks``) and to the transport
its channels ride (``SceneRecords.TRANSPORT``).
"""

import unittest

from pythontk import MeshConvert, RenderEffectsRecord, SceneRecords
from pythontk.file_utils.mesh_convert.glb.fades import CHANNELS
from pythontk.file_utils.mesh_convert.render_effects_record import (
    RenderEffectsCurve,
    RenderEffectsMaterial,
    RenderEffectsTrack,
)


class TestRenderEffectsRecord(unittest.TestCase):
    def test_it_is_the_render_effects_records_shape(self):
        self.assertIs(SceneRecords.shape(SceneRecords.VISIBILITY), RenderEffectsRecord)

    def test_version_4_states_each_curve_per_take(self):
        """The curves ride the record, one per channel per take, each key
        ``[seconds from the take's start, value, "step" | "linear"]``; a track
        and a material entry keep only their settings (the curves name the
        channels), and each points at its node by the id beside its name (v4)."""
        self.assertEqual(SceneRecords.VISIBILITY.version, 4)
        self.assertEqual(
            set(RenderEffectsTrack.json_schema()["properties"]),
            {"node", "node_id", "highlight_color", "highlight_color_dim"},
        )
        self.assertEqual(
            set(RenderEffectsMaterial.json_schema()["properties"]),
            {"material", "emission_color", "emission_strength", "tint", "states"},
        )
        self.assertEqual(
            set(RenderEffectsCurve.json_schema()["properties"]),
            {"clip", "target", "target_id", "channel", "keys"},
        )
        self.assertEqual(
            set(RenderEffectsRecord.json_schema()["properties"]),
            {"version", "tracks", "materials", "curves"},
        )

    def test_a_curve_names_a_channel_and_keys_it_in_order(self):
        """A curve's channel is one the record knows, and its keys run forward
        in time from 0, each with its segment's interpolation."""
        good = {
            "version": 4,
            "tracks": [],
            "curves": [
                {"clip": "A01", "target": "DOOR", "channel": "opacity",
                 "keys": [[0.0, 1.0, "linear"], [0.5, 0.0, "linear"], [0.5, 0.2, "step"], [2.0, 0.2, "linear"]]},
            ],
        }
        self.assertEqual(SceneRecords.problems(SceneRecords.VISIBILITY, good), [])
        for keys in (
            [[0.5, 1.0, "linear"], [0.25, 0.0, "linear"]],  # backward
            [[-0.1, 1.0, "linear"], [1.0, 0.0, "linear"]],  # before the take
            [[0.0, 1.0, "cubic"], [1.0, 0.0, "linear"]],  # not a word the record knows
            [[0.0, 1.0]],  # no interpolation
        ):
            bad = {"version": 4, "tracks": [], "curves": [
                {"clip": "A01", "target": "DOOR", "channel": "opacity", "keys": keys}]}
            self.assertTrue(SceneRecords.problems(SceneRecords.VISIBILITY, bad), keys)
        bad = {"version": 4, "tracks": [], "curves": [
            {"clip": "A01", "target": "DOOR", "channel": "wobble", "keys": [[0.0, 1.0, "step"]]}]}
        self.assertTrue(SceneRecords.problems(SceneRecords.VISIBILITY, bad))

    def test_curves_are_cut_per_take_and_pinned_at_both_ends(self):
        """``clip_effect_curves`` cuts a host's timeline curves (frames) into
        each take's, seconds from its start, as ``AudioUtils.clip_cues`` cuts
        sounds: a key before the take gives way to the value there, both ends
        are pinned, and a take no key falls in still states the value it
        holds (a split take drops a held value it does not key)."""
        host = [
            {"target": "DOOR", "channel": "opacity",
             "keys": [[10, 1.0, "linear"], [20, 0.0, "linear"]]},
            {"target": "LAMP", "channel": "visibility",
             "keys": [[0, 1.0, "step"], [35, 0.0, "step"]]},
        ]
        takes = [{"name": "A01", "start": 0, "end": 15}, {"name": "A02", "start": 15, "end": 40}]
        curves = MeshConvert.clip_effect_curves(host, takes, fps=10.0)
        by = {(c["clip"], c["target"]): c["keys"] for c in curves}
        self.assertEqual([c["clip"] for c in curves], ["A01", "A01", "A02", "A02"])
        self.assertEqual(by[("A01", "DOOR")], [[0.0, 1.0, "linear"], [1.0, 1.0, "linear"], [1.5, 0.5, "linear"]])
        self.assertEqual(by[("A02", "DOOR")], [[0.0, 0.5, "linear"], [0.5, 0.0, "linear"], [2.5, 0.0, "linear"]])
        self.assertEqual(by[("A01", "LAMP")], [[0.0, 1.0, "step"], [1.5, 1.0, "linear"]])
        self.assertEqual(by[("A02", "LAMP")], [[0.0, 1.0, "step"], [2.0, 0.0, "step"], [2.5, 0.0, "linear"]])
        # A file with no shots: its one take, over the window it declares.
        one = MeshConvert.clip_effect_curves(host[:1], [], fps=10.0, window=(10, 20))
        self.assertEqual(one, [{"clip": "", "target": "DOOR", "channel": "opacity",
                                "keys": [[0.0, 1.0, "linear"], [1.0, 0.0, "linear"]]}])
        self.assertEqual(MeshConvert.clip_effect_curves(host, [], fps=10.0), [])

    def test_a_sampled_curve_states_only_the_keys_its_segments_need(self):
        """A host samples an eased segment each frame, its flat stretches and
        all, so a lamp dark through a take stated a key a frame. What the
        segments say without a key is left out; a jump (two keys at one time),
        a bend and both ends stay. Added: 2026-12-06"""
        ramp = [[f, 0.0 if f < 20 else min((f - 20) / 10.0, 1.0), "linear"] for f in range(0, 41)]
        jump = [[0, 0.5, "linear"], [5, 0.5, "linear"], [10, 0.5, "linear"], [10, 1.0, "linear"], [20, 1.0, "linear"]]
        step = [[0, 1.0, "step"], [5, 1.0, "step"], [10, 0.0, "step"], [15, 0.0, "step"], [20, 0.0, "step"]]
        eased = [[f, (f / 20.0) ** 2, "linear"] for f in range(0, 21)]

        def cut(keys, first=0, last=20):
            (curve,) = MeshConvert.clip_effect_curves(
                [{"target": "LAMP", "channel": "emission", "keys": keys}],
                [{"name": "A", "start": first, "end": last}], fps=10.0)
            return curve["keys"]

        self.assertEqual(cut(ramp), [[0.0, 0.0, "linear"], [2.0, 0.0, "linear"]])
        self.assertEqual(cut(ramp, 10, 40), [[0.0, 0.0, "linear"], [1.0, 0.0, "linear"], [2.0, 1.0, "linear"], [3.0, 1.0, "linear"]])
        self.assertEqual(cut(jump), [[0.0, 0.5, "linear"], [1.0, 0.5, "linear"], [1.0, 1.0, "linear"], [2.0, 1.0, "linear"]])
        self.assertEqual(cut(step), [[0.0, 1.0, "step"], [1.0, 0.0, "step"], [2.0, 0.0, "step"]])
        self.assertEqual(len(cut(eased)), 21, "a curve of bends keeps every key")

    def test_channel_names_are_the_transports(self):
        """A track's channels are the transport's node channels, a material's
        its material channels, and every one the GLB writes as a pointer has a
        row in ``GlbFades.CHANNELS`` -- a tint channel plays on the emission's
        row, its factor weight x tint; a highlight's color stops are the
        track's stop keys."""
        transport = SceneRecords.TRANSPORT
        self.assertEqual(
            set(CHANNELS) | set(transport.stepped) | set(transport.tint_channels),
            set(transport.node_channels) | set(transport.material_channels),
        )
        self.assertEqual(transport.tint_channels, ("tint_r", "tint_g", "tint_b"))
        stops = {key for row in CHANNELS.values() if row.color_stops for key in row.color_stops.keys}
        self.assertEqual(stops, {"highlight_color", "highlight_color_dim"})

    def test_what_the_producer_builds_is_the_declared_shape(self):
        """``build_visibility_tracks`` writes the record a reader reads -- its
        settings and its curves -- and nothing for a scene keying none."""
        built = MeshConvert.build_visibility_tracks(
            [
                {
                    "node": "SIGN",
                    "highlight_color": [0.1, 0.4, 1.0],
                    "highlight_color_dim": [0.0, 0.0, 0.0],
                },
            ],
            materials=[{"material": "screen", "emission_strength": 4.0}],
            curves=[
                {"clip": "A01", "target": "GATE", "channel": "visibility",
                 "keys": [[0.0, 1.0, "step"], [1.0000001, 0.0, "step"]]},
                {"clip": "A01", "target": "screen", "channel": "emission",
                 "keys": [[0.0, 0.0, "linear"], [1.0, 1.0, "linear"]]},
            ],
        )
        self.assertEqual(built["version"], SceneRecords.VISIBILITY.version)
        self.assertEqual(SceneRecords.problems(SceneRecords.VISIBILITY, built), [])
        self.assertEqual(set(built), {"version", "tracks", "materials", "curves"})
        self.assertEqual(built["curves"][0]["keys"][1][0], 1.0, "rounded as every float")
        self.assertIsNone(MeshConvert.build_visibility_tracks([]))
        only_curves = MeshConvert.build_visibility_tracks([], curves=built["curves"][:1])
        self.assertEqual(only_curves["tracks"], [], "a node with no settings needs no entry")


if __name__ == "__main__":
    unittest.main()

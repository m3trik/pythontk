# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.geo_utils.uv.mesh_pairing (MeshPairing -- which mesh a transfer reads for which).

The order several meshes were joined in is pinned in ``test_uv_transfer``
(``UvTransfer.concatenation_order`` / ``find_combined``); this pins what the two host
libraries share past it: when one mesh is another's twin and what is said when it is
not, which sources a target takes, Auto's reading of a selection, and what a transfer's
meshes give it. Each library's
``test_uv_texture_transfer.py`` pins its own meshes.
"""

import unittest

import numpy as np
import pythontk as ptk

QUAD = ([4], [0, 1, 2, 3])
TRI = ([3], [0, 1, 2])


class _Meshes(ptk.PureMeshPairingHost):
    """Meshes by name: ``(counts, verts)`` and where the mesh stands."""

    JOINED = "joined"

    def __init__(self, **meshes):
        self.meshes = meshes
        self.read = []
        #: What each mesh wears, and what a transfer asked: ``(target, source, sets)``.
        self.worn, self.asked, self.dropped, self.spread = {}, [], 0, False

    def topology(self, mesh):
        self.read.append(mesh)
        counts, verts, x = self.meshes[mesh]
        points = np.zeros((max(verts) + 1, 3))
        points[:, 0] = np.arange(len(points)) + x
        return np.array(counts), np.array(verts), points

    def face_count(self, mesh):
        return len(self.meshes[mesh][0])

    def label(self, mesh):
        return mesh.rpartition("|")[2]

    def pair_by_name(self, targets, sources):
        return dict(zip(targets, sources))

    def face_materials(self, mesh):
        parts = [self.worn[part] for part in (mesh if isinstance(mesh, tuple) else (mesh,))]
        names = [name for part, _faces in parts for name in part]
        return names, np.concatenate([np.array(faces) for _names, faces in parts])

    def correspondence(self, target, source, source_uv_set=None, target_uv_set=None):
        """Each face a fan of triangles, all of them over one square."""
        uv_set = target_uv_set or "atlas"
        self.asked.append((target, source, source_uv_set, uv_set))
        counts = self.meshes[target][0]
        faces = np.repeat(np.arange(len(counts)), np.array(counts) - 2)
        tris = np.tile(np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]]), (len(faces), 1, 1))
        at = len(self.asked) - 1 if self.spread else 0
        return {
            "src_tris": tris, "dst_tris": tris * 0.4 + [0.5 * (at % 2), 0], "faces": faces,
            "dropped": self.dropped, "target_uv_set": uv_set,
        }

    def source_spec(self, material):
        return {"name": material, "maps": {}}


class TestMeshPairing(unittest.TestCase):
    def setUp(self):
        self.host = _Meshes(
            quad=(*QUAD, 0),
            copy=(*QUAD, 0),
            moved=(*QUAD, 5),
            tri=(*TRI, 10),
            both=([4, 3], [0, 1, 2, 3, 4, 5, 6], 0),
            turned=([4], [1, 2, 3, 0], 0),
            fan=([4, 3, 3], [0, 1, 2, 3, 0, 1, 4, 1, 2, 4], 0),
            strip=([3, 4, 3], [0, 1, 4, 0, 1, 2, 3, 1, 2, 4], 0),
            cut=([4, 3, 4], [0, 1, 2, 3, 0, 1, 4, 1, 2, 4, 3], 0),
        )
        self.host.meshes["|grp|odd"] = ([5], [0, 1, 2, 3, 4], 0)
        self.Pairing = type("Pairing", (ptk.MeshPairing,), {"HOST": self.host})

    def test_a_topology_that_differs_is_said_how(self):
        match = self.Pairing.topology_matches
        self.assertEqual(match("quad", "moved"), (True, ""))
        self.assertEqual(match("quad", "tri"), (False, "1 faces / 4 verts vs 1 / 3"))
        self.assertEqual(match("quad", "turned"), (False, "face vertex order differs"))
        self.assertEqual(match("fan", "strip"), (False, "per-face vertex counts differ"))
        self.assertEqual(match("fan", "cut"), (False, "face-corner counts differ (10 vs 11)"))

    def test_parts_stand_for_the_mesh_they_join_into(self):
        self.assertEqual(self.Pairing.topology_matches("both", ("quad", "tri")), (True, ""))
        self.assertFalse(self.Pairing.topology_matches("both", ("tri", "quad"))[0])

    def test_positions_match_within_the_tolerance(self):
        match = self.Pairing.positions_match
        self.assertTrue(match("quad", "copy"))
        self.assertFalse(match("quad", "moved"))
        self.assertTrue(match("quad", "moved", tolerance=6))
        self.assertFalse(match("quad", "tri"))

    def test_one_source_feeds_every_target(self):
        self.assertEqual(
            self.Pairing.pair_sources(["copy", "moved"], ["quad"]),
            {"copy": "quad", "moved": "quad"},
        )
        self.assertEqual(self.host.read, [])  # nothing to tell apart

    def test_as_many_sources_as_targets_pair_by_name(self):
        self.assertEqual(
            self.Pairing.pair_sources(["copy", "moved"], ["quad", "tri"]),
            {"copy": "quad", "moved": "tri"},
        )

    def test_a_target_takes_the_sources_it_was_joined_from(self):
        self.assertEqual(
            self.Pairing.pair_sources(["both"], ["tri", "moved", "quad"]),
            {"both": ("quad", "tri")},
        )
        self.assertEqual(
            self.Pairing.pair_sources(["copy"], ["tri", "quad"]), {"copy": "quad"}
        )
        with self.assertRaisesRegex(
            ValueError,
            r"^odd: no combination of the 2 source\(s\) has its topology -- a joined "
            "target must be its sources joined, faces unedited$",
        ):
            self.Pairing.pair_sources(["|grp|odd"], ["tri", "quad"])

    def test_a_source_joined_into_one_target_feeds_no_other(self):
        self.host.meshes["far"] = (*QUAD, 50)
        targets = ["copy", "moved"]  # neither source left stands where the second does
        self.assertEqual(
            self.Pairing.pair_sources(targets, ["quad", "far", "tri"]),
            {"copy": "quad", "moved": "far"},
        )
        with self.assertRaisesRegex(ValueError, "^moved: no combination of the 2 source"):
            self.Pairing.pair_sources(targets, ["quad", "tri", "fan"])

    def test_find_combined_needs_three_meshes(self):
        find = self.Pairing.find_combined
        self.assertEqual(find(["tri", "both", "quad"]), ("both", ("quad", "tri")))
        self.assertIsNone(find(["quad", "copy"]))
        self.assertIsNone(find(["quad", "copy", "tri"]))

    def test_auto_reads_the_selection(self):
        auto = self.Pairing.auto_source
        self.assertEqual(auto(["tri", "both", "quad"]), ("last", "both"))
        self.assertEqual(auto(["quad"]), ("uvset", None))
        self.assertEqual(auto(["quad", "copy"]), ("first", None))
        self.assertEqual(auto([]), ("first", None))

    def test_auto_takes_stored_sources_only_where_they_fit(self):
        auto = self.Pairing.auto_source
        self.assertEqual(auto(["both"], ["tri", "quad"]), ("stored", None))
        self.assertEqual(auto(["quad"], ["copy"]), ("stored", None))
        self.assertEqual(auto(["quad"], ["tri"]), ("uvset", None))  # another topology
        self.assertEqual(auto(["quad"], ["quad"]), ("uvset", None))  # itself
        self.assertEqual(auto(["|grp|odd"], ["tri", "quad"]), ("uvset", None))  # no pairing

    def _jobs(self, targets, source=None, **opts):
        said = []
        jobs = self.Pairing.transfer_jobs(targets, source, warn=said.append, **opts)
        return jobs, said

    def test_a_transfer_is_read_layout_by_layout(self):
        self.host.worn = {"quad": (["red"], [0]), "copy": (["blue"], [0])}
        jobs, said = self._jobs("copy", ["quad"])
        self.assertEqual(said, [])
        (label, job), = jobs.items()
        self.assertEqual(label, "blue")
        self.assertEqual(job["members"], [("copy", "blue")])
        self.assertEqual(job["uv_sets"], {"copy": "atlas"})
        self.assertEqual([spec["name"] for spec in job["sources"]], ["red"])
        self.assertEqual(job["ids"].tolist(), [0, 0])

    def test_in_place_keeps_each_material_s_output_apart(self):
        self.host.worn = {"quad": (["red"], [0]), "copy": (["blue"], [0]), "moved": (["gray"], [0])}
        self.host.spread = True  # each target's triangles lie beside the others'
        jobs, _said = self._jobs(["copy", "moved"], ["quad"])
        self.assertEqual(list(jobs), ["atlas"])
        jobs, _said = self._jobs(["copy", "moved"], ["quad"], assign=True, assign_from="in_place")
        self.assertEqual(list(jobs), ["blue", "gray"])
        jobs, _said = self._jobs(["copy", "moved"], ["quad"], assign_from="in_place")
        self.assertEqual(list(jobs), ["atlas"])  # nothing assigned: nothing kept apart

    def test_a_transfer_between_one_mesh_s_own_sets_reads_that_mesh(self):
        self.host.worn = {"quad": (["red"], [0])}
        jobs, _said = self._jobs(["quad"])
        self.assertEqual(jobs["red"]["members"], [("quad", "red")])
        self.assertEqual(self.host.asked, [("quad", None, None, "atlas")])

    def test_faces_that_wear_nothing_receive_but_never_give(self):
        self.host.worn = {"both": ([], [-1, -1]), "quad": (["red"], [0]), "tri": ([], [-1])}
        jobs, _said = self._jobs(["both"], ["tri", "quad"])
        self.assertEqual(jobs["atlas"]["members"], [("both", None)])
        self.assertEqual(jobs["atlas"]["ids"].tolist(), [0, 0])  # the triangle reads nothing
        self.host.worn["quad"] = ([], [-1])
        with self.assertRaisesRegex(ValueError, "^nothing to transfer"):
            self._jobs(["both"], ["tri", "quad"])

    def test_what_a_transfer_leaves_out_is_said(self):
        self.host.worn = {name: (["red"], [0] * 2) for name in ("quad", "tri", "both", "moved")}
        self.host.dropped = 3
        jobs, said = self._jobs(["both"], ["tri", "quad", "moved"])
        self.assertTrue(jobs)
        self.assertEqual(
            said,
            [
                "1 source(s) are part of no target and were not read: moved",
                "both: 3 triangle(s) have no UVs in one of the two sets and were skipped.",
            ],
        )
        with self.assertRaisesRegex(ValueError, r"^quad / tri: topology differs \(1 faces"):
            self._jobs(["quad"], ["tri"])
        with self.assertRaisesRegex(ValueError, "^no target meshes"):
            self._jobs([])

    def test_with_no_scene_nothing_pairs(self):
        self.assertIsInstance(ptk.PureMeshPairingHost(), ptk.MeshPairingHost)
        with self.assertRaises(ValueError):
            ptk.MeshPairing.topology_matches("a", "b")
        self.assertEqual(ptk.MeshPairing.auto_source(["a"], ["b"]), ("uvset", None))


if __name__ == "__main__":
    unittest.main()

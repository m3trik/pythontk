# !/usr/bin/python
# coding=utf-8
"""Tests for pythontk.geo_utils.uv._combine_released (a combine an earlier version made).

Those versions recorded each mesh's originals. The list is made of them in memory, each
island held against its original, and read as any other: the first update records it anew.
Goes with that module.
"""

import copy
import unittest
import zlib

import numpy as np
from PIL import Image

from pythontk.geo_utils.uv._combine_map import CombineMap
from pythontk.geo_utils.uv._combine_released import ReleasedMap
from test_texture_combine import _Case, _digest


class TestReleased(_Case):
    """The kit combined, recorded and left as those versions did."""

    def _release(self, reads):
        """The record of the combine just made of *reads* and its material, as they
        wrote them."""
        [entry] = self.scene.sets
        [layout] = entry.pop("layouts")
        first = layout["pictures"][0]
        meshes = {}
        for read in reads:
            faces, ids = len(read["face_material"]), read["uv_ids"].astype(np.int32)
            crc = zlib.crc32(np.full(faces, 4, dtype=np.int32).tobytes())
            meshes[self.scene.objects[read["transforms"][0]]] = {
                "transforms": read["transforms"],
                "uv_set": read["uv_set"],
                "uvs": CombineMap._encode(read["uvs"], np.float32),
                "materials": read["materials"],
                "face_material": CombineMap._encode(read["face_material"], np.int32),
                "fingerprint": [faces, len(read["uvs"]), zlib.crc32(ids.tobytes(), crc)],
            }
        released = {
            **{key: value for key, value in entry.items() if key not in ("id", "name")},
            "schema": 1,
            "settings": {k: v for k, v in layout["settings"].items() if k != "uv_set"},
            "sources": {spec["name"]: spec for spec in layout["sources"]},
            "material": first["material"],
            "maps": first["maps"],
            "meshes": meshes,
        }
        self.scene.sets, self.scene.released = [], {"kit": released}
        for held in self.scene.materials.values():
            held.pop("number", None)
        self.scene.files.clear()

    def _kit(self):
        """The kit and what it was before."""
        self.kit = super()._kit()
        self.before = self._look()
        reads = [{**self.scene.read_mesh(name), "transforms": [name]} for name in self.kit]
        self._combine(self.kit)
        self._release(reads)
        self.packed = self._look()

    def test_it_is_found_and_goes_back(self):
        self._kit()
        was = copy.deepcopy((self.scene.released, self.scene.sets))
        self.assertEqual(self.Combine.names(), ["kit"])
        self.assertEqual(self.Combine.owner(["A2"]), "kit")
        self.assertEqual(self.Combine.members("kit"), self.kit)
        self.assertEqual(self.engine.skipped("kit"), [])
        self.assertEqual(self.Combine.stale("kit"), [])
        self.assertEqual((self.scene.released, self.scene.sets), was)
        with self._law():
            self.assertEqual(self.engine.restore("kit"), self.kit)
        self._assert_look(self.before)
        self.assertEqual((self.scene.released, self.scene.sets), ({}, []))

    def _labels(self):
        """Nine meshes, each of its own place of one print: black and white, smaller in the
        atlas than it was, so that no color tells one place of it from another."""
        rng = np.random.default_rng(3)
        path = f"{self.dir}/print.png"
        grain = (rng.random((512, 512)) > 0.5).repeat(2, 0).repeat(2, 1)
        Image.fromarray(np.dstack([grain] * 3).astype(np.uint8) * 220 + 15).save(path)
        self.scene.materials["matN"] = {"maps": {"baseColor": path}}
        labels = [
            self.scene.add(f"label{i}", [(0.05 + 0.3 * (i % 3), 0.05 + 0.3 * (i // 3), 0.25)], "matN")
            for i in range(9)
        ]
        self.before = self._look()
        reads = [{**self.scene.read_mesh(name), "transforms": [name]} for name in labels]
        self._combine(labels)
        self._release(reads)
        return labels

    def test_a_print_is_told_from_another_picture(self):
        labels = self._labels()
        self.assertEqual(self.engine.skipped("kit"), [])
        self.assertEqual(self.engine.restore("kit"), labels)
        self._assert_look(self.before)

    def test_a_mesh_its_key_tells_is_never_told_by_a_name(self):
        """Names exchanged, and one deleted whose name a copy of another took."""
        for copied in (False, True):
            with self.subTest(copied=copied):
                labels, objects = self._labels(), self.scene.objects
                now = {name: name for name in labels}
                if copied:
                    self.scene.show("label0", self.scene.read_mesh("label1"), "id-copy")
                    now["label0"] = "label1"
                else:
                    for a, b in (("label0", "label1"), ("label1", "label2"), ("label3", "label8")):
                        objects[a], objects[b] = objects[b], objects[a]
                        now[a], now[b] = now[b], now[a]
                self.assertEqual(self.engine.skipped("kit"), [])
                self.engine.restore("kit")
                self._assert_look({name: self.before[was] for name, was in now.items()})
                objects.clear()
                self.scene.meshes.clear()

    def test_an_update_records_it_anew_and_writes_over_nothing(self):
        """What wrote its maps was not recorded: another scene may have."""
        self._kit()
        del self.scene.released["kit"]["settings"]["assign_shader_type"]  # one host's have none
        digest = _digest(f"{self.dir}/kit_BaseColor.png")
        with self._law():
            result = self.engine.update("kit", map_size=128)
        self.assertEqual(result["maps"], {"baseColor": f"{self.dir}/kit_1_BaseColor.png"})
        self.assertEqual(_digest(f"{self.dir}/kit_BaseColor.png"), digest)
        self.assertEqual(self.scene.released, {})
        self.assertEqual([entry["schema"] for entry in self.scene.sets], [self.Combine.SCHEMA])
        with self._law():
            self.engine.restore("kit")
        self._assert_look(self.before)

    def test_a_recombine_paints_it_where_it_is(self):
        self._kit()
        result = self.engine.recombine("kit")
        self.assertEqual((result["material"], result["meshes"], result["left"]), ("kit", 3, []))
        self._assert_look(self.packed)
        self.assertEqual(self.scene.materials["kit"]["maps"], result["maps"])
        with self._law():
            self.engine.restore("kit")
        self._assert_look(self.before)

    def test_a_recombine_keeps_the_part_of_a_mesh_it_does_not_find(self):
        self._kit()
        self.scene.polygons("B", [np.arange(4)], ["kit"])
        with self._law():
            for _again in range(2):
                self.assertEqual(
                    self.engine.recombine("kit")["left"], ["B: not found as it was combined"]
                )

    def test_what_is_not_as_it_was_left_stays_and_so_does_its_record(self):
        """One packed again, and one whose UV points are others by now."""
        self._kit()
        self.scene.uvs("A2")[:] += 0.3
        self.scene.polygons("B", [np.arange(3)], ["kit"])
        packed = self._look()
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A1"])
        self._assert_look(self.before, ["A1"])
        self._assert_look(packed, ["A2", "B"])
        self.assertEqual(list(self.scene.released), ["kit"])
        said = [f"{name}: 1 of its faces {ReleasedMap.NO_PIECE}" for name in ("A2", "B")]
        self.assertEqual(self.engine.skipped("kit"), said)

    def test_islands_that_lie_over_part_of_each_other_go_back(self):
        """Packed as one: the place of one is on the other too, not all of it."""
        kit = [self.scene.add("A", [(0.1, 0.1, 0.3)]), self.scene.add("C", [(0.2, 0.2, 0.3)])]
        before = self._look()
        reads = [{**self.scene.read_mesh(name), "transforms": [name]} for name in kit]
        self._combine(kit)
        self._release(reads)
        self.assertEqual(self.engine.skipped("kit"), [])
        with self._law():
            self.assertEqual(self.engine.restore("kit"), kit)
        self._assert_look(before)

    def test_two_that_exchanged_their_names_are_left(self):
        """Names were all those versions told some meshes by."""
        self.scene.add("C", [(0.3, 0.3, 0.4)], "matC")
        self.scene.add("D", [(0.3, 0.3, 0.4)], "matB")
        kit = ["C", "D"]
        reads = [{**self.scene.read_mesh(name), "transforms": [name]} for name in kit]
        self._combine(kit)
        self._release(reads)
        meshes = self.scene.meshes
        meshes["id-C"], meshes["id-D"] = meshes["id-D"], meshes["id-C"]
        packed = self._look()
        with self._law():
            self.assertEqual(self.engine.restore("kit"), [])
        self._assert_look(packed)

    def test_a_copy_and_one_that_came_in_twice_go_back_too(self):
        self._kit()
        self.scene.copy("B", "copy")
        keyed = self.scene.keyed
        self.scene.keyed = lambda key: keyed(key) + [["copy"]] * (key == "id-B")
        with self._law():
            self.assertEqual(self.engine.restore("kit"), [*self.kit, "copy"])
        np.testing.assert_allclose(self.scene.uvs("copy"), self.before["B"][0], atol=1e-6)

    def test_a_picture_a_source_where_faces_overlapped(self):
        """They recorded the first alone; the rest are named beside it."""
        self.scene.add("A", [(0.1, 0.1, 0.3), (0.5, 0.5, 0.3)])
        self.scene.objects["B"] = self.scene.objects["A"]
        self.scene.wear("B", "matB", "matA")
        before = self._look()
        read = self.scene.read_mesh("A")
        own = {"materials": ["matB", "matA"], "face_material": CombineMap._encode([0, 1], np.int32)}
        self._combine(["A"])
        self._release([{**read, "transforms": ["A", "B"]}])
        self.scene.released["kit"]["meshes"]["id-A"]["own"] = {"B": own}
        with self._law():
            self.assertEqual(self.engine.restore("kit"), ["A", "B"])
        self._assert_look(before)


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""``MaBendyBone``: a bone that bends along its length, as joints one expression works out.

The fixture (``ma_bendy_bones.json``) holds what that app made of the middle bone of three, in four
pieces and sized unevenly: as nobody set it, then with each end's ease, roll, curve and size set.
``bones`` is where the three stand, ``at`` where each place along the middle one does, a matrix
of columns each.
"""

import json
import os
import tempfile
import unittest

import numpy as np
import pythontk as ptk

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
SET = {"ease_in": 1.6, "ease_out": 0.7, "roll_in": 0.4, "roll_out": -0.7, "curve_in_x": 0.1, "curve_out_z": -0.2}
SET.update({"scale_in_x": 1.3, "scale_in_y": 0.5, "scale_in_z": 0.8, "scale_out_x": 0.7, "scale_out_y": 1.6, "scale_out_z": 1.1})
#: The axes a joint may have in its bone's own: the same, turned, turned and bound at a size, mirrored.
TURNS = {
    "alike": np.eye(3),
    "turned": np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    "sized": np.array([[0.0, 0, 1], [0, 1, 0], [-1, 0, 0]]) * (2.0, 0.5, 1.5),
    "mirrored": np.diag((1.0, -1.0, 1.0)),
}


class MaBendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HERE, "ma_bendy_bones.json"), encoding="utf-8") as handle:
            cls.plain, cls.set = json.load(handle)

    def built(self, truth, said, turn):
        """The three bones of *truth* as joints whose axes in their bones' own are *turn*, and the places."""
        scene, reads, made = ptk.MaText.new(), [], {}
        axes = np.eye(4)
        axes[:3, :3] = turn
        for name, stands in truth["bones"].items():
            made[name] = scene.make("joint", name)
            scene.put(made[name], "opm", *(np.array(stands) @ axes).T.ravel().tolist(), kind="matrix")
        bends = ptk.MaBendyBone(scene)
        bone, above, after = (bends.stand(reads, made[name], None, turn) for name in ("bone", "above", "next"))
        ends = bends.Handle("place", above), bends.Handle("place", after, False, truth["next"])
        places = bends.build(made["bone"], reads, 4, truth["length"], bone, *ends, {word: repr(value) for word, value in said.items()}, turn)
        with tempfile.TemporaryDirectory() as folder:
            scene = ptk.MaText.load(scene.write(os.path.join(folder, "bend.ma")))
        return scene, [scene.find(place.name)[0] for place in places]

    def test_each_place_stands_where_the_other_app_has_it(self):
        for name, turn in TURNS.items():
            for truth, said in ((self.plain, {}), (self.set, SET)):
                scene, places = self.built(truth, said, turn)
                values = ptk.MaEval(scene)
                self.assertEqual(len(places), len(truth["at"]))
                for index, (place, stands) in enumerate(zip(places, truth["at"])):
                    with self.subTest(turn=name, set=bool(said), place=index):
                        held = np.reshape(values.world(place), (4, 4)).T
                        np.testing.assert_allclose(held, np.array(stands), atol=2e-5)

    def test_a_reader_takes_the_places_for_the_one_bone(self):
        """What each place moves of a skin is the bone's again, and nothing that worked them out is left."""
        scene, places = self.built(self.set, SET, TURNS["turned"])
        skin, bone = scene.make("skinCluster", "skin"), scene.find("bone")[0]
        for index, joint in enumerate((bone, *places)):
            scene.wire(joint, "wm", skin, f"ma[{index}]")
        for point, (first, second) in enumerate(((1, 2), (4, 5), (0, 3))):
            scene.put(skin, f"wl[{point}].w[{first}]", 0.25)
            scene.put(skin, f"wl[{point}].w[{second}]", 0.75)
        values = ptk.MaEval(scene)
        self.assertEqual(ptk.MaBendyBone.fold(scene, values), {bone.id})
        self.assertEqual(sorted(node.name for node in scene.nodes.values() if node.type in ("joint", "expression", "decomposeMatrix", "multMatrix")), ["above", "bone", "next"])
        self.assertEqual(ptk.MaSkin.held(values, skin), {point: {0: 1.0} for point in range(3)})

    def test_a_skin_that_leaves_the_bone_out_is_moved_by_it_all_the_same(self):
        """Bug, fixed 2026-12-31: of a skin bound to the places and not to their bone, which Maya's *Remove
        Unused Influences* makes of any, for the bone weighs nothing, what they moved was lost."""
        scene, places = self.built(self.set, SET, TURNS["turned"])
        skin, bone = scene.make("skinCluster", "skin"), scene.find("bone")[0]
        stands = np.reshape(ptk.MaEval(scene).world(bone), (4, 4))
        binds = {joint.id: np.array(ptk.MaMatrix.translation((0.0, at, 0.0))).reshape(4, 4) @ stands for at, joint in enumerate((bone, *places))}
        for joint in (bone, *places):
            scene.put(joint, "bps", *binds[joint.id].ravel().tolist(), kind="matrix")
        aside = np.array(ptk.MaMatrix.translation((0.0, 0.0, 7.0))).reshape(4, 4)  # the skin was bound elsewhere than they say
        for index, joint in enumerate(places):
            scene.wire(joint, "wm", skin, f"ma[{index + 3}]")
            scene.put(skin, f"pm[{index + 3}]", *np.linalg.inv(binds[joint.id] @ aside).ravel().tolist(), kind="matrix")
        for point, (first, second) in enumerate(((3, 4), (6, 7), (3, 5))):
            scene.put(skin, f"wl[{point}].w[{first}]", 0.25)
            scene.put(skin, f"wl[{point}].w[{second}]", 0.75)
        values = ptk.MaEval(scene)
        ptk.MaBendyBone.fold(scene, values)
        held = ptk.MaSkin(values, skin)
        self.assertEqual({index: joint.name for index, joint in held.joints.items()}, {3: "bone"})
        self.assertEqual(held.weights, {point: {3: 1.0} for point in range(3)})
        np.testing.assert_allclose(np.reshape(held.binds[3], (4, 4)), np.linalg.inv(binds[bone.id] @ aside), atol=1e-9)


if __name__ == "__main__":
    unittest.main()

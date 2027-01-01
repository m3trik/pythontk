# !/usr/bin/python
# coding=utf-8
"""``TrialChecks``: what every host judges alike, on plain arrays."""

import types
import unittest

import numpy as np

import pythontk as ptk
from pythontk.testing.trial_checks import TrialChecks


def _box(size=1.0):
    """A cube's surface: its points and its triangles."""
    points = np.array([[x, y, z] for x in (0, size) for y in (0, size) for z in (0, size)], dtype=float)
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return points, np.array([t for a, b, c, d in faces for t in ((a, b, c), (a, c, d))])


def _words(faults):
    return [fault.sentence for fault in faults]


class TestShape(unittest.TestCase):
    def _said(self, left, played=None, limits=None):
        """What is said of a cube that is *left* so, and *played* so once the time was."""
        now = [left]
        def play():
            return now.__setitem__(0, played or left)
        return _words(TrialChecks.shape({"box": _box()}, lambda: {"box": now[0]}, play, limits)())

    def test_a_surface_that_stays_is_no_fault(self):
        self.assertEqual(self._said(_box()), [])
        points, triangles = _box()
        self.assertEqual(self._said((points + 1e-6, triangles)), [])

    def test_one_that_strays_or_goes_is(self):
        self.assertTrue(self._said(_box(1.5)))
        self.assertEqual(self._said(None), ["the object is gone"])

    def test_its_limits_are_the_callers(self):
        self.assertEqual(self._said(_box(1.02)), [])
        self.assertTrue(self._said(_box(1.02), limits=ptk.ShapeLimits(stray=0.1)))
        self.assertEqual(self._said(_box(1.5), limits=ptk.ShapeLimits(stray=None)), [])

    def test_what_keys_take_back_is_told_as_such(self):
        said = self._said(_box(), played=_box(1.5))
        self.assertTrue(said)
        self.assertTrue(all(one.startswith("once the time is played: ") for one in said), said)

    def test_a_fault_has_one_code_however_it_is_worded(self):
        """So that the trial knows it again in another scene, and one that waits for the time is another."""

        def codes(left, played=None):
            now = [left]
            after = TrialChecks.shape({"box": _box()}, lambda: {"box": now[0]}, lambda: now.__setitem__(0, played))
            return [fault.code for fault in after()]

        self.assertEqual((codes(_box(1.5)), codes(_box(0.5))), (["shape.strayed"],) * 2)
        self.assertEqual((codes(None), codes(_box(), _box(1.5))), (["shape.gone"], ["shape.strayed.played"]))


class TestUvs(unittest.TestCase):
    SQUARE = np.array([[[0, 0], [1, 0], [1, 1]], [[0, 0], [1, 1], [0, 1]]], dtype=float)

    def _check(self, uvs):
        return ptk.UvCheck(uvs, points=np.insert(self.SQUARE, 2, 0, axis=2))

    def _said(self, own, all_of_them=None, noun="UV set"):
        """What is said of an object with one square in ``map1`` that has *own* sets now."""
        held = {"box": {"map1": self._check(self.SQUARE * 0.5)}}
        return _words(TrialChecks.uvs(held, lambda key: own if key else all_of_them or {}, noun)())

    def test_uvs_that_stay_are_no_fault(self):
        self.assertEqual(self._said({"map1": self._check(self.SQUARE * 0.5)}), [])

    def test_those_that_moved_are_told_with_their_set(self):
        said = self._said({"map1": self._check(self.SQUARE * 0.9)})
        self.assertTrue(said and said[0].startswith("map1: "), said)

    def test_how_far_one_may_move_is_the_callers(self):
        held = {"box": {"map1": self._check(self.SQUARE * 0.5)}}
        near = {"map1": self._check(self.SQUARE * 0.501)}
        self.assertTrue(TrialChecks.uvs(held, lambda key: near)())
        self.assertEqual(TrialChecks.uvs(held, lambda key: near, limits=0.01)(), [])

    def test_another_object_may_hold_the_faces_now(self):
        self.assertEqual(self._said({}, {"map1": self._check(self.SQUARE * 0.5)}), [])

    def test_the_faces_taken_off_an_object_are_asked_for_where_they_are(self):
        """The object keeps one of its two faces, and another holds the other."""

        def part(rows, scale=0.5):
            return ptk.UvCheck(self.SQUARE[rows] * scale, points=np.insert(self.SQUARE[rows], 2, 0, axis=2))

        def both(scale):
            uvs = np.concatenate([self.SQUARE[:1] * 0.5, self.SQUARE[1:] * scale])
            return ptk.UvCheck(uvs, points=np.insert(self.SQUARE, 2, 0, axis=2))

        self.assertEqual(self._said({"map1": part([0])}, {"map1": both(0.5)}), [])
        (said,) = self._said({"map1": part([0])}, {"map1": both(0.1)})
        self.assertTrue(said.startswith("map1: "), said)
        self.assertEqual(self._said({"map1": part([0])}), [])  # taken away: what is left has its UVs

    def test_a_set_that_went_and_all_of_them_gone_are_told_apart(self):
        held = {"box": {name: self._check(self.SQUARE * 0.5) for name in ("map1", "lightmap")}}
        left = {"map1": self._check(self.SQUARE * 0.5)}
        self.assertEqual(_words(TrialChecks.uvs(held, lambda key: left, "UV map")()), ["the UV map lightmap is gone"])
        self.assertEqual(self._said({}), ["its UVs are gone"])


class TestSurface(unittest.TestCase):
    @staticmethod
    def _box(name, at=0.0, color=0.5, first=0, part=slice(None)):
        """One of two boxes, or *part* of its triangles, *first* numbering it on, with one color all over."""
        points, triangles = _box()
        triangles = triangles[part]
        count = len(triangles)
        return ptk.SurfaceReading(
            points=points[triangles] + (at, 0, 0),
            vertices=triangles + 8 * first,
            of_face=np.arange(count) + count * first,
            values={name: np.full((count, 3, 3), color)},
        )

    def _said(self, left, limits=None):
        """What is said of the boxes ``one`` and ``two``, which *left* gives as they are now, by name, and
        under ``None`` all that may hold their faces."""
        own = [self._box("ao"), self._box("ao", 4.0, first=1)]
        held = {"one": ptk.SurfaceCheck(own[0]), "two": ptk.SurfaceCheck(self._box("ao", 4.0))}
        whole = ptk.SurfaceCheck(ptk.SurfaceReading.joined(own))

        def compare(readings, check, limits):
            return check.compare(ptk.SurfaceReading.joined(readings), limits)

        return TrialChecks.surface(held, whole, lambda key: left.get(key, []), compare, limits)()

    def test_one_that_carries_what_it_did_is_no_fault(self):
        self.assertEqual([], self._said({"one": [self._box("ao")], "two": [self._box("ao", 4.0)]}))
        self.assertEqual([], self._said({"one": [self._box("ao", 9.0)], "two": [self._box("ao", 1.0)]}))  # each moved
        small = self._box("ao", 20.0)  # by its numbers all of it is there, whatever it measures and is beside it
        small, two = small._replace(points=0.1 * small.points + 50), self._box("ao", 30.0, first=1)
        left = {"one": [small], "two": [self._box("ao", 30.0)], None: [small, two, self._box("ao", 40.0, first=2)]}
        self.assertEqual([], self._said(left))

    def test_one_that_does_not_is_told_by_what_it_lost(self):
        both = [self._box("ao"), self._box("ao", 4.0, 0.7, first=1)]
        said = self._said({"one": [self._box("ao")], "two": [self._box("ao", 4.0, 0.7)], None: both})
        self.assertEqual(1, len(said))
        self.assertEqual(("surface.values", "ao"), (said[0].code, said[0].location))
        self.assertIn("12 faces (100% of the surface) otherwise: up to 0.2 off", said[0].message)
        renamed = [self._box("Color"), self._box("Color", 4.0, first=1)]
        said = self._said({"one": [self._box("Color")], "two": [self._box("ao", 4.0)], None: renamed})
        self.assertEqual([("surface.missing", "ao", "It is gone.")], [(i.code, i.location, i.message) for i in said])

    def test_another_object_may_hold_the_faces_now(self):
        """The two made one, beside something new: what holds them all is what is asked."""
        one = [self._box("ao"), self._box("ao", 4.0, first=1), self._box("ao", 9.0, first=2)]
        self.assertEqual([], self._said({"one": one, None: one}))
        one[1] = self._box("ao", 4.0, 0.7, first=1)
        said = self._said({"one": one, None: one})
        self.assertEqual(1, len(said))
        self.assertIn("12 faces (33% of the surface) otherwise", said[0].message)
        self.assertEqual(["surface.unmatched"], [issue.code for issue in self._said({})])

    def test_another_may_hold_some_of_them(self):
        """What the object still has is as it was: that alone says nothing of the faces it lost."""
        for color, told in ((0.5, []), (0.9, ["surface.values"])):
            kept, other = self._box("ao", part=slice(6)), self._box("ao", 4.0, first=2)
            gone = self._box("ao", color=color, first=1, part=slice(6, None))
            left = {"one": [kept], "two": [self._box("ao", 4.0)], None: [kept, other, gone]}
            self.assertEqual(told, [issue.code for issue in self._said(left)])
        left["one"] = left[None][0:1] = [self._box("ao", color=0.7, part=slice(6))]
        self.assertIn("up to 0.4 off", self._said(left)[0].message)  # a fault in what it kept hides none in the rest
        left["one"] = left[None][0:1] = [kept]
        far = self._box("ao", 50.0, 0.9, first=1, part=slice(6, None))
        left[None][2] = far  # where nothing stood, so no one can say what they carry: that is told
        self.assertEqual(["surface.new"], [issue.code for issue in self._said(left)])
        left[None].pop()  # one whose faces a tool took away is asked of the rest
        self.assertEqual([], self._said(left))

    def test_its_limits_are_the_callers(self):
        left = {"one": [self._box("ao")], "two": [self._box("ao", 4.0, 0.7)]}
        left[None] = [self._box("ao"), self._box("ao", 4.0, 0.7, first=1)]
        self.assertEqual([], self._said(left, ptk.SurfaceLimits(values=0.3)))
        self.assertTrue(self._said(left, ptk.SurfaceLimits(values=0.1)))


class TestMotion(unittest.TestCase):
    def test_it_asks_the_hosts_library_and_gives_its_issues(self):
        """As they are: the trial tells one fault from another by an issue's code, and names its place."""
        asked = []
        issue = ptk.Issue(code="motion.strayed", message="3 cm off at frame 4.", location="box")
        change = types.SimpleNamespace(issues=[issue])
        anim = types.SimpleNamespace(
            get_motion_check=lambda given, frames: asked.append((given, frames)) or "held",
            compare_motion=lambda *given, from_first: asked.append((*given, from_first)) or change,
        )
        self.assertEqual(TrialChecks.motion(anim, ["box"], "limits", (1, 2))(), [issue])
        self.assertEqual(asked, [(["box"], (1, 2)), (None, "held", "limits", True)])

    def test_what_has_no_place_has_no_motion_to_lose(self):
        """And that alone: a reading that fails any other way is a failure, not a tool that kept it."""

        def refuse(why):
            def read(given, frames):
                raise why

            return types.SimpleNamespace(get_motion_check=read)

        self.assertEqual(TrialChecks.motion(refuse(ptk.MotionCheck.NothingPlaced("nothing has a place")), [])(), [])
        with self.assertRaises(ValueError):
            TrialChecks.motion(refuse(ValueError("a value of 3 rows, for 4 frames")), [])


class TestDeform(unittest.TestCase):
    @staticmethod
    def _box(top=1.0, at=0.0):
        """A box, its upper corners held by the arm by *top* and the rest by the root."""
        points, triangles = _box()
        much = np.c_[1 - points[:, 2] * top, points[:, 2] * top]
        vertices, which = np.nonzero(much)
        names, pivots = ["|root", "|root|arm"], [(0, 0, 0), (0, 0, 0.5)]
        skin = ptk.DeformSkin(names, vertices, which, much[vertices, which], pivots, parents=[-1, 0])
        return ptk.DeformReading(triangles, {"rest": points + (at, 0, 0)}, skin)

    def _said(self, own, every=(), limits=None):
        """What is said of a box and another 4 away, of which the objects given now hold *own*, and with
        what others may hold, *own* and *every*."""

        def compare(readings, check, limits):
            if not readings:
                raise ValueError("None of these is a mesh")
            return check.compare(ptk.DeformReading.joined(readings), limits)

        held = ptk.DeformCheck(ptk.DeformReading.joined([self._box(), self._box(at=4)]))
        return _words(TrialChecks.deform(held, lambda all_: [*own, *every] if all_ else own, compare, limits)())

    def test_one_that_deforms_as_it_did_is_no_fault(self):
        self.assertEqual(self._said([self._box(), self._box(at=4)]), [])
        self.assertEqual(self._said([self._box(at=4), self._box()], [self._box(0.5)]), [])  # a copy on the spot

    def test_one_that_does_not_is_told_with_its_influence(self):
        (said,) = self._said([self._box(), self._box(0.5, at=4)])
        self.assertRegex(said, "^arm: 4 vertices, up to .* off with arm turned")

    def test_others_may_hold_the_faces_now(self):
        self.assertEqual(self._said([self._box()], [self._box(at=4)]), [])
        self.assertEqual(self._said([], [self._box(), self._box(at=4)]), [])
        self.assertTrue(self._said([self._box()], [self._box(0.5, at=4)]))

    def test_what_a_tool_adds_elsewhere_is_no_fault_unless_the_caller_says_so(self):
        left = [self._box(), self._box(at=4), self._box(at=9)]
        self.assertEqual(self._said(left), [])
        self.assertTrue(self._said(left, limits=ptk.DeformLimits()))

    def test_what_was_flung_aside_is_not_taken_for_what_a_tool_added(self):
        """Half of it, in faces made anew: what is left deforms as it did, and the rest is nowhere."""
        left = [self._box(), self._box(0.5, at=9)._replace(of_face=np.arange(12) // 2)]
        (said,) = self._said(left)
        self.assertRegex(said, "^8 vertices of 16 where the original has nothing")
        self.assertEqual(self._said(left, limits=ptk.DeformLimits(new=None)), [])

    def test_its_limits_are_the_callers(self):
        left = [self._box(), self._box(0.5, at=4)]
        self.assertEqual(self._said(left, limits=ptk.DeformLimits(most=30)), [])

    def test_a_mesh_that_is_gone(self):
        self.assertEqual(self._said([]), ["its mesh is gone"])


class TestTheExports(unittest.TestCase):
    def test_a_host_reaches_it_through_the_root(self):
        self.assertIs(ptk.TrialChecks, TrialChecks)


if __name__ == "__main__":
    unittest.main()

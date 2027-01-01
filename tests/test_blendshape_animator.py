#!/usr/bin/python
# coding=utf-8
"""The Blendshape Animator's model, over a host of plain meshes.

A host library's ``BlendshapeAnimator`` is this class bound to its scene; how
that host builds a morph, copies a mesh and writes an in-between is its own
suite's. Added: 2026-12-23
"""

import unittest

from pythontk import (
    BlendshapeAnimatorBase,
    BlendshapeHost,
    BlendshapeSetup,
    BlendshapeTween,
    PureBlendshapeHost,
    TweenStatus,
)

from conftest import BaseTestCase


class _MeshHost(PureBlendshapeHost):
    """A scene of named meshes: ``{name: (vertices, faces)}``, and what was done
    to them."""

    def __init__(self, **meshes):
        self.meshes = {"base": (8, 6), "target": (8, 6), **meshes}
        self.picked = []
        self.morphs = {}
        self.frames = {}
        self.weights = {}
        self.tags = {}
        self.applied = []
        self.asked = []
        self.refuse = set()  # what the morph has no room for
        self.locked = set()  # what is neither hidden nor deleted
        self.held = True
        self.lost_track = []  # what is a tween of a morph the base has no more
        self.why = None  # what the host says of it
        self.guessed = {}  # why each is of its morph by a guess
        self.holders = {}  # the morph that has the shape of each mesh
        self.nobodys = []  # the targets that nothing says the morph of
        self.flawed = None  # what is wrong with the morph itself
        self.displaced = []  # where the last apply kept what it put another shape over
        self.remarks = []  # what the last load or apply said of the morph itself
        self.mended = 0  # how often it was asked with no tween, for the morph itself
        self.told = []  # what was asked for its morph, a list each time
        self.worked_on = None  # the active one, selected or not
        self.adopted = []
        self.hidden = []
        self.cleaned = 0
        self.steps = []

    def find(self, ref):
        return ref if ref in self.meshes else None

    def name(self, obj):
        return self.find(obj)

    def counts(self, obj):
        return self.meshes.get(obj)

    def base_counts(self, base):
        return self.meshes.get(f"{base} moved") or self.meshes.get(base)

    def selected(self):
        return self.picked

    def active(self):
        return self.worked_on

    def bind(self, base, target, name):
        if name == "refused":
            raise RuntimeError("no morph here")
        setup = BlendshapeSetup(base, target, name)
        self.morphs.setdefault(base, []).append(setup)
        return setup

    def setups(self, base):
        return self.morphs.get(base, [])

    def adopt(self, setup):
        self.adopted.append(setup.morph)

    def lost(self, setup):
        return None if setup.base in self.meshes else "Base mesh"

    def keys(self, setup):
        return self.frames.get(setup.morph, [])

    def set_keys(self, setup, start, end):
        self.frames[setup.morph] = [start, end]

    def try_weight(self, setup, weight):
        self.weights[setup.morph] = weight

    def make_tween(self, setup, name, weight, group, frame=None):
        if name in self.refuse:
            raise RuntimeError("no room")
        self.meshes[name] = self.meshes[setup.base]
        self.made = (name, weight, group, frame)
        return name

    def tagged(self):
        return [mesh for mesh in self.tags if mesh in self.meshes]

    def tag(self, obj, name):
        return self.tags.get(obj, {}).get(name)

    def set_tags(self, obj, tags):
        self.tags.setdefault(obj, {}).update(tags)

    def newest(self, objs):
        return max(objs, key=list(self.meshes).index)

    def apply(self, setup, tweens):
        if tweens:
            self.applied.append([t.mesh for t in tweens])
        self.mended += not tweens
        return [
            TweenStatus.ERROR if t.mesh in self.refuse else TweenStatus.APPLIED
            for t in tweens
        ]

    def owners(self, objs, setups):
        self.told.append(list(objs))
        return super().owners(objs, setups)

    def strays(self, setup):
        return [(mesh, self.why) for mesh in self.lost_track if mesh in self.meshes]

    def guesses(self, setup):
        return [(mesh, why) for mesh, why in self.guessed.items() if mesh in self.meshes]

    def flaw(self, setup):
        return self.flawed

    def holds_target(self, setup):
        return self.held

    def holder(self, setup, obj):
        return self.holders.get(obj)

    def loose(self, setup):
        return [mesh for mesh in self.nobodys if mesh in self.meshes]

    def holds(self, setup, tweens):
        self.asked.append([tween.mesh for tween in tweens])
        return [any(t.mesh in batch for batch in self.applied) for t in tweens]

    def show(self, obj, shown):
        if obj in self.locked:
            raise RuntimeError("locked")
        if shown and obj in self.hidden:
            self.hidden.remove(obj)
        elif not shown:
            self.hidden.append(obj)

    def delete(self, objs):
        gone = [obj for obj in objs if obj not in self.locked]
        for obj in gone:
            del self.meshes[obj]
        return gone

    def select(self, objs):
        self.picked = list(objs)
        return self.picked

    def clean_history(self, setup):
        self.cleaned += 1

    def one_undo(self, name, edit):
        self.steps.append(name)
        return edit()


class _AnimatorCase(BaseTestCase):
    HOST_CLASS = _MeshHost

    def setUp(self):
        super().setUp()
        self.host = self.HOST_CLASS()

        class Animator(BlendshapeAnimatorBase):
            HOST = self.host

        Animator.logger.setLevel("CRITICAL")
        self.animator_class = Animator
        self.animator = Animator()

    def bound(self, start=1, end=101, name="morph"):
        """The animator, bound to base -> target."""
        self.assertTrue(self.animator.create("base", "target", start, end, name))
        self.host.steps.clear()
        return self.animator

    def weights(self):
        return [tween.weight for tween, _count in self.animator.tween_topology()[1]]

    def copy(self, mesh, name):
        """A copy of the tween *mesh*, its tags with it, as a host's duplicate is."""
        self.host.meshes[name] = self.host.meshes[mesh]
        self.host.tags[name] = dict(self.host.tags[mesh])
        return BlendshapeTween(name, self.host)

    def left(self):
        """What was left out of the morph, by name."""
        return {t.mesh: s.value for t, s in self.animator.unapplied}


class TestCreate(_AnimatorCase):
    def test_nothing_is_bound_at_first(self):
        self.assertFalse(self.animator.has_setup())
        self.assertEqual(
            (
                self.animator.base_mesh,
                self.animator.target_mesh,
                self.animator.blendshape,
            ),
            (None, None, None),
        )
        self.assertEqual(self.animator.tween_topology(), (None, []))

    def test_a_setup_is_bound_keyed_and_tried(self):
        self.assertTrue(self.animator.create("base", "target", 5, 25, "swing"))
        self.assertTrue(self.animator.has_setup())
        self.assertEqual(
            (
                self.animator.base_mesh,
                self.animator.target_mesh,
                self.animator.blendshape,
            ),
            ("base", "target", "swing"),
        )
        self.assertEqual(self.host.frames, {"swing": [5, 25]})
        self.assertEqual(self.host.weights, {"swing": 0.5})
        self.assertEqual(self.host.adopted, ["swing"])

    def test_no_frames_given_is_the_default_range(self):
        self.assertTrue(self.animator.create("base", "target", test_setup=False))
        self.assertEqual(self.host.frames, {"morph": [1, 100]})
        self.assertEqual(self.host.weights, {})

    def test_the_selection_stands_in_for_the_meshes(self):
        for selected in ([], ["base"], ["base", "target", "base"]):
            self.host.picked = selected
            self.assertFalse(self.animator.create())
        self.host.picked = ["base", "target"]
        self.assertTrue(self.animator.create())
        self.assertEqual(self.animator.base_mesh, "base")

    def test_two_meshes_that_do_not_match_are_refused(self):
        self.host.meshes.update(dense=(9, 6), group=None)
        for target in ("gone", "dense", "group"):
            with self.subTest(target=target):
                self.assertFalse(self.animator.create("base", target))
                self.assertFalse(self.animator.has_setup())
        self.assertEqual(self.host.morphs, {})

    def test_a_create_that_fails_keeps_the_setup_bound_before(self):
        self.assertFalse(self.animator.create("base", "target", name="refused"))
        self.assertFalse(self.animator.has_setup())
        self.bound()
        self.assertFalse(self.animator.create("base", "target", name="refused"))
        self.assertEqual(self.animator.blendshape, "morph")


class TestTweens(_AnimatorCase):
    def test_every_edit_needs_a_live_setup(self):
        def refused():
            self.assertEqual(self.animator.edit_weight_based([0.5]), [])
            self.assertEqual(self.animator.edit_frame_based([5]), [])
            self.assertEqual(self.animator.edit_apply_tweens(), [])
            self.assertEqual(self.animator.apply_tweens(), [])
            self.assertFalse(self.animator.apply_all_edits())
            self.assertFalse(self.animator.finalize_for_export())
            self.assertFalse(self.animator.recover_animation())
            self.assertFalse(self.animator.diagnose_topology_issues())
            self.assertFalse(self.animator.cleanup_topology_mismatches())
            self.assertFalse(self.animator.remove_target_for_export())

        refused()
        self.bound()
        del self.host.meshes["base"]
        self.assertFalse(self.animator.has_setup())
        refused()

    def test_a_tween_is_a_mesh_tagged_with_its_place(self):
        (tween,) = self.bound().edit_weight_based([0.25])
        self.assertEqual(
            (tween.mesh, tween.weight, tween.target_frame),
            ("morph_ib_w250", 0.25, None),
        )
        self.assertEqual(
            self.host.tags["morph_ib_w250"],
            {
                "isInbetweenTarget": True,
                "inbetweenWeight": 0.25,
                "baseMesh": "base",
                PureBlendshapeHost.MORPH_TAG: "morph",
            },
        )
        self.assertEqual(self.host.made[2], BlendshapeAnimatorBase.TWEEN_GROUP)

    def test_a_count_is_spread_evenly_inside_its_range(self):
        self.bound().edit_weight_based(count=3)
        self.assertEqual(self.weights(), [0.25, 0.5, 0.75])
        self.animator.edit_weight_based(count=1, weight_range=(0.0, 0.2))
        self.assertEqual(self.weights(), [0.1, 0.25, 0.5, 0.75])

    def test_the_group_and_the_prefix_can_be_named(self):
        self.bound().edit_weight_based([0.5], group_name="mine", name_prefix="ib")
        self.assertEqual(self.host.made, ("ib_w500", 0.5, "mine", None))

    def test_a_weight_that_is_no_in_between_is_skipped(self):
        """0 is the base and 1 the target, unless the host can shape those too."""
        self.bound()
        made = self.animator.edit_weight_based([-0.2, 0.0, 0.5, 1.0, 1.5])
        self.assertEqual([t.weight for t in made], [0.5])
        self.host.TWEENS_AT_ENDS = True
        made = self.animator.edit_weight_based([-0.2, 0.0, 1.0, 1.5])
        self.assertEqual([t.weight for t in made], [0.0, 1.0])

    def test_a_taken_weight_moves_to_the_nearest_free_place(self):
        self.bound()
        made = self.animator.edit_weight_based([0.5] * 10)
        self.assertEqual(
            [t.weight for t in made],
            [0.5, 0.501, 0.499, 0.502, 0.498, 0.505, 0.495, 0.51, 0.49],
        )  # the tenth finds none within a hundredth

    def test_only_this_setups_weights_are_taken(self):
        self.bound().edit_weight_based([0.5])
        self.host.meshes.update(base2=(8, 6))
        other = self.animator_class()
        self.assertTrue(other.create("base2", "target", name="other"))
        (tween,) = other.edit_weight_based([0.5], name_prefix="b")
        self.assertEqual(tween.weight, 0.5)
        self.assertEqual(self.weights(), [0.5])

    def test_two_setups_on_one_base_are_told_apart_by_the_morph(self):
        other = self.animator_class()
        self.bound()
        self.assertTrue(other.create("base", "target", name="smile"))
        self.animator.edit_weight_based([0.3])
        other.edit_weight_based([0.3], name_prefix="b")
        self.assertEqual(
            [[t.mesh for t, _n in a.tween_topology()[1]] for a in (self.animator, other)],
            [["morph_ib_w300"], ["b_w300"]],
        )

    def test_two_setups_on_one_morph_are_told_apart_by_the_hosts_own_tags(self):
        self.bound()

        class Slot(BlendshapeSetup):
            slot = 0

        self.host.setup_tags = lambda setup: {"slot": setup.slot}
        other = self.animator_class()
        self.animator._setup = Slot("base", None, "morph")
        other._setup = Slot("base", None, "morph")
        other._setup.slot = 1
        self.animator.edit_weight_based([0.5], name_prefix="a")
        other.edit_weight_based([0.5], name_prefix="b")
        self.assertEqual(self.host.tags["b_w500"]["slot"], 1)
        self.assertEqual(self.weights(), [0.5])
        self.assertEqual([t.mesh for t, _n in other.tween_topology()[1]], ["b_w500"])

    def test_a_tween_is_held_to_what_the_morph_moves(self):
        """A smooth on top of the morph gives the base more vertices than it moves."""
        self.bound()
        self.host.meshes["base moved"] = (8, 6)
        self.host.meshes["base"] = (26, 24)
        self.host.meshes["ib"] = (8, 6)
        self.host.tags["ib"] = {
            "isInbetweenTarget": True,
            "inbetweenWeight": 0.5,
            "baseMesh": "base",
            PureBlendshapeHost.MORPH_TAG: "morph",
        }
        self.assertEqual(self.animator.tween_topology()[0], 8)
        self.assertTrue(self.animator.diagnose_topology_issues())
        self.assertTrue(self.animator.finalize_for_export())
        self.assertTrue(self.animator.create("base", "target"))

    def test_a_frame_is_the_weight_its_keys_give_it(self):
        self.bound(1, 101)
        made = self.animator.edit_frame_based([31, 1, 101, 200], target_frame=51)
        self.assertEqual(
            [(t.weight, t.target_frame) for t in made], [(0.5, 51), (0.3, 31)]
        )
        self.assertEqual(
            self.host.made,
            ("tween_f31_w300", 0.3, BlendshapeAnimatorBase.TWEEN_GROUP, 31),
        )

    def test_a_frame_needs_keys_to_stand_between(self):
        self.bound()
        self.host.frames.clear()
        self.assertEqual(self.animator.edit_frame_based([51]), [])

    def test_a_tween_the_host_cannot_make_does_not_stop_the_batch(self):
        self.host.refuse = {"morph_ib_w500"}
        made = self.bound().edit_weight_based([0.5, 0.7])
        self.assertEqual([t.weight for t in made], [0.7])

    def test_a_mesh_half_tagged_is_no_tween(self):
        self.bound().edit_weight_based([0.5])
        self.host.meshes["stray"] = (8, 6)
        self.host.tags["stray"] = {"isInbetweenTarget": True}
        self.host.meshes["off"] = (8, 6)
        self.host.tags["off"] = {
            **self.host.tags["morph_ib_w500"],
            "isInbetweenTarget": False,
        }
        self.assertEqual(self.weights(), [0.5])

    def test_the_topology_lists_each_tween_by_weight_with_its_vertices(self):
        self.bound().edit_weight_based([0.7, 0.3])
        self.host.meshes["morph_ib_w700"] = (9, 6)
        base, rows = self.animator.tween_topology()
        self.assertEqual(base, 8)
        self.assertEqual([(t.weight, n) for t, n in rows], [(0.3, 8), (0.7, 9)])


class TestApply(_AnimatorCase):
    def setUp(self):
        super().setUp()
        self.tweens = self.bound().edit_weight_based([0.7, 0.3])
        self.host.steps.clear()

    def test_every_tween_applies_in_the_order_of_its_weight(self):
        results = self.animator.apply_tweens()
        self.assertEqual(self.host.applied, [["morph_ib_w300", "morph_ib_w700"]])
        self.assertEqual([s for _t, s in results], [TweenStatus.APPLIED] * 2)
        self.assertEqual([s.value for _t, s in results], ["applied"] * 2)

    def test_of_several_at_one_weight_the_last_made_counts(self):
        """In whatever order they are given; the others are told, a skip or an error."""
        again = self.copy("morph_ib_w300", "again")
        self.copy("again", "wrong")
        self.host.meshes["wrong"] = (9, 6)  # made after it, but it can never count
        for tweens in (None, [again, *self.tweens], [*self.tweens, again, again]):
            with self.subTest(tweens=tweens):
                self.host.applied.clear()
                results = self.animator.apply_tweens(tweens)
                self.assertEqual(self.host.applied, [["again", "morph_ib_w700"]])
                told = {t.mesh: s.value for t, s in results}
                self.assertEqual(told.pop("wrong", "error"), "error")
                self.assertEqual(
                    told,
                    {
                        "morph_ib_w300": "skipped_duplicate",
                        "again": "applied",
                        "morph_ib_w700": "applied",
                    },
                )
                self.assertEqual(self.left()["morph_ib_w300"], "skipped_duplicate")
        with self.assertLogs(self.animator.logger, "WARNING") as said:
            results = self.animator.apply_tweens(skip_duplicates=False)
        self.assertEqual(
            {t.mesh for t, s in results if s is TweenStatus.ERROR},
            {"morph_ib_w300", "wrong"},
        )
        (told,) = [line for line in said.output if "made last" in line]
        self.assertIn("again, made last, counts at weight 0.300, not morph_ib_w300: what was sculpted there is in no morph", told)
        self.assertIn("weights of their own ('inbetweenWeight') and apply again", told)

    def test_the_shapes_the_host_kept_are_told_till_the_next_edit(self):
        """Another took their place, and the file does not say they were its own."""
        for edit in (self.animator.apply_tweens, self.animator.finalize_for_export):
            self.host.displaced = ["morph_tween_w300_before"]
            edit()
            self.assertEqual(self.animator.displaced, ["morph_tween_w300_before"])
            self.host.displaced = []
            self.animator.cleanup_topology_mismatches(apply_valid_only=False)
            self.assertEqual(self.animator.displaced, [])

    def test_what_the_host_says_of_the_morph_is_logged_and_told_till_the_next_edit(self):
        """At a load too, and of an edit with no tween, which may put the morph right."""
        for tweens in ("there", "none"):
            for edit in ("apply_tweens", "finalize_for_export"):
                with self.subTest(tweens=tweens, edit=edit):
                    self.setUp()
                    if tweens == "none":
                        self.animator.delete_tweens(self.tweens)
                    self.host.remarks = ["'morph' had no driver"]
                    with self.assertLogs(self.animator.logger, "WARNING") as said:
                        getattr(self.animator, edit)()
                    self.assertEqual(self.animator.remarks, ["'morph' had no driver"])
                    self.assertEqual(str(said.output).count("had no driver"), 1)
                    self.assertEqual(self.host.mended, int(tweens == "none"))
                    self.animator.cleanup_topology_mismatches(apply_valid_only=False)
                    self.assertEqual(self.animator.remarks, [])
        with self.assertLogs(self.animator.logger, "WARNING") as said:
            loaded = type(self.animator).from_existing("base")
        self.assertEqual(loaded.remarks, ["'morph' had no driver"])
        self.assertIn("had no driver", str(said.output))
        self.host.flawed, self.host.mended = "it plays wrong", 0
        self.animator.apply_tweens()
        self.assertEqual((self.host.mended, self.animator.remarks), (0, []))

    def test_one_given_twice_is_applied_and_told_once(self):
        results = self.animator.apply_tweens([self.tweens[0]] * 2)
        self.assertEqual(self.host.applied, [["morph_ib_w700"]])
        self.assertEqual([s.value for _t, s in results], ["applied"])

    def test_every_status_is_kept_the_filtered_ones_too(self):
        self.host.meshes["morph_ib_w300"] = (9, 6)
        self.animator.apply_tweens(validate_topology=True)
        self.assertEqual(
            {t.mesh: s.value for t, s in self.animator.results},
            {"morph_ib_w300": "error", "morph_ib_w700": "applied"},
        )

    def test_without_a_setup_the_last_account_is_closed(self):
        for edit in ("apply_tweens", "cleanup_topology_mismatches", "finalize_for_export"):
            with self.subTest(edit=edit):
                self.setUp()
                self.host.meshes["morph_ib_w300"] = (9, 6)
                getattr(self.animator, edit)()
                self.assertEqual(self.left(), {"morph_ib_w300": "error"})
                del self.host.meshes["base"]
                getattr(self.animator, edit)()
                self.assertEqual(self.animator.results, [])
                self.assertEqual(self.left(), {})

    def test_one_given_alone_counts_whatever_else_is_at_its_weight(self):
        self.copy("morph_ib_w300", "again")
        ((tween, status),) = self.animator.apply_tweens(self.tweens[1:])
        self.assertEqual((tween.mesh, status.value), ("morph_ib_w300", "applied"))
        self.assertEqual(self.animator.unapplied, [])

    def test_a_mismatch_is_never_applied_and_is_an_error_unless_filtered(self):
        self.host.meshes["morph_ib_w300"] = (9, 6)
        results = self.animator.apply_tweens()
        self.assertEqual(
            [s for _t, s in results], [TweenStatus.ERROR, TweenStatus.APPLIED]
        )
        self.assertEqual(self.host.applied, [["morph_ib_w700"]])
        self.assertEqual([t.weight for t in self.animator.edit_apply_tweens()], [0.7])
        results = self.animator.apply_tweens(validate_topology=True)
        self.assertEqual([t.weight for t, _s in results], [0.7])
        self.assertEqual(self.left(), {"morph_ib_w300": "error"})

    def test_a_tween_whose_mesh_is_gone_is_left_out(self):
        del self.host.meshes["morph_ib_w300"]
        self.assertEqual(
            [t.weight for t, _s in self.animator.apply_tweens(self.tweens)], [0.7]
        )

    def test_none_to_apply_asks_nothing_of_the_host(self):
        self.animator.delete_tweens(self.tweens)
        self.assertEqual(self.animator.apply_tweens(), [])
        self.assertFalse(self.animator.apply_all_edits())
        self.assertEqual(self.host.applied, [])

    def test_delete_and_select_take_the_tweens_still_there(self):
        self.assertEqual(
            self.animator_class.select_tweens(self.tweens),
            ["morph_ib_w700", "morph_ib_w300"],
        )
        del self.host.meshes["morph_ib_w300"]
        self.assertEqual(
            self.animator_class.select_tweens(self.tweens), ["morph_ib_w700"]
        )
        self.assertEqual(self.animator.delete_tweens(self.tweens), ["morph_ib_w700"])

    def test_nothing_left_to_select_leaves_the_selection(self):
        self.animator.delete_tweens(self.tweens)
        self.host.picked = ["base"]
        self.assertEqual(self.animator_class.select_tweens(self.tweens), [])
        self.assertEqual(self.host.picked, ["base"])

    def test_each_edit_is_one_undo_step(self):
        self.animator.edit_weight_based([0.5])
        self.animator.delete_tweens(self.tweens)
        self.assertEqual(
            self.host.steps,
            ["Blendshape Animator: Add Tweens", "Blendshape Animator: Delete Tweens"],
        )


class TestFinalize(_AnimatorCase):
    def setUp(self):
        super().setUp()
        self.bound().edit_weight_based([0.3, 0.7], group_name="mine")

    def test_the_edits_apply_before_their_meshes_go(self):
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual(self.host.applied, [["morph_ib_w300", "morph_ib_w700"]])
        self.assertEqual(sorted(self.host.meshes), ["base", "target"])
        self.assertEqual(self.host.hidden, ["target"])
        self.assertEqual(self.host.cleaned, 1)
        self.assertEqual(self.animator.unapplied, [])

    def test_a_tween_that_did_not_apply_stays_in_view_and_is_told(self):
        for why in ("other vertices", "refused"):
            for delete in (True, False):
                with self.subTest(why=why, delete=delete):
                    self.setUp()
                    self.host.hidden.append("morph_ib_w300")
                    if why == "refused":
                        self.host.refuse.add("morph_ib_w300")
                    else:
                        self.host.meshes["morph_ib_w300"] = (9, 7)
                    self.assertFalse(
                        self.animator.finalize_for_export(delete_inbetween_meshes=delete)
                    )
                    self.assertIn("morph_ib_w300", self.host.meshes)
                    self.assertNotIn("morph_ib_w300", self.host.hidden)
                    self.assertEqual("morph_ib_w700" in self.host.meshes, not delete)
                    self.assertEqual(self.left(), {"morph_ib_w300": "error"})

    def test_the_log_names_the_tweens_that_stay(self):
        self.host.refuse.add("morph_ib_w300")
        with self.assertLogs(self.animator.logger, "WARNING") as said:
            self.assertFalse(self.animator.finalize_for_export())
        named = [line for line in said.output if "Not in the morph, so kept" in line]
        self.assertEqual(len(named), 1)
        self.assertIn("morph_ib_w300", named[0])
        self.assertNotIn("morph_ib_w700", named[0])

    def test_one_in_the_morph_that_cannot_be_put_away_is_named(self):
        for delete in (True, False):
            for locked in ("morph_ib_w300", "target"):
                with self.subTest(delete=delete, locked=locked):
                    self.setUp()
                    self.host.locked.add(locked)
                    with self.assertLogs(self.animator.logger, "WARNING") as said:
                        self.assertTrue(
                            self.animator.finalize_for_export(delete_inbetween_meshes=delete)
                        )
                    self.assertEqual(self.animator.unapplied, [])
                    self.assertEqual(self.animator.left_in_view, [locked])
                    self.assertIn(f"Still in view: {locked}", said.output[-1])
        self.host.locked.clear()
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual(self.animator.left_in_view, [])

    def test_a_tween_of_a_morph_that_is_gone_is_an_error_and_stays(self):
        self.host.meshes["old"] = (8, 6)
        self.host.tags["old"] = {**self.host.tags["morph_ib_w300"], "morphName": "jaw"}
        self.assertTrue(self.animator.finalize_for_export())
        self.setUp()
        self.host.meshes["old"] = (8, 6)
        self.host.tags["old"] = {**self.host.tags["morph_ib_w300"], "morphName": "jaw"}
        self.host.lost_track = ["old", "base"]  # one with no weight is no tween
        with self.assertLogs(self.animator.logger, "ERROR") as said:
            self.assertFalse(self.animator.finalize_for_export())
        self.assertTrue(all(w in said.output[0] for w in ("old", "'jaw'", "base")), said.output)
        self.assertIn("What was sculpted on it is in none", said.output[0])
        self.assertIn("write the name its morph has now in its 'morphName'", said.output[0])
        self.assertNotIn("delete", said.output[0].lower())  # it may be the only copy
        self.host.why = "may be of two"
        with self.assertLogs(self.animator.logger, "ERROR") as said:
            self.animator.apply_tweens()
        self.assertIn("old may be of two", said.output[0])
        self.assertEqual(self.left(), {"old": "error"})
        self.assertEqual(sorted(self.host.meshes), ["base", "old", "target"])
        self.assertEqual(self.host.applied, [["morph_ib_w300", "morph_ib_w700"]])
        (tween, _status), = self.animator.unapplied
        self.assertEqual([s.value for _t, s in self.animator.apply_tweens()], ["error"])
        self.assertEqual(self.animator.apply_tweens([]), [])
        self.animator.delete_tweens([tween])
        self.assertTrue(self.animator.finalize_for_export())

    def test_a_tween_whose_morph_is_a_guess_is_applied_and_kept_hidden(self):
        """Were the guess wrong, its sculpt would be nowhere else."""
        self.host.guessed["morph_ib_w300"] = "is taken for a tween of 'morph'"
        self.host.hidden.clear()
        for _again in range(2):  # and again: it trips over nothing
            with self.assertLogs(self.animator.logger, "WARNING") as said:
                self.assertTrue(self.animator.finalize_for_export())
            self.assertEqual(sorted(self.host.meshes), ["base", "morph_ib_w300", "target"])
            self.assertIn("morph_ib_w300", self.host.hidden)
            self.assertEqual(self.animator.kept, ["morph_ib_w300"])
            (kept,) = [line for line in said.output if "Kept, hidden: morph_ib_w300" in line]
            self.assertIn("a guess", kept)
            self.assertIn("the meshes are the only copies for it", kept)
            self.assertNotIn("delete", kept.lower())
            self.assertEqual((self.animator.unapplied, self.animator.left_in_view), ([], []))
        self.assertEqual(self.host.applied, [["morph_ib_w300", "morph_ib_w700"], ["morph_ib_w300"]])
        self.host.locked.add("morph_ib_w300")
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual(self.animator.left_in_view, ["morph_ib_w300"])
        self.host.locked.clear()
        for asked in ({"delete_inbetween_meshes": False}, {"cleanup_scene": False}):
            self.assertTrue(self.animator.finalize_for_export(**asked))
            self.assertEqual(self.animator.kept, [])  # none was to go
        self.host.guessed.clear()  # the person settled it
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual((sorted(self.host.meshes), self.animator.kept), (["base", "target"], []))

    def test_a_flaw_of_the_morph_itself_leaves_every_tween_out_and_no_export_whole(self):
        self.host.flawed = "'morph' plays wrong"
        with self.assertLogs(self.animator.logger, "ERROR") as said:
            self.assertFalse(self.animator.finalize_for_export())
        self.assertEqual([line for line in said.output if "'morph' plays wrong" in line], said.output)
        self.assertEqual(len(said.output), 1)
        self.assertEqual(self.host.applied, [])
        self.assertEqual(self.left(), {"morph_ib_w300": "error", "morph_ib_w700": "error"})
        self.animator.delete_tweens([t for t, _status in self.animator.unapplied])
        with self.assertLogs(self.animator.logger, "ERROR") as said:  # with no tween left too
            self.assertFalse(self.animator.finalize_for_export())
        self.assertIn("'morph' plays wrong", said.output[0])
        self.host.flawed = None
        self.assertTrue(self.animator.finalize_for_export())

    def test_a_flaw_is_told_as_the_setup_is_bound(self):
        """Before the person sculpts on: no tween is applied till it is put right."""
        self.assertIsNone(self.animator.flaw)
        self.host.flawed = "'morph' plays wrong"
        with self.assertLogs(self.animator.logger, "ERROR") as said:
            loaded = type(self.animator).from_existing("base")
        self.assertEqual(loaded.flaw, "'morph' plays wrong")
        self.assertEqual([line.split(":", 2)[2] for line in said.output], [loaded.flaw])
        self.host.flawed = None
        loaded.apply_tweens()
        self.assertIsNone(loaded.flaw)

    def test_two_at_one_weight_both_stay_until_the_person_picks(self):
        """Were the one that counts deleted, the next finalize would apply the other."""
        self.copy("morph_ib_w300", "again")
        for _again in range(2):
            self.assertFalse(self.animator.finalize_for_export())
            self.assertEqual(self.left(), {"morph_ib_w300": "skipped_duplicate"})
            self.assertEqual(self.host.applied[-1][0], "again")
        self.assertNotIn("morph_ib_w700", self.host.meshes)
        self.animator.delete_tweens([BlendshapeTween("morph_ib_w300", self.host)])
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual(sorted(self.host.meshes), ["base", "target"])

    def test_the_next_edit_starts_a_new_account(self):
        self.host.meshes["morph_ib_w300"] = (9, 7)
        self.assertFalse(self.animator.finalize_for_export())
        self.animator.delete_tweens(
            [t for t, _status in self.animator.unapplied]
        )
        self.assertEqual(self.animator.apply_tweens(), [])
        self.assertEqual(self.animator.unapplied, [])

    def test_a_target_that_cannot_be_hidden_stops_nothing(self):
        self.host.locked.add("target")
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual(sorted(self.host.meshes), ["base", "target"])
        self.assertEqual(self.host.hidden, [])

    def test_a_target_whose_shape_the_morph_has_not_stays_in_view_and_is_told(self):
        self.assertFalse(self.animator.target_differs)
        self.host.held = False
        self.assertTrue(self.animator.target_differs)
        with self.assertLogs(self.animator.logger, "WARNING") as said:
            self.assertFalse(self.animator.finalize_for_export())
        self.assertIn("target", said.output[-1])
        self.assertIn("target stays: 'morph' does not play the shape it has now", said.output[-1])
        self.assertIn("the mesh is the only copy", said.output[-1])
        self.host.holders["target"] = "other"  # names were exchanged, say
        with self.assertLogs(self.animator.logger, "WARNING") as said:
            self.assertFalse(self.animator.remove_target_for_export())
        self.assertIn("'other' has that shape", said.output[-1])
        self.assertNotIn("only copy", said.output[-1])
        self.assertEqual(self.host.hidden, [])
        self.assertEqual(self.weights(), [])  # the tweens are in the morph all the same
        self.assertEqual(self.animator.unapplied, [])
        del self.host.meshes["target"]
        self.assertFalse(self.animator.target_differs)
        self.assertTrue(self.animator.finalize_for_export())

    def test_a_target_of_nobody_knows_which_morph_is_named_where_it_may_be_this_ones(self):
        """The morph has none, or its own differs: the export is whole or not by its own."""
        self.host.nobodys, self.host.holders = ["lost", "gone"], {"lost": "other"}
        self.host.meshes["lost"] = (8, 6)
        self.assertTrue(self.animator.finalize_for_export())  # it has its own
        self.assertEqual(self.animator.unclaimed, [])
        for held, whole in ((False, False), (True, True)):
            self.host.held = held
            if held:
                del self.host.meshes["target"]
            with self.subTest(target=not held), self.assertLogs(self.animator.logger, "WARNING") as said:
                self.assertEqual(self.animator.finalize_for_export(), whole)
                self.assertEqual(self.animator.unclaimed, ["lost"])
                self.assertNotIn("lost", self.host.hidden)
                self.assertIn("lost is what a morph of base was made to, and nothing says which", said.output[-1])
                self.assertIn("'other' has that shape", said.output[-1])
        self.host.nobodys = []
        self.assertTrue(self.animator.finalize_for_export())
        self.assertEqual(self.animator.unclaimed, [])

    def test_a_guess_is_told_of_each_tween_asked(self):
        """What the morph has says nothing then: it may be another that lacks the shape."""
        tweens = self.animator._tweens()
        self.assertEqual(self.animator.guessed(tweens), [False, False])
        self.host.guessed["morph_ib_w700"] = "is taken for a tween of 'morph'"
        self.assertEqual(self.animator.guessed(tweens), [False, True])
        self.assertEqual(self.animator.guessed([]), [])
        self.assertEqual(type(self.animator)().guessed(tweens), [False, False])

    def test_a_tween_that_goes_with_another_stops_nothing(self):
        self.host.meshes["morph_ib_w300"] = (9, 7)
        delete = self.host.delete
        self.host.delete = lambda objs: delete([*objs, "morph_ib_w300"])
        self.assertFalse(self.animator.finalize_for_export())
        self.assertEqual(sorted(self.host.meshes), ["base", "target"])

    def test_kept_tweens_are_hidden_and_no_other_setups(self):
        self.host.meshes["theirs"] = (8, 6)
        self.host.tags["theirs"] = {**self.host.tags["morph_ib_w300"], "baseMesh": "b2"}
        self.animator.finalize_for_export(
            hide_target_mesh=False,
            delete_inbetween_meshes=False,
            delete_construction_history=False,
        )
        self.assertEqual(self.host.hidden, ["morph_ib_w300", "morph_ib_w700"])
        self.assertEqual(self.host.cleaned, 0)

    def test_the_scene_can_be_left_as_it_is(self):
        self.animator.finalize_for_export(cleanup_scene=False)
        self.assertEqual(self.host.hidden, [])
        self.assertIn("morph_ib_w300", self.host.meshes)

    def test_a_morph_that_cannot_be_set_is_a_warning(self):
        def refuse(_setup, _weight):
            raise RuntimeError("locked")

        self.host.try_weight = refuse
        self.assertTrue(self.animator.finalize_for_export())

    def test_the_target_goes_and_the_setup_stays(self):
        self.assertTrue(self.animator.remove_target_for_export())
        self.assertNotIn("target", self.host.meshes)
        self.assertIsNone(self.animator.target_mesh)
        self.assertTrue(self.animator.has_setup())
        self.assertTrue(self.animator.remove_target_for_export())  # already clean
        self.host.meshes["target"] = (8, 6)  # undone
        self.assertEqual(self.animator.target_mesh, "target")

    def test_a_target_whose_shape_the_morph_has_not_stays(self):
        self.host.held = False
        self.assertFalse(self.animator.remove_target_for_export())
        self.assertIn("target", self.host.meshes)
        self.assertEqual(self.animator.target_mesh, "target")

    def test_a_target_the_host_cannot_delete_is_still_the_setups(self):
        self.host.locked.add("target")
        self.assertFalse(self.animator.remove_target_for_export())
        self.assertEqual(self.animator.target_mesh, "target")

    def test_a_target_deleted_by_hand_leaves_nothing_to_remove(self):
        del self.host.meshes["target"]
        self.assertTrue(self.animator.remove_target_for_export())
        self.assertTrue(self.animator.finalize_for_export())


class TestTopology(_AnimatorCase):
    def setUp(self):
        super().setUp()
        self.bound().edit_weight_based([0.3, 0.7])

    def test_matching_meshes_are_no_issue(self):
        self.assertTrue(self.animator.diagnose_topology_issues())
        self.assertTrue(self.animator.cleanup_topology_mismatches())
        self.assertEqual(self.weights(), [0.3, 0.7])
        self.assertEqual(self.host.hidden, [])

    def test_a_mismatched_tween_is_found_and_the_rest_applied(self):
        """It may be sculpted, and the morph has nothing of it: it goes only when the
        person says so."""
        self.host.meshes["morph_ib_w300"] = (9, 7)
        self.assertFalse(self.animator.diagnose_topology_issues())
        self.assertTrue(self.animator.cleanup_topology_mismatches())
        self.assertEqual(self.host.applied, [["morph_ib_w700"]])
        self.assertEqual(self.weights(), [0.3, 0.7])
        self.assertEqual(self.left(), {"morph_ib_w300": "error"})
        self.assertTrue(
            self.animator.cleanup_topology_mismatches(delete_mismatched=True)
        )
        self.assertEqual(self.weights(), [0.7])
        self.assertEqual(self.left(), {})

    def test_a_cleanup_tells_of_every_tween_it_looked_at(self):
        self.copy("morph_ib_w700", "again")
        self.host.meshes["morph_ib_w300"] = (9, 7)
        self.assertTrue(self.animator.cleanup_topology_mismatches())
        self.assertEqual(
            {t.mesh: s.value for t, s in self.animator.results},
            {
                "morph_ib_w300": "error",
                "again": "applied",
                "morph_ib_w700": "skipped_duplicate",
            },
        )
        self.assertEqual(
            self.left(),
            {"morph_ib_w300": "error", "morph_ib_w700": "skipped_duplicate"},
        )

    def test_each_half_of_the_cleanup_can_be_left_out(self):
        self.host.meshes["morph_ib_w300"] = (9, 7)
        self.host.meshes["target"] = (9, 7)
        self.animator.cleanup_topology_mismatches(
            delete_mismatched=False, apply_valid_only=False
        )
        self.assertEqual(self.host.applied, [])
        self.assertEqual(self.weights(), [0.3, 0.7])
        self.assertEqual(self.animator.target_mesh, "target")

    def test_a_mismatched_target_is_hidden_and_let_go(self):
        self.host.meshes["target"] = (9, 7)
        for tweens in (True, False):
            with self.subTest(tweens=tweens):
                self.animator._setup.target = "target"
                if not tweens:
                    self.animator.delete_tweens(
                        [t for t, _n in self.animator.tween_topology()[1]]
                    )
                self.assertTrue(self.animator.cleanup_topology_mismatches())
                self.assertEqual(self.animator.target_mesh, "target")
                self.assertTrue(
                    self.animator.cleanup_topology_mismatches(delete_mismatched=True)
                )
                self.assertIsNone(self.animator.target_mesh)
                self.assertEqual(self.host.hidden.pop(), "target")
                self.assertTrue(self.animator.has_setup())

    def test_a_setup_with_no_target_is_checked_all_the_same(self):
        self.animator.remove_target_for_export()
        self.assertTrue(self.animator.diagnose_topology_issues())
        self.assertTrue(self.animator.cleanup_topology_mismatches())


class TestRecoverAnimation(_AnimatorCase):
    def test_keys_still_there_are_kept(self):
        self.assertIsNone(self.animator.frame_range())
        self.assertTrue(self.bound(5, 25).recover_animation())
        self.assertEqual(self.host.frames, {"morph": [5, 25]})
        self.assertEqual(self.animator.frame_range(), (5, 25))

    def test_two_tweens_made_at_frames_give_the_range_back(self):
        """Each holds a frame and the weight it had there: one line, whose ends
        are the keys lost."""
        for start, end in ((1, 101), (-10, 10), (0, 300)):
            with self.subTest(range=(start, end)):
                self.setUp()
                self.bound(start, end)
                third = (end - start) // 3
                self.animator.edit_frame_based([start + third, end - third, start + 1])
                self.host.frames.clear()
                self.assertIsNone(self.animator.frame_range())
                self.assertEqual(self.animator.remembered_range(), (start, end, 0))
                self.assertTrue(self.animator.recover_animation())
                self.assertEqual(self.host.frames, {"morph": [start, end]})

    def test_tweens_that_stand_close_say_how_far_off_they_may_be(self):
        """A weight is rounded to a thousandth, and the closer two of them stand the
        more that turns the line through them."""
        for (start, end), frames in (
            ((5500, 5800), (5600, 5601)),
            ((1, 1000), (500, 502)),
            ((1, 1000), (100, 900)),
            ((1, 300), (100, 140)),
        ):
            with self.subTest(range=(start, end), frames=frames):
                self.setUp()
                self.bound(start, end).edit_frame_based(frames)
                self.host.frames.clear()
                first, last, off = self.animator.remembered_range()
                self.assertGreater(off, 0)
                self.assertLessEqual(max(abs(first - start), abs(last - end)), off)
                with self.assertLogs(self.animator.logger, "WARNING") as said:
                    self.assertTrue(self.animator.recover_animation())
                self.assertIn(f"{off} frame", said.output[-1])

    def test_a_tween_beside_a_taken_weight_remembers_the_frame_it_got(self):
        """Its weight is not the one the frame asked for has, and a range read from the
        two would be stated too surely."""
        for start, end in ((5500, 5800), (1, 301), (1, 1001)):
            with self.subTest(range=(start, end)):
                self.setUp()
                self.bound(start, end)
                low, high = start + 10, start + (end - start) // 2
                self.animator.edit_frame_based([low, low, high, high, high])
                self.assertEqual(len(self.weights()), 5)
                tweens = [t for t, _count in self.animator.tween_topology()[1]]
                for tween in tweens:
                    asked = low if tween.weight < 0.25 else high
                    self.assertIsInstance(tween.target_frame, int)
                    self.assertAlmostEqual(tween.target_frame, asked, delta=1)
                self.host.frames.clear()
                for kept in (tweens, tweens[1:-1], [tweens[1], tweens[-1]]):
                    for tween in tweens:
                        self.host.tags[tween.mesh]["isInbetweenTarget"] = tween in kept
                    first, last, off = self.animator.remembered_range()
                    self.assertLessEqual(max(abs(first - start), abs(last - end)), off)

    def test_two_frames_a_thousandth_apart_say_nothing(self):
        self.bound(1, 100001).edit_frame_based([500, 600])
        self.assertEqual(len(self.weights()), 2)
        self.assertIsNone(self.animator.remembered_range())

    def test_with_less_to_go_by_it_is_the_default_range(self):
        self.bound(1, 101).edit_frame_based([51])
        self.animator.edit_weight_based([0.2, 0.8])
        self.host.frames.clear()
        self.assertIsNone(self.animator.remembered_range())
        with self.assertLogs(self.animator.logger, "WARNING") as said:
            self.assertTrue(self.animator.recover_animation())
        self.assertIn("default range", said.output[-1])
        self.assertEqual(self.host.frames, {"morph": [1, 100]})

    def test_a_morph_that_took_no_keys_is_a_failure(self):
        self.bound()
        self.host.frames.clear()
        self.host.set_keys = lambda *_args: None
        with self.assertLogs(self.animator.logger, "ERROR") as said:
            self.assertFalse(self.animator.recover_animation())
        self.assertIn("took no keys", said.output[-1])

    def test_keys_the_host_cannot_set_are_a_failure(self):
        self.bound()
        self.host.frames.clear()

        def refuse(*_args):
            raise RuntimeError("morph is driven by ctrl.lift")

        self.host.set_keys = refuse
        other = self.animator_class()
        for act in (self.animator.recover_animation, lambda: other.create("base", "target")):
            with self.assertLogs(self.animator_class.logger, "ERROR") as said:
                self.assertFalse(act())
            self.assertIn("driven by ctrl.lift", said.output[-1])
        self.assertFalse(other.has_setup())


class TestLoading(_AnimatorCase):
    def test_a_setup_is_loaded_by_its_base_mesh(self):
        self.bound()
        loaded = self.animator_class.from_existing("base")
        self.assertEqual(
            (loaded.base_mesh, loaded.target_mesh, loaded.blendshape),
            ("base", "target", "morph"),
        )
        self.assertEqual(self.host.adopted, ["morph", "morph"])

    def test_a_load_tells_which_tweens_of_the_base_to_look_at(self):
        """Those of no morph, which no list has, and those of theirs by a guess."""
        self.bound().edit_weight_based([0.3, 0.7])
        self.assertEqual((self.animator.strays, self.animator.guesses), ([], []))
        self.host.tags["old"] = dict(self.host.tags["morph_ib_w300"])
        self.host.meshes["old"] = (8, 6)
        self.host.lost_track, self.host.why = ["old"], "may be of two"
        self.host.guessed["morph_ib_w700"] = "is taken for a tween of 'morph'"
        with self.assertLogs(self.animator_class.logger, "WARNING") as said:
            loaded = self.animator_class.from_existing("base")
        self.assertEqual((loaded.strays, loaded.guesses), (["old"], ["morph_ib_w700"]))
        told = [line.partition(":")[0] for line in said.output if "old may be of two" in line]
        self.assertEqual(told, ["ERROR"])
        told = [line for line in said.output if "morph_ib_w700 is taken for a tween" in line]
        self.assertEqual([line.partition(":")[0] for line in told], ["WARNING"])
        with self.assertLogs(self.animator_class.logger, "WARNING") as said:
            loaded.apply_tweens()
        self.assertFalse(any("morph_ib_w700" in line for line in said.output), said.output)

    def test_an_undo_links_the_setup_again_while_it_is_there(self):
        self.animator.relink()
        self.assertEqual(self.host.adopted, [])
        self.bound().relink()
        self.assertEqual(self.host.adopted, ["morph", "morph"])
        del self.host.meshes["base"]
        self.animator.relink()
        self.assertEqual(self.host.adopted, ["morph", "morph"])

    def test_a_tween_is_in_the_morph_while_the_host_says_so(self):
        low, high = self.bound().edit_weight_based([0.25, 0.5])
        self.assertEqual(self.animator.in_morph([low, high]), [False, False])
        self.animator.apply_tweens([high])
        self.host.asked.clear()
        self.assertEqual(self.animator.in_morph([low, high]), [False, True])
        self.assertEqual(self.host.asked, [[low.mesh, high.mesh]])  # at once
        self.assertEqual(self.animator.in_morph([]), [])
        del self.host.meshes["base"]
        self.assertEqual(self.animator.in_morph([low, high]), [False, False])

    def test_what_a_person_works_on_is_what_is_selected_or_active(self):
        worked_on = self.animator_class.worked_on
        self.assertEqual(worked_on(), [])
        self.host.picked = ["base", "target"]
        self.assertEqual(worked_on(), ["base", "target"])
        self.host.worked_on = "base"
        self.assertEqual(worked_on(), ["base", "target"])
        self.host.picked = ["target"]
        self.assertEqual(worked_on(), ["target", "base"])

    def test_the_host_tells_whose_the_tweens_are_at_once(self):
        """It may have to read the whole mesh to tell one's."""
        low, high = self.bound().edit_weight_based([0.25, 0.5])
        self.host.meshes["mine"] = (8, 6)
        self.host.told.clear()
        self.assertEqual(self.weights(), [0.25, 0.5])
        self.assertEqual(self.host.told, [[low.mesh, high.mesh]])
        self.host.told.clear()
        self.host.morphs["base"].insert(0, BlendshapeSetup("base", "mine", "other"))
        for picked, morph, told in (
            (["base", high.mesh], "morph", [[high.mesh]]),
            (["base", "mine"], "other", []),
        ):
            self.host.picked = picked
            self.assertEqual(self.animator_class.from_existing().blendshape, morph)
            self.assertEqual(self.host.told, told)
            self.host.told.clear()

    def test_a_mesh_with_none_or_no_mesh_loads_nothing(self):
        self.assertIsNone(self.animator_class.from_existing("target"))
        self.assertIsNone(self.animator_class.from_existing("gone"))
        self.assertIsNone(self.animator_class.from_existing())

    def test_the_selection_loads_its_first_base(self):
        self.bound()
        self.host.picked = ["target", "base"]
        self.assertEqual(self.animator_class.selected_base(), "base")
        self.assertEqual(self.animator_class.from_existing().base_mesh, "base")
        self.host.picked = ["target"]
        self.assertIsNone(self.animator_class.selected_base())

    def test_no_target_is_looked_for_where_no_mesh_is_named(self):
        """A host may have to read a mesh to tell one, and a base may have hundreds."""
        asked = []

        class Setup(BlendshapeSetup):
            @property
            def target(self):
                asked.append(self.morph)
                return "target"

            @target.setter
            def target(self, target):
                pass

        self.host.morphs["base"] = [Setup("base", None, name) for name in ("a", "b", "c")]
        loaded = self.animator_class.from_existing("base")
        self.assertEqual((loaded.blendshape, set(asked)), ("a", {"a"}))
        self.host.picked = ["base"]
        self.assertEqual((self.animator_class.from_existing().blendshape, set(asked)), ("a", {"a"}))
        self.assertEqual(self.animator_class.from_existing("base", "target").blendshape, "a")

    def test_of_several_setups_the_target_or_a_tween_says_which(self):
        self.bound()
        second = self.animator_class()
        self.host.meshes.update(other=(8, 6), stray=(8, 6))
        self.assertTrue(second.create("base", "other", name="smile"))
        (tween,) = second.edit_weight_based([0.5])
        load = self.animator_class.from_existing
        self.assertEqual(load("base").blendshape, "morph")
        self.assertIsNone(load("base", "stray"))
        self.assertIsNone(load("base", "gone"))
        for says in ("other", tween.mesh):
            with self.subTest(says=says):
                self.assertEqual(load("base", says).blendshape, "smile")
                for self.host.picked in (["base", says], [says, "base"]):
                    self.assertEqual(load().blendshape, "smile")
        self.host.picked = ["base", "stray"]
        self.assertEqual(load().blendshape, "morph")


class TestBasicWorkflow(_AnimatorCase):
    def test_it_makes_three_tweens_to_sculpt(self):
        self.animator = self.animator_class.basic_workflow(
            "base", "target", frame_range=(5, 25)
        )
        self.assertEqual(self.host.frames, {"morph": [5, 25]})
        self.assertEqual(self.weights(), [0.25, 0.5, 0.75])
        self.assertEqual(self.host.applied, [])

    def test_meshes_already_sculpted_are_spread_and_applied(self):
        self.host.meshes.update(a=(8, 6), b=(8, 6), wrong=(9, 6))
        self.animator = self.animator_class.basic_workflow(
            "base", "target", inbetween_meshes=["a", "wrong", "b", "gone"]
        )
        self.assertEqual(self.weights(), [0.2, 0.6])
        self.assertEqual(self.host.applied, [["a", "b"]])
        # a cleanup may delete a mismatched tween, so a mesh that is none is not marked
        self.assertEqual(sorted(self.host.tags), ["a", "b"])

    def test_a_range_that_is_no_pair_or_a_create_that_fails_gives_nothing(self):
        workflow = self.animator_class.basic_workflow
        self.assertIsNone(workflow("base", "target", frame_range=(1, 2, 3)))
        self.assertIsNone(workflow("base", "gone"))


class TestTheHostSeam(BaseTestCase):
    def test_the_pure_host_satisfies_the_seam(self):
        self.assertIsInstance(PureBlendshapeHost(), BlendshapeHost)

    def test_an_animator_with_no_host_finds_and_changes_nothing(self):
        class Animator(BlendshapeAnimatorBase):
            pass

        Animator.logger.setLevel("CRITICAL")
        animator = Animator()
        self.assertFalse(animator.create("base", "target"))
        self.assertFalse(animator.create())
        self.assertIsNone(Animator.selected_base())
        self.assertIsNone(Animator.from_existing("base"))
        self.assertEqual(Animator.select_tweens([]), [])


if __name__ == "__main__":
    unittest.main()

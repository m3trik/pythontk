# !/usr/bin/python
# coding=utf-8
"""``Trial``: tools broken on purpose are each caught, with the fewest conditions that show it."""

import itertools
import unittest
from unittest import mock

import pythontk as ptk
from pythontk.testing import PureTrialHost, Trial, TrialHost
from pythontk.testing._trial_stage import Conditions


class _Host(PureTrialHost):
    """The host whose scene a test's tools reach."""

    now = None

    def __init__(self):
        super().__init__()
        _Host.now = self

    def build(self, scene):
        self.built = dict(scene)
        return super().build(scene)


class _Trial(Trial):
    HOST = _Host


def move(names, by=1.0):
    """A sound tool: moves what it is given by a length in centimeters, whatever the unit."""
    host = _Host.now
    for name in names:
        if name not in host.objects:
            raise ValueError(f"There is no {name}.")
        host.objects[name]["at"][0] += by / host._CM[host.unit]


class TestTrial(unittest.TestCase):
    def run_trial(self, tool, **kwargs):
        return _Trial(tool, **kwargs).run()

    def assertFaults(self, report, *expected):
        """The report's faults, each as its question and where it shows."""
        self.assertEqual(
            sorted((i.code[6:], i.location) for i in report.issues if i.severity == "error"), sorted(expected), str(report)
        )
        self.assertEqual(report.ok, not expected)

    # --- what is no fault
    def test_what_an_undo_rounds_is_no_fault_and_more_is(self):
        """Read rounded, a number at the edge of a digit told a dense mesh's undo as a fault.
        Fixed: 2026-12-23
        """
        import numpy as np

        class Rounding(_Host):
            left = 0.0

            def build(self, scene):
                self.left = 0.0
                return super().build(scene)

            def read(self):
                found = {k: np.array(v) if k[0] == "points" else v for k, v in super().read().items()}
                return {**found, ("object", "box"): (np.array([0.0005 + self.left]), "free")}

        for leaves, faults in ((1e-6, []), (0.01, ["a plain scene"])):

            def tool(names):
                _Host.now.left = leaves

            with mock.patch.object(_Trial, "HOST", Rounding):
                report = _Trial(tool).run()
            self.assertEqual([i.location for i in report.issues if i.code == "trial.undo"], faults, str(report))

    def test_a_sound_tool_and_one_that_does_nothing_have_no_fault(self):
        self.assertFaults(self.run_trial(move))
        self.assertFaults(self.run_trial(lambda names: None, keeps=["shape"]))

    def test_a_said_refusal_is_a_fault_only_where_the_objects_are_there(self):
        def picky(names):
            if not names:
                raise ValueError("Give it an object.")
            move(names)

        self.assertFaults(self.run_trial(picky))

        def refuses(names):
            if any(_Host.now.objects.get(n, {}).get("locked") for n in names):
                raise ValueError("It is locked.")
            move(names)

        self.assertFaults(self.run_trial(refuses), ("raised", "held=locked"))

    def test_a_host_that_settles_or_stirs_by_itself_is_no_tools_fault(self):
        class Restless(_Host):
            """Its bystander comes back from the first undo elsewhere, and its clock never does."""

            def undo(self):
                super().undo()
                self.objects["bystander"]["at"][1] = 5.0
                self.ticks = getattr(self, "ticks", 0) + 1

            def read(self):
                return {**super().read(), ("clock", "clock"): getattr(self, "ticks", 0)}

        class Tried(Trial):
            HOST = Restless

        self.assertTrue(Tried(move).run().ok)

    # --- broken on purpose
    def test_it_raises(self):
        def tool(names):
            for name in names:
                if name not in _Host.now.objects:
                    raise KeyError(name)
            move(names)

        self.assertFaults(self.run_trial(tool), ("raised", "given=a name that is gone"))

    def test_it_changes_what_it_was_not_given(self):
        def tool(names):
            move(names)
            if len(names) == 2:
                _Host.now.objects["bystander"]["at"][2] += 1

        report = self.run_trial(tool)
        self.assertFaults(report, ("others", "count=two"))
        self.assertIn("bystander (object)", report.issues[0].message)

    def test_it_loses_what_it_was_not_given(self):
        def tool(names):
            _Host.now.objects.pop("other|box", None)

        self.assertFaults(self.run_trial(tool), ("others", "name=same name"))

    def test_it_escapes_undo(self):
        def tool(names):
            move(names)
            host = _Host.now
            if "twin" in host.objects:
                for step in host.steps:
                    step["left"] = {"at": [0, 0, 0], "points": [], "locked": False}

        report = self.run_trial(tool)
        self.assertFaults(report, ("undo", "data=shared"))
        self.assertIn("left (object)", report.issues[0].message)

    def test_it_bends_the_shape(self):
        def tool(names):
            for name in names:
                if name in _Host.now.objects and _Host.now.objects[name]["locked"]:
                    _Host.now.objects[name]["points"][0][1] -= 1

        self.assertFaults(self.run_trial(tool))
        self.assertFaults(self.run_trial(tool, keeps=["shape"]), ("shape", "held=locked"))

    def test_a_check_is_held_to_the_limits_given_with_it(self):
        def nudge(objects):
            by = 0.01 / _Host._CM[_Host.now.unit]
            for name in objects:
                if name in _Host.now.objects:
                    _Host.now.objects[name]["points"] = [[x + by, y, z] for x, y, z in _Host.now.objects[name]["points"]]

        self.assertIn("trial.shape", {issue.code for issue in _Trial(nudge, keeps=["shape"]).run().issues})
        self.assertIn("trial.shape", {issue.code for issue in _Trial(nudge, keeps={"shape": ptk.ShapeLimits(stray=0.5)}).run().issues})
        self.assertEqual(_Trial(nudge, keeps={"shape": ptk.ShapeLimits(stray=0.6)}).run().issues, [])
        with self.assertRaisesRegex(ValueError, "keeps: 'color'"):
            _Trial(nudge, keeps={"color": 1})

    def test_what_is_lost_in_a_plain_scene_is_asked_no_more(self):
        """A check can take a second: a tool that always bends is not measured in every scene."""
        asked = []

        class Counting(_Host):
            def __init__(self):
                super().__init__()
                self.CHECKS = {"shape": lambda given, limits: asked.append(given) or (lambda: ["bent"])}

        class Tried(Trial):
            HOST = Counting

        report = Tried(move, keeps=["shape"]).run()
        self.assertFaults(report, ("shape", "a plain scene"))
        self.assertLess(len(asked), report.runs / 2)

    def test_it_works_in_the_wrong_unit(self):
        def tool(names):
            for name in names:
                if name in _Host.now.objects:
                    _Host.now.objects[name]["at"][0] += 1

        report = self.run_trial(tool)
        self.assertFaults(report, ("alike", "unit=m"))
        self.assertIn("points are elsewhere", report.issues[0].message)
        self.assertFaults(self.run_trial(tool, depends=["unit"]))

    def test_every_pair_of_conditions_that_breaks_a_tool_is_named(self):
        host = _Host()
        named = [(n, v) for n, values in host.CONDITIONS.items() for v in values[1:]]
        for a, b in itertools.combinations(named, 2):
            both = dict([a, b])
            if a[0] == b[0] or Conditions(host).why_not(both):
                continue

            def tool(names):
                if both.items() <= _Host.now.built.items():
                    raise RuntimeError("both")

            with self.subTest(both):
                self.assertFaults(self.run_trial(tool), ("raised", ", ".join(f"{n}={v}" for n, v in both.items())))

    def test_a_fault_hidden_behind_another_is_found(self):
        def tool(names):
            host = _Host.now
            if any(host.objects.get(n, {}).get("locked") for n in names):
                raise RuntimeError("locked")
            if host.unit == "m":
                raise RuntimeError("meters")

        self.assertFaults(self.run_trial(tool), ("raised", "held=locked"), ("raised", "unit=m"))

    def test_two_faults_that_share_a_condition_are_both_found(self):
        """Made plain, the shared one took the other fault with it."""
        host = _Host()
        named = [(n, v) for n, values in host.CONDITIONS.items() for v in values[1:]]
        pairs = [
            dict(pair)
            for pair in itertools.combinations(named, 2)
            if pair[0][0] != pair[1][0] and not Conditions(host).why_not(dict(pair))
        ]
        for one, other in itertools.combinations(pairs, 2):

            def tool(names):
                for both in (one, other):
                    if both.items() <= _Host.now.built.items():
                        raise RuntimeError(str(both))

            with self.subTest(one=one, other=other):
                want = [("raised", ", ".join(f"{n}={v}" for n, v in both.items())) for both in (one, other)]
                self.assertFaults(self.run_trial(tool), *want)

    def test_a_fault_behind_one_that_shares_its_scene_with_a_third_is_found(self):
        """Only the condition that raises made plain shows the bend; with one of each fault's, never."""

        def tool(names):
            host = _Host.now
            if host.built["data"] == "shared":
                host.objects["bystander"]["at"][1] += 1
            if host.built["held"] == "locked":
                raise RuntimeError("locked")
            if host.built["data"] == "shared" and host.built["count"] == "two":
                host.objects["box"]["points"][0][1] -= 1

        want = [("raised", "held=locked"), ("others", "data=shared"), ("shape", "data=shared, count=two")]
        self.assertFaults(self.run_trial(tool, keeps=["shape"]), *want)

    def test_a_tool_broken_nearly_everywhere_is_told_of_in_few_causes(self):
        host = _Host()

        def tool(names):
            odd = [n for n, values in host.CONDITIONS.items() if _Host.now.built[n] != values[0]]
            if len(odd) > 1:
                raise RuntimeError("two of them")

        report = self.run_trial(tool)
        self.assertEqual(len(report.issues), 13)
        self.assertIn("not looked for", str(report))
        known = [("raised", dict(part.split("=") for part in i.location.split(", ")), "old") for i in report.issues if "=" in i.location]
        self.assertFalse(self.run_trial(tool, known=known).ok)

    def test_a_copy_made_only_in_one_unit_is_a_difference(self):
        def tool(names):
            move(names)
            if _Host.now.unit == "cm":
                for i in range(2):
                    _Host.now.objects[f"copy{i}"] = dict(_Host.now.objects["box"])

        self.assertFaults(self.run_trial(tool), ("alike", "unit=m"))

    # --- options
    def test_an_option_that_breaks_with_a_condition_is_named(self):
        def tool(names, axis, weld, reach):
            self.assertEqual(reach, 3)
            if axis == "z" and weld and _Host.now.objects.get("box", {}).get("locked"):
                raise RuntimeError("no")
            move(names)

        options = {"axis": ["x", "y", "z"], "weld": [False, True], "reach": 3}

        def two(names, axis, weld, reach):
            tool(names, axis, axis == "z", reach)

        self.assertFaults(self.run_trial(two, options=options), ("raised", "held=locked, axis=z"))

    def test_an_option_wrong_in_another_unit_is_named(self):
        def tool(names, pivot):
            for name in names:
                if name in _Host.now.objects:
                    held = _Host.now.objects[name]
                    held["at"][0] += held["at"][0] if pivot == "world" else held["at"][0] and 1

        self.assertFaults(self.run_trial(tool, options={"pivot": ["world", "object"]}), ("alike", "unit=m, pivot=object"))

    def test_every_two_options_meet_where_nothing_should_differ(self):
        def tool(names, axis, pivot):
            move(names, 1 if (axis, pivot) != ("x", "world") else _Host._CM[_Host.now.unit])

        options = {"axis": ["x", "z"], "pivot": ["object", "world"]}
        self.assertFaults(self.run_trial(tool, options=options), ("alike", "unit=m, pivot=world"))

    def test_a_fault_met_beside_a_difference_is_told_too(self):
        def tool(names, axis):
            if axis == "z" and _Host.now.unit == "m" and _Host.now.built["scale"] == "mirrored":
                raise RuntimeError("no")
            move(names, _Host._CM[_Host.now.unit] if axis == "x" else 1)

        report = self.run_trial(tool, options={"axis": ["x", "z"]})
        self.assertIn(("raised", "scale=mirrored, unit=m, axis=z"), [(i.code[6:], i.location) for i in report.issues])

    def test_an_option_named_as_a_condition_is_told_apart_from_it(self):
        def tool(names, unit, count):
            if _Host.now.unit == "m" and unit == "b" or _Host.now.built["count"] == "two":
                raise RuntimeError("no")

        report = self.run_trial(tool, options={"unit": ["a", "b"], "count": [1, 3]})
        self.assertFaults(report, ("raised", "count=two"), ("raised", "unit=m, option unit=b"))
        known = [("raised", {"count": "two"}, "a"), ("raised", {"unit": "m", "option unit": "b"}, "b")]
        self.assertTrue(self.run_trial(tool, options={"unit": ["a", "b"], "count": [1, 3]}, known=known).ok)

    def test_an_option_can_be_an_array(self):
        import numpy as np

        def tool(names, by):
            if by[0] and _Host.now.built["held"] == "locked":
                raise RuntimeError("no")

        report = self.run_trial(tool, options={"by": [np.zeros(3), np.ones(3)]})
        self.assertFaults(report, ("raised", "held=locked, by=[1. 1. 1.]"))
        with self.assertRaisesRegex(ValueError, "axis"):
            _Trial(move, options={"axis": []})

    # --- what is known, and what is the host's own
    def test_the_hosts_own_fault_and_a_known_one_are_told_apart(self):
        def tool(names):
            if any(_Host.now.objects.get(n, {}).get("locked") for n in names):
                raise RuntimeError("Command error")
            move(names)

        report = self.run_trial(tool, like=tool)
        self.assertTrue(report.ok)
        self.assertIn("the host's own command does too", report.issues[0].message)
        self.assertFaults(self.run_trial(tool, like=move), ("raised", "held=locked"))
        report = self.run_trial(tool, known=[("raised", {"held": "locked"}, "it says so")])
        self.assertTrue(report.ok)
        self.assertIn("it says so", report.issues[0].message)

    def test_a_known_fault_hides_no_other(self):
        def tool(names):
            built = _Host.now.built
            if built["held"] == "locked" and built["unit"] == "m":
                raise KeyError("new")

        known = [("raised", {"held": "locked"}, "old")]
        report = self.run_trial(tool, known=known)
        self.assertFaults(report, ("raised", "held=locked"), ("raised", "held=locked, unit=m"))

        def both(names):
            tool(names)
            if _Host.now.built["held"] == "locked":
                raise RuntimeError("old")

        self.assertFaults(self.run_trial(both, known=known), ("raised", "held=locked, unit=m"))

    def test_a_known_fault_hides_nothing_that_goes_wrong_beside_it(self):
        """A second error of its type, another object gone: each passed as the known one.
        Fixed: 2026-12-24
        """
        def locked():
            return _Host.now.built["held"] == "locked"

        def raises(names):
            if locked():
                raise RuntimeError(f"{names[0]} has no {'unit' if _Host.now.unit == 'm' else 'key'} at {len(names)}")

        known = [("raised", {"held": "locked"}, "old")]
        self.assertFaults(self.run_trial(raises, known=known), ("raised", "held=locked, unit=m"))
        # The same words of other objects, and of more of them, are the same fault.
        def listed(names):
            return raises([", ".join(names)] * len(names))
        self.assertFaults(self.run_trial(listed, known=known), ("raised", "held=locked, unit=m"))

        def stirs(everywhere):
            def tool(names):
                move(names)
                if everywhere or locked():
                    _Host.now.objects["bystander"]["at"][1] += 1
                    _Host.now.objects.pop("other|box", None)

            return tool

        report = self.run_trial(stirs(False), known=[("others", {"held": "locked"}, "old")], depends=["unit"])
        self.assertFaults(report, ("others", "held=locked, name=same name"))
        new = next(i for i in report.issues if i.severity == "error")
        self.assertNotIn("bystander", new.message)
        report = self.run_trial(stirs(True), known=[("others", {}, "old")], depends=["unit"])
        self.assertFaults(report, ("others", "name=same name"))

    def test_what_is_made_for_an_object_is_known_whatever_its_name(self):
        """A host names the parts of an object after it."""

        class Named(_Host):
            CONDITIONS = {**_Host.CONDITIONS, "name": ("unique", "same name", "digits")}

            def build(self, scene):
                self.moved = False  # an undo with no tool before it leaves nothing
                given = super().build(scene)
                if scene["name"] == "digits" and "box" in given:
                    self.objects["box1"] = self.objects.pop("box")
                    given[given.index("box")] = "box1"
                return given

            def undo(self):
                super().undo()
                box = "box1" if self.built["name"] == "digits" else "box"
                if self.moved and self.built["held"] == "locked" and box in self.objects:
                    self.objects[f"{box}Orig1"] = dict(self.objects[box])

        def tool(names):
            move(names)
            _Host.now.moved = True

        with mock.patch.object(_Trial, "HOST", Named):
            report = self.run_trial(tool, known=[("undo", {"held": "locked"}, "old")])
        self.assertTrue(report.ok, report)

    def test_a_known_fault_may_be_stated_with_what_is_plain(self):
        def tool(names, axis):
            if _Host.now.built["held"] == "locked":
                raise RuntimeError("old")

        options = {"axis": ["x", "z"]}
        for where in ({"held": "locked", "axis": "x"}, {"held": "locked", "unit": "cm"}):
            report = self.run_trial(tool, options=options, known=[("raised", where, "stated")])
            self.assertTrue(report.ok, report)
        # Three at once are not promised to meet, so a stated one is looked for by itself.
        def three(names):
            if {"held": "locked", "unit": "m", "count": "two"}.items() <= _Host.now.built.items():
                raise RuntimeError("old")

        where = {"held": "locked", "unit": "m", "count": "two"}
        self.assertTrue(self.run_trial(three, known=[("raised", where, "stated")]).ok)

    def test_the_hosts_command_excuses_only_the_fault_it_has(self):
        def raises(kind):
            def tool(names):
                if _Host.now.built["held"] == "locked":
                    raise kind("no")

            return tool

        def bends(names):
            for name in names:
                if name in _Host.now.objects:
                    _Host.now.objects[name]["points"][0][1] -= 1 / _Host._CM[_Host.now.unit]

        def stirs(*others):
            def tool(names):
                for name in others:
                    _Host.now.objects[name]["at"][1] += 1

            return tool

        self.assertFaults(self.run_trial(raises(KeyError), like=raises(RuntimeError)), ("raised", "held=locked"))
        self.assertTrue(self.run_trial(bends, keeps=["shape"], like=bends).ok)
        self.assertTrue(self.run_trial(stirs("bystander"), like=stirs("bystander")).ok)
        self.assertFaults(self.run_trial(stirs("bystander"), like=move), ("others", "a plain scene"))

    def test_the_hosts_command_excuses_no_other_words(self):
        """Nearly every error of an application is of one type, and a check has more than one fault."""

        def raises(said):
            def tool(names):
                if _Host.now.built["held"] == "locked":
                    raise RuntimeError(said)

            return tool

        report = self.run_trial(raises("list index 3 out of range"), like=raises("It is locked."))
        self.assertFaults(report, ("raised", "held=locked"))
        self.assertIn("It is locked.", report.issues[0].message)
        self.assertTrue(self.run_trial(raises("row 3 is locked"), like=raises("row 14 is locked")).ok)

        def deletes(names):
            if _Host.now.built["held"] == "locked":
                del _Host.now.objects["box"]

        def nudges(names):
            if _Host.now.built["held"] == "locked":
                _Host.now.objects["box"]["points"][0][1] -= 1

        self.assertFaults(self.run_trial(deletes, keeps=["shape"], like=nudges), ("shape", "held=locked"))

    def test_a_known_difference_excuses_no_option_it_does_not_name(self):
        def tool(names, axis):
            move(names, 1 if axis == "x" else _Host._CM[_Host.now.unit])

        options, known = {"axis": ["x", "z"]}, ("alike", {"unit": "m"}, "old")
        self.assertFaults(
            self.run_trial(tool, options=options, known=[known]), ("alike", "unit=m"), ("alike", "unit=m, axis=z")
        )
        self.assertTrue(self.run_trial(tool, options=options, known=[("alike", {"unit": "m", "axis": "z"}, "old")]).ok)
        self.assertTrue(self.run_trial(tool, options=options, known=[("alike", {}, "old")]).ok)

    def test_a_known_fault_may_name_an_option_that_is_a_list_or_a_number_of_an_array(self):
        import numpy as np

        def tool(names, by):
            if _Host.now.built["held"] == "locked" and np.any(by):
                raise RuntimeError("no")

        for choices, named in (([[0, 0], [1, 0]], [1, 0]), (list(np.linspace(0, 1, 3)[::2]), 1.0)):
            known = [("raised", {"held": "locked", "by": named}, "old")]
            with self.subTest(named=named):
                self.assertTrue(self.run_trial(tool, options={"by": choices}, known=known).ok)

    def test_a_known_fault_shows_while_every_scene_does(self):
        def bends(names):
            for name in names:
                if name in _Host.now.objects:
                    _Host.now.objects[name]["points"][0][1] -= 1 / _Host._CM[_Host.now.unit]

        known = [("shape", {"held": "locked", "unit": "m", "count": "two"}, "old")]
        self.assertFaults(self.run_trial(bends, keeps=["shape"], known=known), ("shape", "a plain scene"))

    def test_a_known_fault_that_no_longer_shows_must_go(self):
        report = self.run_trial(move, known=[("raised", {"held": "locked"}, "it says so")])
        self.assertFaults(report, ("raised", "held=locked"))
        self.assertIn("take it off", report.issues[0].message)
        self.assertTrue(self.run_trial(move, known=[("raised", {"mesh": "dense"}, "slow")]).ok)

    # --- the checks, and what they say
    def test_a_check_that_raises_is_a_fault_of_its_scene_and_ends_nothing(self):
        """One reader that failed on two objects of one name lost every report of a list.
        Fixed: 2026-12-24
        """
        for late in (False, True):

            class Failing(_Host):
                def __init__(self):
                    super().__init__()
                    self.CHECKS = {"shape": self._fails}

                def _fails(self, given, limits):
                    def read():
                        if self.built["name"] == "same name":
                            raise KeyError("box")
                        return []

                    return read if late else read() or read

            with self.subTest(late=late), mock.patch.object(_Trial, "HOST", Failing):
                broken, sound = _Trial.run_all([_Trial(move, keeps=["shape"]), _Trial(move, name="sound")])
                self.assertFaults(broken, ("shape", "name=same name"))
                self.assertIn("the check raised KeyError", broken.issues[0].message)
                self.assertTrue(sound.ok)

    def test_a_check_may_tell_its_faults_by_code(self):
        """One fault's words change from scene to scene, its code does not."""
        def issue(code, message):
            return ptk.Issue(code=code, message=message, location="here")

        class Coded(_Host):
            def __init__(self):
                super().__init__()
                self.CHECKS = {"shape": lambda given, limits: self._told}

            def _told(self):
                if self.built["held"] != "locked":
                    return []
                turned = [issue("turned", "Its top is turned.")] * (self.unit == "m")
                return [issue("strayed", "A corner strayed." if self.unit == "m" else "Two edges strayed."), *turned]

        with mock.patch.object(_Trial, "HOST", Coded):
            report = self.run_trial(move, keeps=["shape"], known=[("shape", {"held": "locked"}, "old")])
        self.assertFaults(report, ("shape", "held=locked, unit=m"))
        self.assertEqual(report.issues[0].message, "shape: here: Its top is turned.")

    def test_what_is_no_number_any_more_is_a_change(self):
        """Nothing is farther from a number than the limit where one of the two is none.
        Fixed: 2026-12-24
        """
        import numpy as np

        class Numbers(_Host):
            def read(self):
                return {k: np.array(v, dtype=float) if k[0] == "points" else v for k, v in super().read().items()}

        def loses(names):
            _Host.now.objects["bystander"]["points"][2][1] = float("nan")

        with mock.patch.object(_Trial, "HOST", Numbers):
            self.assertFaults(self.run_trial(loses), ("others", "a plain scene"))

    # --- the runs
    def test_a_run_says_how_far_it_is_and_can_be_stopped(self):
        said, scope = [], ptk.CancelScope()
        report = _Trial(move).run(ctx=ptk.OpContext(on_progress=lambda *now: said.append(now)))
        self.assertTrue(report.ok)
        self.assertGreater(len(said), len(_Trial.scenes()))
        self.assertEqual([part for part, _ in said], sorted(part for part, _ in said))
        self.assertEqual(said[-1], (1.0, "move"))
        ran = []
        def stop(*now):
            return scope.cancel() if len(said) == 3 else said.append(now)
        said.clear()
        with self.assertRaises(ptk.OperationCancelled):
            _Trial(lambda names: ran.append(1)).run(ctx=ptk.OpContext(scope=scope, on_progress=stop))
        self.assertLess(len(ran), 30)

    def test_trials_share_their_scenes(self):
        alone = self.run_trial(move)
        reports = _Trial.run_all([_Trial(move, name="a"), _Trial(move, name="b"), _Trial(lambda n: None, name="c")])
        self.assertEqual([r.name for r in reports], ["a", "b", "c"])
        self.assertEqual({r.scenes for r in reports}, {alone.scenes})
        self.assertEqual({r.runs for r in reports}, {alone.runs})

    def test_what_another_tool_left_in_a_shared_scene_is_no_fault(self):
        """An undo brings a value back to its last digits, too near to read as a change; a reducer that
        chooses between equals by them made another mesh."""

        def leaves(names):
            for step in _Host.now.steps:
                for held in step.values():
                    held["at"][1] += 1e-9

        def left():
            return _Host.now.objects["bystander"]["at"][1] not in (1.0, 0.01)

        def raises(names):
            if left():
                raise RuntimeError("not as it was built")

        def turns(names):
            move(names, 2 if left() else 1)

        for tool in (raises, turns):
            with self.subTest(tool.__name__):
                self.assertTrue(_Trial(tool).run().ok)
                self.assertFaults(_Trial.run_all([_Trial(leaves), _Trial(tool)])[1])

    def test_slow_scenes_are_left_out_unless_asked(self):
        seen = []

        def tool(names):
            seen.append(max(len(o["points"]) for o in _Host.now.objects.values()))

        _Trial(tool).run()
        self.assertEqual(max(seen), 8)
        _Trial(tool).run(slow=True)
        self.assertEqual(max(seen), 4000)

    def test_an_error_in_a_heavy_scene_is_no_refusal(self):
        def tool(names):
            if _Host.now.built.get("mesh") == "dense":
                raise ValueError("operands could not be broadcast together")

        self.assertFaults(_Trial(tool).run(slow=True), ("raised", "mesh=dense"))

    def test_trials_of_two_hosts_are_not_run_together(self):
        with self.assertRaisesRegex(ValueError, "other"):
            Trial.run_all([Trial(move), _Trial(move, name="other")])

    def test_one_scene_by_its_conditions(self):
        self.assertEqual(_Trial.scene(count="two", held="locked"), ["box", "more"])
        self.assertTrue(_Host.now.objects["box"]["locked"])
        self.assertEqual(_Trial.scene(given="nothing"), [])
        for wrong in ({"helt": "locked"}, {"held": "loose"}, {"data": "shared", "scale": "mirrored"}):
            with self.assertRaises(ValueError):
                _Trial.scene(**wrong)

    def test_names_the_host_does_not_have_are_refused(self):
        for wrong in (
            {"keeps": ["shpae"]},
            {"depends": ["held"]},
            {"known": [("rased", {}, "")]},
            {"known": [("raised", {"helt": "locked"}, "")]},
            {"known": [("raised", {"held": "lokced"}, "")]},
            {"known": [("raised", {"data": "shared", "scale": "mirrored"}, "")]},
        ):
            with self.assertRaises(ValueError, msg=wrong):
                _Trial(move, **wrong)

    def test_a_question_in_plain_words_finds_it(self):
        """An agent learns of it by asking for what it is about to write."""
        rows = list(ptk.ApiSurface._found_rows("pythontk"))  # read once, not once a question
        for question, name in (
            ("try a tool over edge case scenes", "Trial"),
            ("test that undo restores the scene", "Trial"),
            ("sample scene for a test", "Trial.scene"),
            ("combinations that cover every pair of options", "IterUtils.all_pairs"),
        ):
            with self.subTest(question), mock.patch.object(ptk.ApiSurface, "_found_rows", return_value=rows):
                found = [row["target"].split(":")[-1] for row in ptk.ApiSurface.search(question, ["pythontk"], 5)]
                self.assertIn(name, found)

    def test_the_default_host_and_the_exports(self):
        self.assertIsInstance(PureTrialHost(), TrialHost)
        self.assertIs(ptk.Trial, Trial)
        self.assertIs(ptk.TrialHost, TrialHost)
        scenes = Trial.scenes()
        self.assertFalse([s for s in scenes if s["data"] == "shared" and s["scale"] == "mirrored"])


if __name__ == "__main__":
    unittest.main()

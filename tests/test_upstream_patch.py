#!/usr/bin/python
# coding=utf-8
"""Unit tests for pythontk UpstreamPatch.

Run with:
    python -m pytest test_upstream_patch.py -v
    python test_upstream_patch.py
"""

import json
import logging
import unittest

import pythontk as ptk
from pythontk.core_utils.upstream_patch import UpstreamPatch

from conftest import BaseTestCase


class _Target:
    """Stands in for the third-party attribute a patch replaces."""

    @staticmethod
    def method(value):
        return f"stock:{value}"

    @staticmethod
    def grown(value, extra=0):
        return f"stock:{value}:{extra}"

    @classmethod
    def made_by(cls):
        return cls.__name__

    def greet(self, value):
        return f"hello:{value}"


class _SubTarget(_Target):
    """Inherits every attribute above; owns none of them."""


#: This module as ``sys.modules`` knows it. A target names the module the way an
#: import does, so a test that hard-codes its own basename would patch a SECOND
#: copy of this file under a runner that imports it as a package member.
_HERE = __name__


def _patch(name, target=None, **kwargs):
    """A patch registered under a name this test owns, cleaned up by the case."""
    kwargs.setdefault("reason", "a defect, described")
    return UpstreamPatch(
        name=name, target=target or f"{_HERE}:_Target.method", **kwargs
    )


class UpstreamPatchTest(BaseTestCase):
    """Declaring, applying and retiring a patch."""

    def tearDown(self):
        # The registry is process-wide by design (the sweep walks it), so a test
        # that leaves entries behind changes what the next one sees.
        for name in [n for n in UpstreamPatch._registry if n.startswith("test:")]:
            del UpstreamPatch._registry[name]
        super().tearDown()

    def test_the_replacement_runs_and_is_handed_the_original(self):
        patch = _patch("test:basic")

        @patch.replaces
        def replacement(original, value):
            return f"patched({original(value)})"

        self.assertEqual(_Target.method("x"), "stock:x")
        with patch.applied() as active:
            self.assertTrue(active)
            self.assertEqual(_Target.method("x"), "patched(stock:x)")
        self.assertEqual(_Target.method("x"), "stock:x")

    def test_a_staticmethod_target_stays_a_staticmethod(self):
        """Restored from ``getattr``, the target came back a PLAIN function:
        every instance call after the first block raised a TypeError, for the
        rest of the process."""
        patch = _patch("test:static")
        patch.replaces(lambda original, value: f"p({original(value)})")
        with patch.applied():
            self.assertEqual(_Target().method("x"), "p(stock:x)")
            self.assertEqual(_Target.method("x"), "p(stock:x)")
        self.assertIs(type(vars(_Target)["method"]), staticmethod)
        self.assertEqual(_Target().method("x"), "stock:x")

    def test_a_classmethod_target_binds_the_class_it_was_called_on(self):
        patch = _patch("test:classmethod", target=f"{_HERE}:_Target.made_by")
        patch.replaces(lambda original: f"p({original()})")
        with patch.applied():
            self.assertEqual(_SubTarget.made_by(), "p(_SubTarget)")
        self.assertIs(type(vars(_Target)["made_by"]), classmethod)
        self.assertEqual(_SubTarget.made_by(), "_SubTarget")

    def test_an_inherited_target_is_handed_back_to_inheritance(self):
        """Patched through a subclass that only inherits it, the attribute was
        restored ONTO the subclass -- where a later patch of the base class no
        longer reached it."""
        patch = _patch("test:inherited", target=f"{_HERE}:_SubTarget.greet")
        patch.replaces(lambda original, self, value: f"p({original(self, value)})")
        with patch.applied():
            self.assertEqual(_SubTarget().greet("x"), "p(hello:x)")
            self.assertEqual(_Target().greet("x"), "hello:x")
        self.assertNotIn("greet", vars(_SubTarget))
        self.assertEqual(_SubTarget().greet("x"), "hello:x")

    def test_the_original_is_restored_when_the_block_raises(self):
        patch = _patch("test:raising")
        patch.replaces(lambda original, value: "patched")

        with self.assertRaises(ValueError):
            with patch.applied():
                raise ValueError("the block failed")
        self.assertEqual(_Target.method("x"), "stock:x")

    def test_nesting_restores_to_what_each_block_found(self):
        patch = _patch("test:nested")
        patch.replaces(lambda original, value: f"p({original(value)})")

        with patch.applied():
            self.assertEqual(_Target.method("x"), "p(stock:x)")
            with patch.applied():
                self.assertEqual(_Target.method("x"), "p(p(stock:x))")
            self.assertEqual(_Target.method("x"), "p(stock:x)")
        self.assertEqual(_Target.method("x"), "stock:x")

    def test_a_target_this_host_does_not_ship_is_a_no_op(self):
        """The whole point of resolving late: a patch for a package the host does
        not have must not be an import error at declaration, and must not make
        every call site ask whether it applies."""
        patch = _patch("test:absent", target="no_such_module_anywhere:thing")
        patch.replaces(lambda original: None)

        self.assertFalse(patch.available)
        with patch.applied() as active:
            self.assertFalse(active)

    def test_an_attribute_the_owner_lost_is_a_no_op_too(self):
        patch = _patch("test:gone", target=f"{_HERE}:_Target.renamed_away")
        patch.replaces(lambda original: None)

        self.assertFalse(patch.available)
        with patch.applied() as active:
            self.assertFalse(active)

    def test_a_patch_with_no_replacement_declared_does_nothing(self):
        patch = _patch("test:declared-only")

        with patch.applied() as active:
            self.assertFalse(active)
            self.assertEqual(_Target.method("x"), "stock:x")

    def test_a_target_whose_shape_changed_runs_as_it_is(self):
        """Upstream gave the attribute another parameter, or took one away: the
        replacement would raise inside upstream's own call, where the stock
        attribute works. It is left alone, and that is said once. The names of
        the parameters may differ: upstream's calls pass them by place."""
        cases = {
            "test:more": (lambda original, value: "ours", False),  # upstream passes two
            "test:fewer": (lambda original, value, extra, third: "ours", False),
            "test:renamed": (lambda original, v, e=0: "ours", True),
            "test:any": (lambda original, *args: "ours", True),
        }
        for name, (replacement, fits) in cases.items():
            patch = _patch(name, target=f"{_HERE}:_Target.grown")
            patch.replaces(replacement)
            with self.subTest(name):
                with self.assertLogs("pythontk.core_utils.upstream_patch", "WARNING") as said:
                    logging.getLogger("pythontk.core_utils.upstream_patch").warning("so the block holds one")
                    for _ in range(2):
                        with patch.applied() as active:
                            self.assertEqual(active, fits)
                            self.assertEqual(_Target.grown(1, 2), "ours" if fits else "stock:1:2")
                self.assertEqual(sum(name in line for line in said.output), 0 if fits else 1)

    def test_the_probe_answers_whether_upstream_still_has_the_defect(self):
        """What retires a patch. The sweep test asserts this is True; the release
        that fixes the defect upstream makes it False, which fails that sweep and
        names the patch to delete."""
        patch = _patch("test:probed")

        @patch.detects
        def still_broken():
            return _Target.method("x") == "stock:x"

        self.assertTrue(patch.still_needed())

    def test_a_patch_with_no_probe_cannot_claim_to_be_needed(self):
        patch = _patch("test:unprobed")
        with self.assertRaises(RuntimeError) as caught:
            patch.still_needed()
        self.assertIn("no probe", str(caught.exception))

    def test_a_probe_cannot_be_asked_about_a_target_that_is_not_here(self):
        patch = _patch("test:absent-probe", target="no_such_module_anywhere:thing")
        patch.detects(lambda: True)
        with self.assertRaises(RuntimeError) as caught:
            patch.still_needed()
        self.assertIn("does not resolve", str(caught.exception))

    def _versioned(self, name, here, present, fixed_in="0.31.0", oldest="0.30.0"):
        """A patch of a host at version *here* whose probe answers *present*."""
        patch = _patch(name, version=lambda: here, oldest=oldest, fixed_in=fixed_in)
        patch.replaces(lambda original, value: f"ours:{value}")
        patch.detects(lambda: present)
        return patch

    def test_a_version_with_the_fix_runs_stock_and_an_older_one_the_correction(self):
        """Two versions of one host in use at once (a release and its update): the
        patch stays for the older and steps aside in the newer."""
        for here, needed in (("0.30.0", True), ("0.31.0", False), ("0.32.0", False)):
            with self.subTest(here):
                patch = self._versioned(f"test:two-{here}", here, present=needed)
                self.assertIs(patch.needed, needed)
                with patch.applied() as active:
                    self.assertIs(active, needed)
                    self.assertEqual(_Target.method("x"), "ours:x" if needed else "stock:x")

    def test_a_patch_with_no_fix_stated_is_needed_everywhere(self):
        self.assertTrue(_patch("test:unfixed").needed)
        self.assertTrue(
            _patch("test:unfixed-dated", version=lambda: "9.0", oldest="0.30.0").needed
        )

    def test_the_verdict_lets_both_versions_stand(self):
        """What a sweep asks: nothing to say on the version that has the defect, nor
        on the one that has the fix, while the older is supported."""
        for here, present in (("0.30.0", True), ("0.32.0", False)):
            with self.subTest(here):
                patch = self._versioned(f"test:stands-{here}", here, present)
                self.assertIsNone(patch.verdict())

    def test_the_verdict_says_what_to_do_when_the_defect_goes(self):
        gone = _patch("test:gone", version=lambda: "0.32.0", oldest="0.30.0")
        gone.detects(lambda: False)
        said = gone.verdict()
        for part in ("DELETE", "fixed_in", "0.32.0", "0.30.0", gone.reason):
            self.assertIn(part, said)

        undated = _patch("test:gone-undated")
        undated.detects(lambda: False)
        self.assertIn("DELETE", undated.verdict())
        self.assertIn(undated.reason, undated.verdict())

        standing = _patch("test:standing")
        standing.detects(lambda: True)
        self.assertIsNone(standing.verdict())

    def test_the_verdict_names_a_fix_stated_at_the_wrong_version(self):
        early = self._versioned("test:early", "0.30.0", present=False)
        self.assertIn("0.30.0", early.verdict())
        self.assertIn("fixed_in", early.verdict())
        late = self._versioned("test:late", "0.32.0", present=True)
        self.assertIn("still", late.verdict())
        self.assertIn("0.32.0", late.verdict())

    def test_the_patch_is_due_once_every_supported_version_has_the_fix(self):
        """The end of the overlap: the oldest supported version rises to the fix,
        and the sweep says so on any host, the probe unasked."""
        patch = self._versioned("test:due", "0.32.0", present=False, oldest="0.31.0")
        patch._probe = lambda: self.fail("the probe was asked")
        self.assertIn("DELETE", patch.verdict())
        self.assertIn(patch.reason, patch.verdict())

    def test_a_fix_is_stated_with_what_tells_the_versions_apart(self):
        for given in ({}, {"version": lambda: "1.0"}, {"oldest": "0.30.0"}):
            with self.subTest(sorted(given)), self.assertRaises(ValueError):
                _patch("test:half-stated", fixed_in="0.31.0", **given)
        with self.assertRaises(ValueError):
            _patch("test:unreadable", fixed_in="soon", version=lambda: "1.0", oldest="0.30.0")

    def test_a_patch_must_say_what_it_corrects(self):
        with self.assertRaises(ValueError):
            UpstreamPatch(name="test:reasonless", target="json:dumps", reason="")

    def test_a_malformed_target_is_refused_at_declaration(self):
        with self.assertRaises(ValueError):
            _patch("test:bad-target", target="json.dumps")

    def test_redeclaring_the_same_patch_is_a_reload_not_a_collision(self):
        """Module reloads re-run declarations (``ptk.ModuleReloader``, and the DCC
        harnesses that purge a package between modules). Raising there would turn a
        reload into an ImportError, so same name AND same target replaces."""
        first = _patch("test:reloaded")
        second = _patch("test:reloaded")

        self.assertIsNot(first, second)
        self.assertIs(UpstreamPatch._registry["test:reloaded"], second)

    def test_the_same_name_against_a_different_target_is_a_collision(self):
        _patch("test:collide")
        with self.assertRaises(ValueError) as caught:
            _patch("test:collide", target="json:loads")
        self.assertIn("already declared", str(caught.exception))

    def test_declaring_two_replacements_or_probes_is_refused(self):
        patch = _patch("test:twice")
        patch.replaces(lambda original: None)
        with self.assertRaises(ValueError):
            patch.replaces(lambda original: None)
        patch.detects(lambda: True)
        with self.assertRaises(ValueError):
            patch.detects(lambda: True)

    def test_the_registry_reports_what_has_been_declared(self):
        patch = _patch("test:listed")
        self.assertIn(patch, UpstreamPatch.registry())

    def test_it_patches_a_plain_module_attribute_too(self):
        """Not just methods: the target is any dotted attribute of any module."""
        patch = _patch("test:module-level", target="json:dumps")
        patch.replaces(lambda original, obj, **kw: "[" + original(obj, **kw) + "]")

        with patch.applied():
            self.assertEqual(json.dumps({"a": 1}), '[{"a": 1}]')
        self.assertEqual(json.dumps({"a": 1}), '{"a": 1}')

    def test_it_is_reachable_from_the_package_root(self):
        self.assertIs(ptk.UpstreamPatch, UpstreamPatch)


class PythontksOwnPatchesTest(BaseTestCase):
    """``pythontk.core_utils.upstream_patches``: each still needed wherever
    its target is here -- the sweep, which the release that ships the fix
    upstream fails, naming the patch to delete."""

    def test_each_is_still_needed_where_its_target_is_here(self):
        from pythontk.core_utils import upstream_patches

        swept, absent = 0, []
        for name in upstream_patches.__all__:
            patch = getattr(upstream_patches, name)
            if not patch.available:
                absent.append(f"{patch.name}: its target is not here")
                continue
            try:
                verdict = patch.verdict()
            except FileNotFoundError as error:  # the tool its probe asks is not installed
                absent.append(f"{patch.name}: {error}")
                continue
            swept += 1
            with self.subTest(patch.name):
                self.assertIsNone(verdict, verdict)
        if not swept:
            self.skipTest("; ".join(absent))

    def test_a_stand_in_replaces_nothing(self):
        """A gap upstream, not a defect: ours fills it until upstream does, so
        nothing of upstream's is swapped."""
        from pythontk.core_utils import upstream_patches

        for name in upstream_patches.__all__:
            with self.subTest(name), getattr(upstream_patches, name).applied() as active:
                self.assertFalse(active)

    def test_the_sound_probe_reads_which_extensions_the_validator_cannot_check(self):
        """The validator says an extension is beyond it by its index in
        ``extensionsUsed``; any other message, or a pointer elsewhere, is not
        that."""
        from pythontk.core_utils.upstream_patches import _unvalidated

        used = ["KHR_audio_emitter", "KHR_audio", "KHR_materials_unlit"]
        report = {
            "issues": {
                "messages": [
                    {"code": "UNSUPPORTED_EXTENSION", "pointer": "/extensionsUsed/0"},
                    {"code": "UNSUPPORTED_EXTENSION", "pointer": "/extensionsUsed/1"},
                    {"code": "UNSUPPORTED_EXTENSION", "pointer": "/extensionsUsed/7"},
                    {"code": "NODE_EMPTY", "pointer": "/nodes/0"},
                ]
            }
        }
        self.assertEqual(_unvalidated(report, used), {"KHR_audio_emitter", "KHR_audio"})
        self.assertEqual(_unvalidated({}, used), set())

    def test_the_takes_probe_flags_a_name_openusd_did_not_hold_before(self):
        """What OpenUSD holds today names value clips (which compose into the
        one timeline), one joint animation a skeleton binds at a time, and
        names that only share a word; anything else named for a take, a clip,
        a shot, a sequence, a timeline, a stack or an animation is what the
        probe reports."""
        from pythontk.core_utils.upstream_patches import _take_candidates

        self.assertEqual(
            _take_candidates(
                {
                    "UsdClipsAPI",
                    "UsdSkelAnimation",
                    "skel:animationSource",
                    "clips",
                    "clipSets",
                    "clippingRange",
                    "UsdGeomMesh",
                }
            ),
            set(),
        )
        self.assertEqual(
            _take_candidates(
                {"UsdAnimTakeAPI", "UsdGeomMesh", "timelineRanges", "anim:stacks"}
            ),
            {"UsdAnimTakeAPI", "timelineRanges", "anim:stacks"},
        )

    def test_the_takes_probe_reads_openusds_schemas_and_their_properties(self):
        """A probe that read nothing would say the gap is still there forever:
        it must see the forms it knows, a schema's properties included."""
        try:
            import pxr  # noqa: F401
        except ImportError:
            self.skipTest("no USD library")
        from pythontk.core_utils.upstream_patches import _openusd_names

        names = _openusd_names()
        self.assertLessEqual(
            {"UsdClipsAPI", "UsdSkelAnimation", "skel:animationSource", "clips"},
            names,
        )


if __name__ == "__main__":
    unittest.main()

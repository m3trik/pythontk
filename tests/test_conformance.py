# !/usr/bin/python
# coding=utf-8
"""Conformance -- the registry of golden-case documents the ports are held to.

What every registered provider must give a port's runner: one JSON-able
document of one shape, the same for the same seed. The cases' CONTENT is
each model's own suite's business (test_articulation, test_shadow_projection).
"""

import json
import unittest

from pythontk import Conformance


class TestConformance(unittest.TestCase):
    def test_the_ported_models_are_registered(self):
        self.assertEqual(
            Conformance.names(),
            ["articulation", "shadow_projection", "shadow_horizon", "record_names", "spot_placement", "name_fold"],
        )

    def test_every_provider_writes_one_document_shape(self):
        for name in Conformance.names():
            with self.subTest(name):
                doc = Conformance.cases(name, seed=4)
                self.assertIsInstance(doc["tolerance"], dict)
                # An exact model (names, no numbers) states no bound at all.
                self.assertTrue(
                    all(
                        isinstance(v, float) and v > 0
                        for v in doc["tolerance"].values()
                    )
                )
                self.assertIsInstance(doc["cases"], list)
                self.assertTrue(doc["cases"])
                # Plain values, what a browser or an engine's runner is handed.
                self.assertEqual(json.loads(json.dumps(doc)), doc)

    def test_the_same_seed_gives_the_same_cases(self):
        for name in Conformance.names():
            with self.subTest(name):
                self.assertEqual(
                    Conformance.cases(name, seed=9), Conformance.cases(name, seed=9)
                )
                self.assertNotEqual(
                    Conformance.cases(name, seed=9), Conformance.cases(name, seed=10)
                )

    def test_a_providers_own_sizing_passes_through(self):
        small = Conformance.cases("articulation", seed=1, per_rig=1)
        large = Conformance.cases("articulation", seed=1, per_rig=2)
        self.assertEqual(2 * len(small["cases"]), len(large["cases"]))
        # named cases first, then per_kind of each random kind
        fewer = Conformance.cases("shadow_horizon", seed=1, per_kind=1)
        more = Conformance.cases("shadow_horizon", seed=1, per_kind=3)
        self.assertEqual(len(more["cases"]) - len(fewer["cases"]), 4)
        few = Conformance.cases("record_names", seed=1, count=2)
        many = Conformance.cases("record_names", seed=1, count=5)
        self.assertEqual(len(many["cases"]) - len(few["cases"]), 3)
        few = Conformance.cases("name_fold", seed=1, count=2)
        many = Conformance.cases("name_fold", seed=1, count=5)
        self.assertEqual(len(many["cases"]) - len(few["cases"]), 3)

    def test_the_name_folds_cases_are_str_lowers_and_cover_its_mapping(self):
        doc = Conformance.cases("name_fold", seed=0, count=0)
        self.assertTrue(all(c["expected"] == c["input"].lower() for c in doc["cases"]))
        held = set("".join(c["input"] for c in doc["cases"]))
        moved = [chr(code) for code in range(0x110000)
                 if not 0xD800 <= code <= 0xDFFF and chr(code).lower() != chr(code)]
        self.assertEqual([x for x in moved if x not in held], [], "every code point the mapping moves")
        sigma = chr(0x3A3)
        self.assertTrue(any(c["expected"].endswith(chr(0x3C2)) for c in doc["cases"] if c["input"].endswith(sigma)))
        self.assertTrue(any(c["expected"].endswith(chr(0x3C3)) for c in doc["cases"] if c["input"].endswith(sigma)))

    def test_an_unknown_model_names_the_registered_ones(self):
        with self.assertRaises(KeyError) as caught:
            Conformance.cases("teapot")
        self.assertIn("articulation", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

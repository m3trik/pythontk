# !/usr/bin/python
# coding=utf-8
"""What a transfer offers, said once (:class:`pythontk.TransferOptions`)."""

import argparse
import unittest

import pythontk as ptk


class TestTransferOptions(unittest.TestCase):
    def test_what_is_not_asked_is_as_a_whole_scene_crosses(self):
        read = ptk.TransferOptions.read({"rig_mode": "bake"})
        self.assertEqual((read["rig_mode"], read["include_animation"], read["reduce_keys"]), ("bake", True, None))
        self.assertEqual(tuple(read), ptk.TransferOptions.names())

    def test_a_name_that_is_none_and_a_choice_there_is_not_are_refused(self):
        with self.assertRaisesRegex(TypeError, "'include_light'.*lights"):
            ptk.TransferOptions.read({"include_light": False})
        with self.assertRaisesRegex(TypeError, "'shader_type'"):
            ptk.TransferOptions.read({"shader_type": "auto"}, names=("rig_mode",))
        with self.assertRaisesRegex(ValueError, "rig_mode must be one of.*'sideways'"):
            ptk.TransferOptions.read({"rig_mode": "sideways"})

    def test_a_template_and_a_bridge_name_each_by_its_parameter(self):
        self.assertEqual(ptk.TransferOptions.params({"lights": False, "reduce_keys": "extremes"}), {"INCLUDE_LIGHTS": False, "REDUCE_KEYS": "extremes"})
        self.assertEqual(ptk.TransferOptions.params()["SHADER_TYPE"], "auto")

    def test_what_the_other_application_alone_makes_is_said_where_it_is_asked_for(self):
        self.assertEqual(sorted(ptk.TransferOptions.made()), ["reduce_keys", "shader_type"])
        self.assertEqual(ptk.TransferOptions.made({"shader_type": "auto", "lights": False}), {})
        self.assertEqual(ptk.TransferOptions.made({"shader_type": "open_pbr"}), {"shader_type": "another shader of its materials"})

    def test_the_command_line_offers_each_as_the_calls_do(self):
        parser = argparse.ArgumentParser()
        ptk.TransferOptions.add_arguments(parser)
        given = lambda *words: ptk.TransferOptions.given(parser.parse_args(words))  # noqa: E731
        self.assertEqual(given(), ptk.TransferOptions.read())
        asked = given("--no-lights", "--triangulate", "--rig-mode", "raw", "--reduce-keys", "extremes")
        self.assertEqual({k: v for k, v in asked.items() if v != given()[k]}, {"lights": False, "triangulate": True, "rig_mode": "raw", "reduce_keys": "extremes"})


if __name__ == "__main__":
    unittest.main()

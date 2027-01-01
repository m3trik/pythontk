# !/usr/bin/python
# coding=utf-8
"""``MaColors``: the color each control of a ``.ma`` is drawn in, held to what Maya 2025 draws
(``fixtures/ma_colors``: overrides by index and by RGB, on shapes, transforms, groups and joints,
display layers, wireframe colors, keyed and driven ones; ``fixtures/ma_color_places``: one shape at several
places, what of an override plays, a layer that does; ``fixtures/ma_color_alone``: what one node says of its
color, and what besides may; ``fixtures/ma_color_layers``: display layers over some of a
shape's places, over joints, and ones something plays), and one written."""

import gzip
import json
import os
import unittest

import pythontk as ptk

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
HEAD = '//Maya ASCII 2025 scene\nrequires maya "2025";\ncurrentUnit -l centimeter -a degree -t film;\n'
CURVE = 'createNode transform -n "a";\ncreateNode nurbsCurve -n "aShape" -p "a";\n'
MANAGED = 'select -ne :defaultColorMgtGlobals;\n\tsetAttr ".cfe" yes;\n\tsetAttr ".cme" {};\n\tsetAttr ".vtn" -type "string" "{}";\n\tsetAttr ".wsn" -type "string" "{}";\n'
ACES = "ACES 1.0 SDR-video (sRGB)"


class MaColorsTest(unittest.TestCase):
    #: What Maya draws what has no color of its own in, by its type, and a reference.
    PLAIN = {"nurbsCurve": (0.0, 0.016, 0.376), "joint": (0.541, 0.282, 0.2)}

    @staticmethod
    def fixture(name):
        with gzip.open(os.path.join(FIXTURES, name), "rb") as held:
            return held.read()

    def places(self, name="ma_color_places"):
        """``(the colors of *name*, {a frame: {(a node, the way down to it): what Maya draws it in}})``."""
        colors = ptk.MaColors(ptk.MaEval(ptk.MaText.parse(self.fixture(f"{name}.ma.gz"))))
        frames = json.loads(self.fixture(f"{name}.json.gz"))["frames"]
        ways = {path: colors.text.ways(path)[0] for path in frames["1"]}
        return colors, {frame: {(colors.text.nodes[way[-1]], tuple(way)): {**frames["1"], **held}[path] for path, way in ways.items()} for frame, held in frames.items()}

    #: What Maya draws as a template and as a reference.
    ASIDE = ((0.47, 0.47, 0.47), (0.0, 0.0, 0.0))

    def drawn(self, colors, node, want, way):
        """*want*, or None where it is none of *node*'s own; and None too of one Maya hides, by its override."""
        unseen = any(colors.values.get(at, "overrideEnabled") and not colors.values.get(at, "overrideVisibility") for at in colors.above(node, way))
        own = self.PLAIN[node.type if node.type != "mesh" else "nurbsCurve"]
        return None if unseen or tuple(want) in (own, *self.ASIDE) else tuple(want)

    @staticmethod
    def colors(text):
        return ptk.MaColors(ptk.MaEval(ptk.MaText.parse((HEAD + text).encode())))

    def near(self, got, want, said=None, by=1.5e-5):
        self.assertEqual(len(got), len(want), said)
        for a, b in zip(got, want):
            self.assertAlmostEqual(a, b, delta=by, msg=said)

    def test_each_is_drawn_as_maya_draws_it(self):
        colors = ptk.MaColors(ptk.MaEval(ptk.MaText.parse(self.fixture("ma_colors.ma.gz"))))
        frames, checked = json.loads(self.fixture("ma_colors.json.gz"))["frames"], 0
        for frame, held in frames.items():
            colors.values.go(float(frame))
            for name, want in {**frames["1"], **held}.items():
                with self.subTest(name=name, frame=frame):
                    node = colors.text.find(name)[0]
                    got = colors.of(node)
                    if name == "heldShape":  # a reference, which has a color set and is drawn in none
                        self.assertIsNone(got)
                        continue
                    self.near(got or self.PLAIN[node.type], want, by=1e-4)
                    checked += got is not None
        self.assertGreater(checked, 100)

    def test_each_place_of_one_shape_is_drawn_by_its_own_way_down(self):
        """A curve under several transforms or joints, or in a group that has several places.
        Added: 2026-12-30"""
        colors, frames = self.places()
        several = 0
        for frame, held in frames.items():
            colors.values.go(float(frame))
            for (node, way), want in held.items():
                with self.subTest(way=[colors.text.nodes[uid].name for uid in way], frame=frame):
                    if (node.name, frame) == ("unseenShape", "12"):
                        continue  # hidden by the override that colors it
                    got, want = colors.of(node, way), self.drawn(colors, node, want, way)
                    self.assertEqual(got is None, want is None, (got, want))
                    self.near(got or (), want or (), by=1e-4)
                    several += len(node.parents) > 1
        self.assertGreater(several, 20)

    def test_a_layer_colors_the_places_it_draws(self):
        """One of a curve's three transforms, joints, a group and one under it in another.
        Added: 2026-12-30"""
        colors, frames = self.places("ma_color_layers")
        checked = 0
        for (node, way), want in frames["1"].items():
            with self.subTest(name=[colors.text.nodes[uid].name for uid in way]):
                want = self.drawn(colors, node, want, way)
                got = colors.of(node, way)
                if want is None:  # of no color of its own, or unseen
                    continue
                self.near(got or (), want, by=1e-4)
                checked += 1
        self.assertGreater(checked, 12)

    def test_what_something_plays_of_a_layer(self):
        """Its settings that play, each as it is now where none stands in the file.
        Added: 2026-12-30"""
        text = ptk.MaText.parse(self.fixture("ma_color_layers.ma.gz"))
        nodes = ptk.MaNodes(ptk.MaEval(text), [node for node in text.nodes.values() if not node.parents and text.is_a(node, "transform")], span=(1.0, 24.0))
        self.assertEqual({name: plugs for name, (_node, plugs) in nodes.layer_plays().items()}, {"dialed": ["color"], "blinks": ["visibility"]})
        said = {name: held for name, (_uids, held) in nodes.layers().items()}
        self.assertEqual((said["dialed"]["color"], said["blinks"]["visibility"], said["blinks"]["color"], said["stowed"]["visibility"]), (7, 1, 16, False))
        nodes.values.go(12)
        self.assertEqual(nodes.layers()["blinks"][1]["visibility"], 0)

    def test_whatever_of_it_plays_is_a_choice(self):
        """Which of an index and an RGB, the wireframe color's own, a display type, and a layer's; one
        that comes to a single color plays none. Added: 2026-12-30"""
        colors, frames = self.places()
        played = {}
        for (node, way), _want in frames["1"].items():
            told = colors.plays(node, way)
            if told is None:
                continue
            self.assertEqual(told.lit, (), way)
            played[colors.text.nodes[way[0]].name] = sorted({plug for _at, plug in told.reads.values()})
            for frame, held in frames.items():
                colors.values.go(float(frame))
                number = eval(told.formula, {}, {word: colors.values.number(*read) for word, read in told.reads.items()})
                self.assertEqual(told.colors[int(number + 0.5)], colors.of(node, way), (way, frame))
            colors.values.go(1.0)
        self.assertEqual(
            played,
            {
                "used": ["useObjectColor"], "shownAs": ["overrideDisplayType"], "either": ["overrideRGBColors"], "both": ["overrideEnabled"], "unseen": ["overrideEnabled"],
                "spare": ["overrideColor"], "inFlash": ["color", "overrideRGBColors"], "turn": ["overrideColor"],
            },
        )  # fmt: skip

    def test_the_view_the_scene_is_seen_through(self):
        """An RGB is light in the rendering space; an index a color of the screen, whatever the view."""
        shown = {  # measured of Maya's own configuration
            ("yes", ACES, "ACEScg"): (0.0, 0.665072, 0.77731),
            ("yes", "Un-tone-mapped (sRGB)", "ACEScg"): (0.0, 0.758528, 0.932424),
            ("yes", "Raw (sRGB)", "ACEScg"): (0.2, 0.5, 0.8),
            ("no", ACES, "ACEScg"): (0.2, 0.5, 0.8),
            ("yes", "Un-tone-mapped (sRGB)", "scene-linear Rec.709-sRGB"): (0.484529, 0.735357, 0.906332),
        }
        for managed, want in shown.items():
            with self.subTest(managed):
                colors = self.colors(CURVE + '\tsetAttr ".ove" yes;\n\tsetAttr ".ovrgbf" yes;\n\tsetAttr ".ovrgb" -type "float3" 0.2 0.5 0.8 ;\n' + MANAGED.format(*managed))
                node = colors.text.find("aShape")[0]
                self.near(colors.of(node), want)
                colors.give(node, (0.25, 0.5, 0.75))
                self.near(colors.of(node), (0.25, 0.5, 0.75))
                colors.text.put(node, "overrideRGBColors", 0)
                colors.text.put(node, "overrideColor", 13)
                colors.values.forget()
                self.assertEqual(colors.of(node), (1.0, 0.0, 0.0))

    def test_a_color_from_elsewhere(self):
        """A shape takes it by its override, so no group's is over it; a joint by its wireframe color,
        which colors that joint alone."""
        colors = self.colors(
            'createNode transform -n "left";\n\tsetAttr ".ove" yes;\n\tsetAttr ".ovc" 6;\n'
            'createNode transform -n "a" -p "left";\ncreateNode nurbsCurve -n "aShape" -p "a";\ncreateNode transform -n "b" -p "left";\ncreateNode nurbsCurve -n "bShape" -p "b";\n'
            'createNode joint -n "hip";\ncreateNode joint -n "knee" -p "hip";\n'
        )
        curve, beside, hip, knee = (colors.text.find(name)[0] for name in ("aShape", "bShape", "hip", "knee"))
        for node in (curve, hip):
            colors.give(node, (0.9, 0.35, 0.1))
            self.near(colors.of(node), (0.9, 0.35, 0.1))
        self.assertEqual((colors.of(beside), colors.of(knee)), ((0.0, 0.0, 1.0), None))
        self.assertEqual(sorted(colors.values.settings(curve)), ["overrideColorRGB", "overrideEnabled", "overrideRGBColors"])
        self.assertEqual(sorted(colors.values.settings(hip)), ["useObjectColor", "wireColorRGB"])

    @staticmethod
    def eight_bits(seen):
        """What an app of eight bits a number holds of the color *seen*."""
        return tuple(round(v * 255.0) / 255.0 for v in seen)

    def test_a_color_is_written_by_digits_that_come_back(self):
        """Through single precision, which Maya has, and eight bits: a pure green's too, whose other two are
        next to nothing beside it."""
        views = ("", MANAGED.format("yes", "Un-tone-mapped (sRGB)", "ACEScg"), MANAGED.format("yes", "Raw (sRGB)", "ACEScg"), MANAGED.format("no", ACES, "ACEScg"))
        shades = [(a / 5.0, b / 5.0, c / 5.0) for a in range(6) for b in range(6) for c in range(6)] + [(0.9019608, 0.1019608, 0.3137), (0.01, 0.003, 0.02)]
        for view in views:
            colors, once_more = self.colors(view + CURVE), []
            single = colors._single
            for held in (self.eight_bits, single):
                for shade in shades:
                    numbers = colors.written(held(shade), held)
                    again = colors.written(held(colors.seen(numbers)), held)
                    if single(again) != single(numbers):
                        once_more.append((shade, numbers, again))
            self.assertLessEqual(len(once_more), 1, (view, once_more))  # at the edge of what a view shows
        colors = self.colors(CURVE)
        for typed in ((0.5, 0.2, 0.1), (0.3, 0.45, 0.2), (0.75, 0.75, 0.75)):
            self.assertEqual(colors.written(colors._single(colors.seen(typed)), colors._single), typed)

    def test_what_a_color_says_by_itself(self):
        """The settings a color would be written as, and no other, are plain; and no more where what holds the
        color has not the bits for the digits."""
        colors = ptk.MaColors(ptk.MaEval(ptk.MaText.parse(self.fixture("ma_color_alone.ma.gz"))))
        override, wire = ("overrideEnabled", "overrideRGBColors", "overrideColorRGB"), ("useObjectColor", "wireColorRGB")

        def plain(name, held=tuple):
            node = colors.text.find(name)[0]
            seen = colors.of(node)
            return () if seen is None else colors.plain(node, held(seen), (), held)

        got = {node.name: plain(node.name) for node in colors.text.nodes.values() if node.type in ("nurbsCurve", "joint")}
        want = {**dict.fromkeys(("plainShape", "heldShape", "bothShape", "bothShape1", "mixedShape", "footDrawShape"), override), **dict.fromkeys(("hip", "knee"), wire)}
        self.assertEqual({name: said for name, said in got.items() if said}, want)
        self.assertEqual({name for name in want if plain(name, self.eight_bits)}, {"hip", "footDrawShape"})
        shape = colors.text.find("plainShape")[0]
        self.assertEqual(colors.plain(shape, (0.9, 0.1, 0.1)), ())  # it says another
        colors.give(shape, (0.9, 0.1, 0.1))
        self.assertEqual(colors.plain(shape, (0.9, 0.1, 0.1)), override)  # what is written is what is asked

    def test_a_color_taken_off(self):
        colors = self.colors(
            'createNode transform -n "left";\n\tsetAttr ".ove" yes;\n\tsetAttr ".ovc" 6;\n'
            'createNode transform -n "a" -p "left";\ncreateNode nurbsCurve -n "aShape" -p "a";\n\tsetAttr ".uoc" 1;\n\tsetAttr ".oc" 2;\n'
            'createNode transform -n "b";\ncreateNode nurbsCurve -n "bShape" -p "b";\n\tsetAttr ".uoc" 1;\n\tsetAttr ".oc" 2;\n'
        )
        for name in ("aShape", "bShape"):
            node = colors.text.find(name)[0]
            self.assertIsNotNone(colors.of(node))
            colors.give(node, None)
            self.assertIsNone(colors.of(node))
        self.assertEqual(colors.of(colors.text.find("left")[0]), (0.0, 0.0, 1.0))

    def test_how_one_plays(self):
        """A switch or an index that is keyed or driven chooses among colors by a formula, which gives at
        each frame what is drawn; an RGB that moves is no such choice."""
        colors = ptk.MaColors(ptk.MaEval(ptk.MaText.parse(self.fixture("ma_colors.ma.gz"))))
        frames, played = json.loads(self.fixture("ma_colors.json.gz"))["frames"], {}
        for name in frames["1"]:
            node = colors.text.find(name)[0]
            told = colors.plays(node)
            if told is None:
                continue
            played[name] = {(at.name, plug) for at, plug in told.reads.values()}
            for frame, held in frames.items() if told.formula else ():
                colors.values.go(float(frame))
                number = eval(told.formula, {}, {word: colors.values.number(*read) for word, read in told.reads.items()})
                self.near(told.colors[int(number + 0.5)], held.get(name, frames["1"][name]), (name, frame), by=1e-4)
            colors.values.go(1.0)
        self.assertEqual(
            played,
            {"keyedShape": {("keyedShape", "overrideColor")}, "drivenShape": {("drivenShape", "overrideColor")}, "switchedShape": {("switchedShape", "overrideEnabled")}, "warmedShape": set()},
        )
        told = colors.plays(colors.text.find("warmedShape")[0])
        self.assertEqual((told.formula, told.lit), ("", ("overrideColorRGB",)))

    def test_a_layers_member_given_a_color_is_drawn_in_it(self):
        colors = ptk.MaColors(ptk.MaEval(ptk.MaText.parse(self.fixture("ma_colors.ma.gz"))))
        node = colors.text.find("inRgbShape")[0]
        colors.give(node, (0.9, 0.35, 0.1))
        self.near(colors.of(node), (0.9, 0.35, 0.1))

    def test_a_joint_under_an_override_that_colors_it(self):
        colors = self.colors('createNode transform -n "left";\n\tsetAttr ".ove" yes;\n\tsetAttr ".ovc" 6;\ncreateNode joint -n "hip" -p "left";\ncreateNode joint -n "knee" -p "hip";\n')
        hip, knee = (colors.text.find(name)[0] for name in ("hip", "knee"))
        colors.give(hip, (0.9, 0.35, 0.1))
        colors.give(knee, (0.0, 0.0, 1.0))
        self.near(colors.of(hip), (0.9, 0.35, 0.1))
        self.near(colors.of(knee), (0.0, 0.0, 1.0))

    def test_two_are_one_to_an_eye(self):
        same = ptk.MaColors.same
        self.assertTrue(same((0.5, 0.5, 0.5), (0.5019, 0.5, 0.5)) and same(None, None))
        self.assertFalse(same((0.5, 0.5, 0.5), (0.503, 0.5, 0.5)) or same(None, (0.0, 0.0, 0.0)))


    def test_a_color_given_at_one_place_is_that_places(self):
        colors, _frames = self.places()
        text = colors.text
        shape = text.find("ringShape")[0]
        one, other = (text.find(name)[0] for name in ("ring", "ringToo"))
        said = colors.free(shape)
        self.assertEqual(said, {"overrideEnabled": True, "overrideRGBColors": False, "overrideColor": 17})
        self.assertTrue(colors.give_place(one, (0.9, 0.1, 0.1)))
        self.assertTrue(colors.give_place(other, None, said))  # what the shape said, an index an index
        self.near(colors.of(shape, [one.id, shape.id]), (0.9, 0.1, 0.1))
        self.near(colors.of(shape, [other.id, shape.id]), (1.0, 1.0, 0.0))
        self.assertEqual(int(colors.values.number(other, "overrideColor")), 17)
        self.assertTrue(colors.give_place(other, None))
        self.assertIsNone(colors.of(shape, [other.id, shape.id]))

    def test_what_plays_or_a_layer_has_is_left_as_it_is(self):
        colors, _frames = self.places()
        find = lambda name: colors.text.find(name)[0]  # noqa: E731
        self.assertIsNone(colors.free(find("usedShape")))
        self.assertIsNone(colors.free(find("unseenShape")))
        self.assertFalse(colors.give_place(find("inFlash"), (0.9, 0.1, 0.1)))
        self.assertFalse(colors.give_place(find("both"), (0.9, 0.1, 0.1)))  # its override is keyed on and off

    def test_a_color_given_over_one_that_plays_stands_still(self):
        colors, _frames = self.places()
        for name in ("usedShape", "shownAsShape", "eitherShape", "bothShape", "spareShape", "inFlashShape"):
            with self.subTest(name=name):
                node = colors.text.find(name)[0]
                self.assertIsNotNone(colors.plays(node))
                colors.give(node, (0.2, 0.4, 0.6))
                self.near(colors.of(node), (0.2, 0.4, 0.6))
                self.assertIsNone(colors.plays(node))
        node = colors.text.find("unseenShape")[0]  # it blinks by that override, and does still
        colors.give(node, (0.2, 0.4, 0.6))
        self.assertIn("overrideEnabled", node.sources)
        self.near(colors.of(node), (0.2, 0.4, 0.6))

    def test_an_override_given_a_color_says_that_alone(self):
        colors = self.colors(
            'createNode transform -n "a";\ncreateNode nurbsCurve -n "aShape" -p "a";\n\tsetAttr ".ovdt" 2;\n\tsetAttr ".ovlod" 1;\n\tsetAttr ".ovv" no;\n'
            'createNode transform -n "b";\ncreateNode nurbsCurve -n "bShape" -p "b";\n\tsetAttr ".ove" yes;\n\tsetAttr ".ovs" no;\n\tsetAttr ".ovdt" 1;\n'
        )
        first, second = (colors.text.find(name)[0] for name in ("aShape", "bShape"))
        for node in (first, second):
            colors.give(node, (0.2, 0.4, 0.6))
            self.near(colors.of(node), (0.2, 0.4, 0.6))
        said = [[colors.values.number(node, plug, 1.0) for plug in ("overrideDisplayType", "overrideLevelOfDetail", "overrideVisibility", "overrideShading")] for node in (first, second)]
        self.assertEqual(said, [[0, 0, 1, 1], [0, 0, 1, 0]])  # what was in force stays, but the way it hid the color

    def test_who_gave_a_color(self):
        colors, _frames = self.places()
        find = lambda name: colors.text.find(name)[0]  # noqa: E731
        kid, shape = find("kidLine"), find("kidLineShape")
        ways = [[*way, shape.id] for way in colors.text.chains(kid.id)]
        self.assertEqual([colors.giver(shape, way).name for way in ways], ["pairA", "pairB"])
        self.assertEqual([colors.says(shape, way, "pairA") for way in ways], [True, False])
        self.assertEqual(colors.giver(find("inFlashShape")).name, "flash")
        self.assertIsNone(colors.giver(find("ringShape")))  # its own
        self.assertTrue(colors.says(find("ringShape")))
        self.assertFalse(colors.says(find("mainShape")))


if __name__ == "__main__":
    unittest.main()

# !/usr/bin/python
# coding=utf-8
"""A ``.ma``'s materials where the scene gives one a number: a map's gain, read
(``MaMaterials``) and built (``MaShading``). The rest of a material's reading is
held by ``test_ma_file`` and ``test_material_walk``."""

import math
import os
import random
import tempfile
import unittest
from unittest import mock

import pythontk as ptk
from pythontk import MaMaterials, MaShading, MaText, UvPlacement
from pythontk.file_utils.ma_file.ma_rig_reading import MaRigReading
from pythontk.file_utils.ma_file.ma_scene import MaTextScene

#: A plane whose image fades by what its rig gives: the image's alpha times a product of
#: a control's attribute and an expression's output, as a contact-shadow rig wires it.
HEAD = """currentUnit -l centimeter -a degree -t film;
createNode transform -n "plane";
	addAttr -ci true -sn "opacity" -ln "opacity" -min 0 -max 1 -at "double";
	setAttr -k on ".opacity" 0.8;
createNode mesh -n "planeShape" -p "plane";
createNode expression -n "fade_expr";
	setAttr -s 2 ".out";
createNode file -n "tex";
	setAttr ".ftn" -type "string" "O:/t/shadow.png";
createNode place2dTexture -n "placed";
createNode multiplyDivide -n "over";
createNode standardSurface -n "mat";
createNode shadingEngine -n "matSG";
connectAttr "placed.o" "tex.uv";
connectAttr "tex.oc" "mat.bc";
connectAttr "tex.oa" "over.i1x";
connectAttr "tex.oa" "over.i1y";
connectAttr "tex.oa" "over.i1z";
connectAttr "over.o" "mat.op";
connectAttr "mat.oc" "matSG.ss";
connectAttr "planeShape.iog" "matSG.dsm" -na;
"""
RIG = """createNode multDoubleLinear -n "fade";
connectAttr "plane.opacity" "fade.i1";
connectAttr "fade_expr.out[1]" "fade.i2";
connectAttr "fade.o" "over.i2x";
connectAttr "fade.o" "over.i2y";
connectAttr "fade.o" "over.i2z";
"""


class _Case(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.folder = held.name

    def read(self, text):
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        scene = MaTextScene(MaText.load(path))
        return MaMaterials(scene, path), scene.scene.find("mat")[0]

    @staticmethod
    def maps(reading):
        return {stated["channel"]: stated for stated in reading["maps"]}

    @staticmethod
    def untold(reading, channel):
        return [line for line in reading.get("unread") or () if line.startswith(f"{channel}:")]


class TestASceneNumberOnAMap(_Case):
    """A plane's fade, an image's alpha times what its rig gives, read as two images mixed:
    the map never left its file. Added: 2026-12-19"""

    def test_a_map_times_what_the_scene_gives_is_that_map_and_its_gain_is_held(self):
        materials, shader = self.read(HEAD + RIG)
        reading = materials.reading(shader)
        opacity = self.maps(reading)["opacity"]
        self.assertEqual((opacity["file"], opacity.get("output")), ("O:/t/shadow.png", "a"))
        self.assertNotIn("scale", opacity, "a number the file does not state is none of the map's")
        self.assertEqual(self.untold(reading, "opacity"), [])
        self.assertEqual(materials.gains(shader), {"opacity": ("over", "input2")})
        self.assertEqual(ptk.MaterialReading.check({"name": "mat", "family": "pbr", "maps": [opacity]}), [])

    def test_the_scene_past_a_material_is_none_of_its_network(self):
        materials, shader = self.read(HEAD + RIG)
        self.assertEqual(sorted(node.name for node in materials.network(shader)), ["mat", "over", "placed", "tex"])

    def test_a_number_the_multiply_holds_is_the_gain(self):
        materials, shader = self.read(HEAD + 'setAttr "over.i2" -type "float3" 0.5 0.5 0.5;\n')
        self.assertEqual(self.maps(materials.reading(shader))["opacity"].get("scale"), 0.5)
        self.assertEqual(materials.gains(shader), {"opacity": ("over", "input2")})

    def test_a_multiply_by_one_states_no_scale_and_holds_the_gain(self):
        materials, shader = self.read(HEAD)
        self.assertNotIn("scale", self.maps(materials.reading(shader))["opacity"])
        self.assertEqual(materials.gains(shader), {"opacity": ("over", "input2")})

    def test_a_map_no_multiply_follows_has_no_gain(self):
        direct = "".join(f'connectAttr "tex.oa" "mat.op{axis}";\n' for axis in "rgb")
        materials, shader = self.read(HEAD.replace('connectAttr "over.o" "mat.op";\n', direct))
        self.assertIn("opacity", self.maps(materials.reading(shader)))
        self.assertEqual(materials.gains(shader), {})

    def test_math_on_what_the_scene_gives_is_one_number_too(self):
        text = HEAD + (
            'createNode plusMinusAverage -n "sum";\n'
            'connectAttr "plane.opacity" "sum.i1[0]";\n'
            'connectAttr "fade_expr.out[1]" "sum.i1[1]";\n'
            + "".join(f'connectAttr "sum.o1" "over.i2{axis}";\n' for axis in "xyz")
        )
        materials, shader = self.read(text)
        self.assertIn("opacity", self.maps(materials.reading(shader)))
        self.assertEqual(materials.gains(shader), {"opacity": ("over", "input2")})
        self.assertNotIn("sum", [node.name for node in materials.network(shader)])

    def test_what_samples_the_surface_is_no_number(self):
        # Neither a sampler nor a texture the scene drives gives one number for the frame.
        cases = {
            "samplerInfo": 'createNode samplerInfo -n "eye";\n'
            + "".join(f'connectAttr "eye.fr" "over.i2{axis}";\n' for axis in "xyz"),
            "ramp": 'createNode ramp -n "band";\nconnectAttr "plane.opacity" "band.cel[0].ep";\n'
            + "".join(f'connectAttr "band.oa" "over.i2{axis}";\n' for axis in "xyz"),
        }
        for name, text in cases.items():
            with self.subTest(name):
                materials, shader = self.read(HEAD + text)
                reading = materials.reading(shader)
                self.assertNotIn("opacity", self.maps(reading))
                self.assertEqual(len(self.untold(reading, "opacity")), 1)
                self.assertEqual(materials.gains(shader), {})

    def test_a_keyed_input_of_the_shader_keeps_its_value(self):
        # A key on the shader's own input is the scene's number there, read at what the
        # file gives now: it was lost from the reading. Added: 2026-12-19
        keyed = 'setAttr "mat.sr" 0.35;\ncreateNode animCurveTU -n "rough";\n\tsetAttr -s 2 ".ktv[0:1]"  1 0.35 10 0.35;\nconnectAttr "rough.o" "mat.sr";\n'
        materials, shader = self.read(HEAD + keyed)
        reading = materials.reading(shader)
        self.assertAlmostEqual(reading["props"]["roughness"], 0.35)
        self.assertEqual(self.untold(reading, "roughness"), [])

    def test_a_number_in_a_maps_place_is_no_map_and_nothing_is_said(self):
        text = HEAD.replace('connectAttr "over.o" "mat.op";\n', "") + "".join(
            f'connectAttr "plane.opacity" "mat.op{axis}";\n' for axis in "rgb"
        )
        materials, shader = self.read(text)
        reading = materials.reading(shader)
        self.assertNotIn("opacity", self.maps(reading))
        self.assertEqual(self.untold(reading, "opacity"), [])


class TestAPlacement(unittest.TestCase):
    def test_a_placement_is_read_by_its_own_attributes(self):
        spread = random.Random(4)
        pair = lambda low, high: (spread.uniform(low, high), spread.uniform(low, high))  # noqa: E731
        for _ in range(50):
            size, inside, frame = spread.uniform(0.2, 2.0), (pair(0.2, 3.0), pair(-1.0, 1.0), spread.uniform(-180.0, 180.0)), (pair(-1.0, 1.0), 90.0 * spread.randint(-4, 4))
            numbers = dict(zip(("repeatUV", "offset", "rotateUV"), inside), coverage=(size, 1.0), translateFrame=frame[0], rotateFrame=frame[1])
            self.assertEqual(MaMaterials.placement_of(numbers), UvPlacement.from_centered(*inside).within((size, 1.0), *frame))
        self.assertEqual(MaMaterials.placement_of({}), UvPlacement())
        self.assertEqual(MaMaterials.placement_of({"coverage": (0.0, -1.0)}), UvPlacement())  # it covers the whole
        self.assertIsNone(MaMaterials.placement_of({"coverage": (0.5, 1.0), "rotateFrame": 30.0}))


class TestTheClassicShaders(_Case):
    """A Lambert, a Blinn, a Phong or a Surface Shader stated no value of its own: its color
    came by a second rule that left the diffuse out, and what was keyed of it was lost with
    nothing said. Added: 2026-12-21"""

    def props(self, kind, said="", more=""):
        materials, shader = self.read(
            f'createNode {kind} -n "mat";\n{said}createNode shadingEngine -n "matSG";\nconnectAttr "mat.oc" "matSG.ss";\n{more}'
        )
        return materials.reading(shader).get("props") or {}

    def near(self, props, **want):
        for name, value in want.items():
            with self.subTest(value=name):
                got = props[name] if isinstance(value, list) else [props[name]]
                for a, b in zip(got, value if isinstance(value, list) else [value]):
                    self.assertAlmostEqual(a, b, 6)

    def test_each_states_what_it_is_made_with(self):
        self.near(self.props("lambert"), base_color=[0.5] * 3, base_weight=0.8, emission_color=[0.0] * 3, emission_weight=1.0, opacity=[1.0] * 3, specular_weight=0.0)
        self.near(self.props("blinn"), base_weight=0.8, specular_color=[0.5] * 3, roughness=0.3)
        self.near(self.props("phong"), specular_color=[0.5] * 3, roughness=math.sqrt(2.0 / 22.0))
        self.near(self.props("phongE"), roughness=0.5)
        self.near(self.props("surfaceShader"), base_color=[0.0] * 3, opacity=[1.0] * 3, specular_weight=0.0)

    def test_what_a_person_set_is_stated(self):
        said = '\tsetAttr ".c" -type "float3" 1 0.5 0;\n\tsetAttr ".dc" 0.6;\n\tsetAttr ".it" -type "float3" 0.25 0.25 0.25;\n'
        self.near(self.props("lambert", said), base_color=[1.0, 0.5, 0.0], base_weight=0.6, opacity=[0.75] * 3)

    def test_a_value_is_set_back_by_the_row_that_read_it(self):
        from pythontk import MaterialWalk

        row = MaMaterials.NODE_TABLE["phong"]
        said = MaterialWalk.inputs(row, {"opacity": [0.25] * 3, "roughness": math.sqrt(2.0 / 22.0)})
        self.assertEqual(said["transparency"], [0.75] * 3)
        self.assertAlmostEqual(said["cosinePower"], 20.0, 6)

    def test_an_older_scenes_default_is_still_the_default(self):
        scene = MaText.new()
        (shader,) = scene.find("lambert1")
        self.assertTrue(MaShading.as_maya_makes(scene, shader))


class TestTheShaderAMaterialNames(_Case):
    """Every material was written as a Standard Surface: a Lambert, a Phong or a Surface
    Shader came home as another shader, a flat one lit. Added: 2026-12-22"""

    ROCK = {"family": "pbr", "maps": [{"channel": "baseColor", "file": "C:/t/rock.png"}]}

    def trip(self, entry):
        """*entry* written, read again: ``(the shader, its reading, the writer)``."""
        scene = MaText.new()
        shading = MaShading(scene)
        shading.material("mat", {"name": "mat", **entry})
        self.unmade = shading.notices
        path = scene.write(os.path.join(self.folder, "kinds.ma"))
        read = MaTextScene(MaText.load(path))
        materials, shader = MaMaterials(read, path), read.scene.find("mat")[0]
        return shader, materials.reading(shader), read.scene

    def near(self, props, **want):
        for name, value in want.items():
            with self.subTest(value=name):
                got, value = (part if isinstance(part, (list, tuple)) else [part] for part in (props[name], value))
                self.assertEqual(len(got), len(value))
                for a, b in zip(got, value):
                    self.assertAlmostEqual(a, b, 5)

    def test_each_comes_home_as_itself(self):
        for kind in ("standardSurface", "openPBRSurface", "lambert", "blinn", "phong", "phongE"):
            with self.subTest(kind):
                props = {"base_color": [0.2, 0.4, 0.6], "base_weight": 0.7, "opacity": [0.75] * 3}
                shader, reading, _scene = self.trip({"shader_type": kind, "props": props})
                self.assertEqual(shader.type, kind)
                self.assertAlmostEqual(ptk.MaterialFamilies.opacity_scalar(reading["props"].pop("opacity")), 0.75, 6)
                self.near(reading["props"], base_color=props["base_color"], base_weight=0.7)

    def test_an_unlit_one_is_a_surface_shader(self):
        shader, reading, _scene = self.trip({"unlit": True, "props": {"base_color": [0.2, 0.4, 0.6], "opacity": [0.25] * 3}})
        self.assertEqual(shader.type, "surfaceShader")
        self.assertTrue(reading["unlit"])
        self.near(reading["props"], base_color=[0.2, 0.4, 0.6], opacity=[0.25] * 3)

    def test_a_lit_one_does_not_say_it_is_unlit(self):
        self.assertNotIn("unlit", self.trip({"shader_type": "lambert", "props": {}})[1])

    def test_a_shader_with_no_base_weight_has_it_in_its_color(self):
        _shader, reading, _scene = self.trip({"unlit": True, "props": {"base_color": [0.2, 0.4, 0.6], "base_weight": 0.5}})
        self.near(reading["props"], base_color=[0.1, 0.2, 0.3])

    def test_its_base_weight_goes_onto_its_map(self):
        _shader, reading, _scene = self.trip({"unlit": True, "props": {"base_weight": 0.5}, **self.ROCK})
        self.assertAlmostEqual(self.maps(reading)["baseColor"]["scale"], 0.5, 6)

    def test_each_takes_its_maps(self):
        cut = {"channel": "opacity", "file": "C:/t/leaf.png", "output": "a"}
        for kind in ("standardSurface", "openPBRSurface", "lambert", "blinn", "phong", "surfaceShader"):
            for more in ({}, {"scale": -1.0, "bias": 1.0}, {"scale": 0.5}):
                with self.subTest(kind=kind, **more):
                    said = {"unlit": True} if kind == "surfaceShader" else {"shader_type": kind}
                    maps = [*self.ROCK["maps"], {**cut, **more}]
                    shader, reading, _scene = self.trip({"family": "pbr", "maps": maps, **said})
                    self.assertEqual((shader.type, self.unmade), (kind, []))
                    found = self.maps(reading)
                    self.assertEqual(set(found), {"baseColor", "opacity"})
                    self.assertEqual(found["opacity"].get("output", "rgb"), "a")
                    self.assertAlmostEqual(found["opacity"].get("scale", 1.0), more.get("scale", 1.0), 6)
                    self.assertAlmostEqual(found["opacity"].get("bias", 0.0), more.get("bias", 0.0), 6)

    def test_one_image_is_one_node_whichever_map_is_told_first(self):
        # An alpha told before the color was read as data, so its image was a second node.
        cut = {"channel": "opacity", "file": "C:/t/rock.png", "output": "a"}
        for maps in ([*self.ROCK["maps"], cut], [cut, *self.ROCK["maps"]]):
            with self.subTest(first=maps[0]["channel"]):
                _shader, reading, scene = self.trip({"family": "pbr", "maps": maps})
                self.assertEqual(len([node for node in scene.nodes.values() if node.type == "file"]), 1)
                self.assertEqual(set(self.maps(reading)), {"baseColor", "opacity"})

    def test_an_opacity_one_plug_drives_is_one_number(self):
        fade = "".join(f'connectAttr "plane.opacity" "mat.op{part}";\n' for part in "rgb")
        materials, shader = self.read(HEAD.replace('connectAttr "over.o" "mat.op";\n', fade))
        self.assertEqual(materials.driven(shader), {"opacity.value": ("mat", "opacity", 1.0, 0.0)})
        materials, shader = self.read(HEAD.replace('connectAttr "over.o" "mat.op";\n', fade.replace("plane.opacity\" \"mat.opb", "plane.ty\" \"mat.opb")))
        # Three plugs: no one number, so no rig's record holds it, and the reader says so.
        self.assertEqual(materials.driven(shader), {})
        self.assertEqual(materials.held_still(shader), ["mat.opacityB", "mat.opacityG", "mat.opacityR"])

    def test_one_number_drives_each_part_of_a_color(self):
        shading = MaShading(MaText.new())
        shader = shading.shader_of(shading.material("mat", {"name": "mat", "unlit": True}))
        node, plugs = shading.value(shader, "opacity")
        self.assertEqual((node, plugs), (shader, [(f"outTransparency{part}", -1.0, 1.0) for part in "RGB"]))

    def test_a_normal_map_goes_where_the_shader_has_one(self):
        maps = [{"channel": "normal", "file": "C:/t/rock_n.png"}]
        for kind in ("standardSurface", "openPBRSurface", "lambert", "blinn"):
            with self.subTest(kind):
                shader, reading, _scene = self.trip({"shader_type": kind, "family": "pbr", "maps": maps})
                self.assertEqual((shader.type, self.unmade), (kind, []))
                self.assertIn("normal", self.maps(reading))

    def test_what_the_shader_cannot_say_makes_it_a_standard_surface(self):
        rough = [{"channel": "roughness", "file": "C:/t/rock_r.png"}]
        cases = {
            "a metal": {"shader_type": "lambert", "props": {"metallic": 1.0}},
            "a coat": {"shader_type": "phong", "props": {"coat_weight": 0.5}},
            "a highlight": {"shader_type": "lambert", "props": {"specular_weight": 1.0}},
            "a map with no input": {"shader_type": "lambert", "maps": rough, "family": "pbr"},
            "a map its input takes no image for": {"shader_type": "phong", "maps": rough, "family": "pbr"},
            "a shader of a plug-in": {"shader_type": "aiStandardSurface", "props": {}},
            "none named": {"props": {}},
        }
        for name, entry in cases.items():
            with self.subTest(name):
                self.assertEqual(self.trip(entry)[0].type, "standardSurface")

    def test_a_highlight_at_rest_is_no_reason(self):
        self.assertEqual(self.trip({"shader_type": "lambert", "props": {"specular_weight": 0.0}})[0].type, "lambert")
        self.assertEqual(self.trip({"shader_type": "phong", "props": {"specular_weight": 1.0}})[0].type, "phong")


class TestNamesAPersonGave(_Case):
    """A ``file``, its ``place2dTexture`` and a shading group came back from a round trip
    under the writer's names (``cart_shadow_tex`` as ``file1``): a name a person gave is
    stated; one the file's app makes up is not, so the other app's own stands for it.
    Added: 2026-12-20"""

    def test_a_given_name_is_stated_under_what_its_node_is(self):
        materials, shader = self.read(HEAD)
        base = self.maps(materials.reading(shader))["baseColor"]
        self.assertEqual(base["names"], {"image": "tex", "placement": "placed"})
        opacity = self.maps(materials.reading(shader))["opacity"]
        self.assertEqual(opacity["names"], {"image": "tex", "placement": "placed", "multiply": "over"})
        self.assertNotIn("group", materials.entry(shader), "matSG is the app's own name for mat's group")

    def test_a_name_the_app_makes_up_is_not(self):
        text = HEAD.replace('"tex', '"file3').replace('"placed', '"place2dTexture7').replace('"over', '"multiplyDivide2')
        materials, shader = self.read(text.replace('"matSG', '"wood_set'))
        for stated in materials.reading(shader)["maps"]:
            self.assertNotIn("names", stated)
        self.assertEqual(materials.entry(shader)["group"], "wood_set")

    def test_a_group_in_its_shaders_namespace_is_still_the_apps_own(self):
        self.assertIsNone(MaMaterials.given_name("prop:brassSG", "shadingEngine", "prop:brass"))
        self.assertIsNone(MaMaterials.given_name("prop:brassSG2", "shadingEngine", "|prop:brass"))
        self.assertEqual(MaMaterials.given_name("prop:brass_set", "shadingEngine", "prop:brass"), "prop:brass_set")
        self.assertIsNone(MaMaterials.given_name("prop:file12", "file"))


class TestAGainBuilt(_Case):
    """A map with a gain was refused by the one writer of a ``.ma``'s materials.
    Added: 2026-12-19"""

    def there_and_back(self, maps):
        scene = MaText.new()
        shading = MaShading(scene)
        shading.material("mat", {"name": "mat", "family": "pbr", "maps": maps})
        path = scene.write(os.path.join(self.folder, "mat.ma"))
        read = MaTextScene(MaText.load(path))
        materials, shader = MaMaterials(read, path), read.scene.find("mat")[0]
        return shading.notices, self.maps(materials.reading(shader)), materials.gains(shader)

    def test_a_gain_is_a_multiply_after_the_image(self):
        stated = {"channel": "opacity", "file": "O:/t/shadow.png", "output": "a", "scale": 0.5}
        notices, maps, gains = self.there_and_back([{"channel": "baseColor", "file": "O:/t/shadow.png"}, stated])
        self.assertEqual(notices, [])
        self.assertEqual(maps["opacity"], stated)
        self.assertEqual(gains, {"opacity": ("multiplyDivide1", "input2")})

    def test_a_gain_goes_over_an_inversion(self):
        stated = {"channel": "roughness", "file": "O:/t/gloss.png", "scale": -0.5, "bias": 0.5}
        notices, maps, _gains = self.there_and_back([stated])
        self.assertEqual((notices, maps["roughness"]), ([], stated))

    def test_every_scale_and_bias_is_built(self):
        # A gain, an inversion and a gain make any pair: none is refused.
        for scale, bias in ((-0.5, 1.0), (2.0, 0.25), (-3.0, 0.5)):
            with self.subTest(scale=scale, bias=bias):
                stated = {"channel": "roughness", "file": "O:/t/gloss.png", "scale": scale, "bias": bias}
                notices, maps, _gains = self.there_and_back([stated])
                self.assertEqual(notices, [])
                self.assertAlmostEqual(maps["roughness"]["scale"], scale)
                self.assertAlmostEqual(maps["roughness"]["bias"], bias)

    def test_the_gain_of_a_map_is_found_or_made_at_one(self):
        scene = MaText.new()
        shading = MaShading(scene)
        maps = [{"channel": "opacity", "file": "O:/t/shadow.png", "output": "a"}, {"channel": "roughness", "file": "O:/t/gloss.png", "scale": 0.25}]
        shader = shading.shader_of(shading.material("mat", {"name": "mat", "family": "pbr", "maps": maps}))
        self.assertIsNone(shading.gain(shader, "metallic"), "no map, no gain")
        held, plugs = shading.gain(shader, "roughness")
        self.assertEqual((held.type, held.values.get("input2X"), plugs), ("multiplyDivide", 0.25, ("input2X", "input2Y", "input2Z")))
        made, plugs = shading.gain(shader, "opacity")
        self.assertEqual((made.type, plugs), ("multiplyDivide", ("input2X", "input2Y", "input2Z")))
        self.assertIsNot(made, held)
        self.assertIs(shading.gain(shader, "opacity")[0], made, "made once")
        path = scene.write(os.path.join(self.folder, "mat.ma"))
        read = MaTextScene(MaText.load(path))
        materials, again = MaMaterials(read, path), read.scene.find("mat")[0]
        stated = self.maps(materials.reading(again))
        self.assertEqual(stated["opacity"], maps[0], "a gain of one is none of the map's")
        self.assertEqual(stated["roughness"], maps[1])
        self.assertEqual(materials.gains(again), {"opacity": (made.name, "input2"), "roughness": (held.name, "input2")})


#: The fade's rig: an expression of the plane's height, one output to the plane's size and
#: one to the fade's product.
SOLVED = """setAttr "fade_expr.ixp" -type "string" "float $h = .I[0];\\n.O[0] = 1.0 + $h * 0.5;\\n.O[1] = clamp(0.0, 1.0, 1.0 - $h / 4.0);";
connectAttr "plane.ty" "fade_expr.in[0]";
connectAttr "fade_expr.out[0]" "plane.sx";
"""


class TestAGainTheRigDrives(_Case):
    """What a rig gives a map's gain is one record of the rig's, on the material's own
    plug ``<material>.<channel>.gain``: the fade crosses live. Added: 2026-12-19"""

    def graph(self, text):
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return ptk.MaReading(path).graph()

    def gain(self, graph):
        return [record for record in graph["records"] if record["target"] == "/mat.opacity.gain"]

    def test_a_material_is_told_by_its_shader_whatever_it_is_called(self):
        """Regression, fixed 2026-12-29: one another app calls `mat.001` was told by that, which a duplicate
        made in Maya is called too: what drove one was built on the other."""
        given = 'createNode standardSurface -n "mat";\n\taddAttr -ci true -sn "givenName" -ln "givenName" -dt "string";\n\tsetAttr ".givenName" -type "string" "mat.001";\n'
        nodes = {node["id"]: node for node in self.graph((HEAD + RIG + SOLVED).replace('createNode standardSurface -n "mat";\n', given))["nodes"]}
        self.assertEqual(nodes["/mat"], {"id": "/mat", "path": "mat", "kind": "material"})

    def test_a_network_into_the_gain_is_one_record_on_the_materials_plug(self):
        graph = self.graph(HEAD + RIG + SOLVED)
        self.assertEqual(ptk.RigGraph.from_dict(graph).problems(), [])
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(nodes.get("/mat"), {"id": "/mat", "path": "mat", "kind": "material"})
        records = self.gain(graph)
        self.assertEqual(len(records), 1, "its three parts are fed alike: one number")
        record = records[0]
        self.assertEqual((record["shape"], record["op"]), ("channel", "expr"))
        read = {source["role"]: source["plug"] for source in record["sources"]}
        self.assertEqual(sorted(read.values()), ["/plane.opacity", "/plane.translate.y"])
        value = ptk.RigProgram.value(record["params"]["expr"], {role: {"/plane.opacity": 0.8, "/plane.translate.y": 2.0}[plug] for role, plug in read.items()})
        self.assertAlmostEqual(value, 0.4)
        self.assertIn("multDoubleLinear:fade", record["provenance"])
        self.assertNotIn("fade", graph["source"]["inert"].get("multDoubleLinear", ()))

    def test_the_rig_to_build_and_its_apparatus_read_the_same_graph(self):
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + RIG + SOLVED)
        reading = ptk.MaReading(path)
        built = reading.rig()["graph"]
        self.assertEqual([record["id"] for record in built["records"]], [record["id"] for record in reading.graph()["records"]])
        self.assertEqual(len(self.gain(built)), 1, "the section a receiver builds holds the gain's record")
        self.assertNotIn("fade", "".join(reading.machinery()), "what holds the gain is the material's, no apparatus")

    def test_the_rig_is_read_once_for_the_graph_the_section_and_the_apparatus(self):
        # The section to build read the rig again, and what lies past the tree was
        # worked out again for each read of it. Added: 2026-12-19
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + RIG + SOLVED)
        reading = ptk.MaReading(path)
        with mock.patch.object(MaRigReading, "graph", autospec=True, side_effect=MaRigReading.graph) as read, mock.patch.object(
            MaMaterials, "gains", autospec=True, side_effect=MaMaterials.gains
        ) as gains:
            graph, section, _kinds = reading.graph(), reading.rig(), reading.machinery()
        self.assertEqual((read.call_count, gains.call_count), (1, 1))
        self.assertEqual(section["graph"]["records"], graph["records"])
        self.assertTrue(section["verify_samples"], "what a record moves is sampled from the one read")

    def test_a_number_of_the_scene_wired_straight_in_is_a_record_too(self):
        wired = "".join(f'connectAttr "plane.opacity" "over.i2{axis}";\n' for axis in "xyz")
        records = self.gain(self.graph(HEAD + wired))
        self.assertEqual(len(records), 1)
        self.assertEqual((records[0]["op"], records[0]["sources"][0]["plug"], records[0]["params"]["scale"]), ("linear", "/plane.opacity", 1.0))

    def test_an_expression_straight_into_the_gain_is_what_it_says(self):
        """One that says what its outputs are is its own words; one that counts is a program,
        and the gain its output."""
        wired = "".join(f'connectAttr "fade_expr.out[1]" "over.i2{axis}";\n' for axis in "xyz")
        again = SOLVED.replace(".O[0] = 1.0", "int $k; for ($k = 0; $k < 2; $k++) $h = $h * 1.0;\\n.O[0] = 1.0")
        self.assertNotEqual(again, SOLVED)
        for rig, op, plug in ((SOLVED, "expr", "/plane.translate.y"), (again, "linear", "/fade_expr.O[1]")):
            with self.subTest(op=op):
                (record,) = self.gain(self.graph(HEAD + rig + wired))
                self.assertEqual((record["op"], record["sources"][0]["plug"]), (op, plug))

    def test_a_gain_fed_in_part_is_no_record_and_is_said(self):
        # One part of the three fed, or the parts fed by two networks, is no one number:
        # it was read as the whole gain (one part driving three), or as two records on
        # one plug, the last winning. Added: 2026-12-19
        cases = {
            "one part": 'connectAttr "plane.opacity" "over.i2x";\n',
            "two networks": 'connectAttr "plane.opacity" "over.i2x";\n'
            + "".join(f'connectAttr "fade_expr.out[1]" "over.i2{axis}";\n' for axis in "yz"),
        }
        entry = {"id": "/mat", "path": "mat", "kind": "material"}
        for name, wired in cases.items():
            with self.subTest(name):
                graph = self.graph(HEAD + SOLVED + wired)
                self.assertEqual(self.gain(graph), [])
                self.assertIn("over", graph["source"]["inert"].get("multiplyDivide", ()), "what drives part of it is said")
                # Told of the gain all the same, the reading takes no part of it for the whole.
                path = os.path.join(self.folder, "a.ma")
                told = MaRigReading(MaTextScene(MaText.load(path)), {("over", "input2"): (entry, "opacity.gain")}).graph()
                self.assertEqual(self.gain(told), [])
                self.assertIn("over", told["source"]["inert"].get("multiplyDivide", ()))

    def test_a_material_worn_twice_is_one_node_and_one_record(self):
        twice = 'createNode transform -n "plane2";\ncreateNode mesh -n "planeShape2" -p "plane2";\nconnectAttr "planeShape2.iog" "matSG.dsm" -na;\n'
        graph = self.graph(HEAD + RIG + SOLVED + twice)
        self.assertEqual(len(self.gain(graph)), 1)
        self.assertEqual([node["id"] for node in graph["nodes"] if node.get("kind") == "material"], ["/mat"])

    def test_a_material_id_is_no_other_nodes(self):
        # A top-level node spelled as a material's name, and two materials spelled
        # alike (``ns:mat2`` and ``ns_mat2``), were each one id. Added: 2026-12-19
        def another(shader, n):
            text = HEAD.replace('"mat"', f'"{shader}"').replace('"mat.', f'"{shader}.').replace('"matSG', f'"sg{n}')
            for name in ("plane", "tex", "placed", "over", "fade_expr"):
                text = text.replace(f'"{name}', f'"{name}{n}')
            return "".join(line + "\n" for line in text.splitlines() if not line.startswith("currentUnit"))

        wires = "".join(f'connectAttr "plane{n}.opacity" "over{n}.i2{axis}";\n' for n in ("", "2", "3") for axis in "xyz")
        text = HEAD + another("ns:mat2", 2) + another("ns_mat2", 3) + 'createNode transform -n "mat";\n' + wires
        graph = self.graph(text)
        materials = {node["path"]: node["id"] for node in graph["nodes"] if node.get("kind") == "material"}
        self.assertEqual(sorted(materials), ["mat", "ns:mat2", "ns_mat2"])
        ids = [node["id"] for node in graph["nodes"]]
        self.assertEqual(len(ids), len(set(ids)), ids)
        self.assertNotEqual(materials["mat"], "/mat", "a top-level node is /mat")
        self.assertEqual(len({record["target"] for record in graph["records"] if record["target"].endswith(".gain")}), 3)

    def test_a_gain_nothing_of_the_scene_feeds_is_no_record(self):
        graph = self.graph(HEAD + SOLVED + 'setAttr "over.i2" -type "float3" 0.5 0.5 0.5;\n')
        self.assertEqual(self.gain(graph), [])
        self.assertNotIn("/mat", {node["id"] for node in graph["nodes"]})


class TestAShadersOwnNumbersTheRigDrives(_Case):
    """A number the shader holds beside its maps, worked out by the scene, is the rig's
    record on the material's plug ``<value>.value``. It arrived as the number it held, and
    its driver was lost, unsaid. Fixed: 2026-12-22"""

    graph = TestAGainTheRigDrives.graph
    RIG = """
createNode transform -n "dial";
createNode multDoubleLinear -n "half";
\tsetAttr ".i2" 0.5;
connectAttr "dial.tx" "half.i1";
connectAttr "half.o" "mat.metalness";
connectAttr "dial.t" "mat.emissionColor";
createNode animCurveTU -n "rough_keys";
\tsetAttr -s 2 ".ktv[0:1]"  1 0 10 1;
connectAttr "rough_keys.o" "mat.specularRoughness";
"""

    def test_each_is_a_record_of_the_materials(self):
        graph = self.graph(HEAD + self.RIG)
        self.assertEqual(ptk.RigGraph.from_dict(graph).problems(), [])
        targets = {record["target"]: record["sources"][0]["plug"] for record in graph["records"] if record["target"].startswith("/mat.")}
        self.assertEqual(targets, {"/mat.metallic.value": "/dial.translate.x", **{f"/mat.emission_color.value.{axis}": f"/dial.translate.{axis}" for axis in "xyz"}})

    def test_what_stands_still_is_said(self):
        path = os.path.join(self.folder, "a.ma")
        for more, said in (("", 0), ('connectAttr "rough_keys.o" "over.i2x";\n', 1)):
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(HEAD + self.RIG + more)
            told = [line for line in ptk.MaReading(path).unread() if "still what Maya moves" in line]
            self.assertEqual(len(told), said, told)

    def test_where_a_map_lies_is_stated_as_it_plays(self):
        """A map keyed to slide over the surface, or in its tint, stood still. Fixed: 2026-12-22"""
        slides = '''createNode animCurveTU -n "slide";
\tsetAttr -s 2 ".ktv[0:1]"  1 0 10 2;
connectAttr "slide.o" "placed.ofu";
connectAttr "slide.o" "tex.cg.cgr";
playbackOptions -min 1 -max 10 -ast 1 -aet 10;
'''
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + slides)
        read = ptk.MaReading(path)
        replay = read.replays()["materials"]["mat"]
        self.assertEqual([said["uv"]["baseColor"]["offset"] for said in (replay.said[0], replay.said[-1])], [[0.0, 0.0], [2.0, 0.0]])
        self.assertEqual([len(curve.keys) for curve in replay.keys], [2])
        self.assertEqual([said["tint"]["baseColor"]["scale"] for said in (replay.said[0], replay.said[-1])], [[0.0, 1.0, 1.0], [2.0, 1.0, 1.0]])
        self.assertEqual([line for line in read.unread() if "still what Maya moves" in line], [])


class TestARecordOnAGainBuilt(_Case):
    """A record that sets a map's gain is built in the file as any other, on the input
    the file holds the gain at, each of its parts alike. Added: 2026-12-19"""

    SOURCE = {"up_axis": "y", "linear_unit": "cm", "angular_unit": "deg", "fps": 24.0}

    def build(self, record, text=HEAD):
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        scene = MaText.load(path)
        shading, mat = MaShading(scene), scene.find("mat")[0]

        def ends(kind, name, channel):
            return shading.gain(mat, channel.rpartition(".")[0]) if (kind, name) == ("material", "mat") else None

        nodes = [{"id": "/plane"}, {"id": "/mat", "path": "mat", "kind": "material"}]
        graph = {"version": 1, "source": self.SOURCE, "nodes": nodes, "records": [record]}
        self.builder = ptk.MaRigBuilder(scene, ends=ends)
        said = self.builder.build(graph, [node for node in scene.nodes.values() if scene.is_a(node, "transform")])
        return scene, said, path

    def _write(self, text):
        path = os.path.join(self.folder, "before.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        return path

    def test_it_is_built_on_each_part_of_the_gain_and_reads_back(self):
        record = {
            "id": "rec", "shape": "channel", "op": "expr", "target": "/mat.opacity.gain",
            "sources": [{"plug": "/plane.opacity", "role": "a"}], "params": {"expr": "a * 0.5"},
        }  # fmt: skip
        scene, said, path = self.build(record)
        self.assertEqual(said["built"], ["rec"], said["report"])
        over = scene.find("over")[0]
        fed = {over.sources.get(plug) for plug in ("input2X", "input2Y", "input2Z")}
        self.assertEqual(len(fed), 1, "one number, in each of its parts")
        self.assertNotIn(None, fed)
        back = [r for r in ptk.MaReading(scene.write(path)).graph()["records"] if r["target"] == "/mat.opacity.gain"]
        self.assertEqual(len(back), 1)
        self.assertEqual((back[0]["op"], back[0]["sources"][0]["plug"], back[0]["params"]["scale"]), ("linear", "/plane.opacity", 0.5))

    def test_a_record_that_fails_leaves_the_file_as_it_found_it(self):
        # The gain made at 1 for a record that then failed stayed in the file, between
        # the map and the shader. Added: 2026-12-19
        direct = "".join(f'connectAttr "tex.oa" "mat.op{axis}";\n' for axis in "rgb")
        text = HEAD.replace('connectAttr "over.o" "mat.op";\n', direct)
        before = MaText.load(self._write(text))
        record = {
            "id": "rec", "shape": "channel", "op": "linear", "target": "/mat.opacity.gain",
            "sources": [{"plug": "/nowhere.opacity", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0},
        }  # fmt: skip
        scene, said, _path = self.build(record, text)
        self.assertEqual(said["built"], [])
        self.assertEqual(sorted(node.name for node in scene.nodes.values()), sorted(node.name for node in before.nodes.values()))
        mat, was = scene.find("mat")[0], before.find("mat")[0]
        tex = scene.find("tex")[0]
        self.assertEqual({plug: (scene.nodes[uid].name, out) for plug, (uid, out) in mat.sources.items()}, {plug: (before.nodes[uid].name, out) for plug, (uid, out) in was.sources.items()})
        self.assertEqual({mat.sources.get(f"opacity{part}") for part in "RGB"}, {(tex.id, "outAlpha")})

    def test_a_material_is_no_node_of_the_tree(self):
        # A material's id named a transform of its leaf's name, wherever it hung.
        text = HEAD + 'createNode transform -n "grp";\ncreateNode transform -n "mat" -p "grp";\n'
        scene, said, _path = self.build({
            "id": "rec", "shape": "channel", "op": "linear", "target": "/mat.opacity.gain",
            "sources": [{"plug": "/plane.opacity", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0},
        }, text)  # fmt: skip
        self.assertEqual(said["built"], ["rec"], said["report"])
        self.assertIsNone(self.builder.node("/mat"))

    def test_a_gain_no_map_holds_fails_its_record_alone(self):
        record = {
            "id": "rec", "shape": "channel", "op": "linear", "target": "/mat.metallic.gain",
            "sources": [{"plug": "/plane.opacity", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0},
        }  # fmt: skip
        _scene, said, _path = self.build(record)
        self.assertEqual(said["built"], [])
        failed = [entry for entry in said["report"] if entry["kind"] == "failed"]
        self.assertEqual([entry["record"] for entry in failed], ["rec"])
        self.assertIn("nothing of the file holds it", failed[0]["detail"]["error"])


class TestWhatLaysOrTintsAMapDriven(_Case):
    """A number that lays a map, or tints its image, and that a rig works out is a record on
    the material's plug (``baseColor.uv.offset.x``, ``baseColor.tint.scale.x``): the belt a
    control slides still slides. It arrived keyed frame by frame, or still. Fixed: 2026-12-22"""

    graph = TestAGainTheRigDrives.graph
    DEGREES = 'createNode unitConversion -n "deg";\n\tsetAttr ".cf" 0.017453292519943295;\nconnectAttr "plane.opacity" "deg.i";\nconnectAttr "deg.o" "placed.r";\n'

    def told(self, more):
        """``{the plug, past the material: (what drives it, its scale, its offset)}``."""
        graph = self.graph(HEAD + more)
        self.assertEqual(ptk.RigGraph.from_dict(graph).problems(), [])
        records = [record for record in graph["records"] if str(record["target"]).startswith("/mat.")]
        self.assertEqual({record["op"] for record in records} - {"linear"}, set(), records)
        return {record["target"][5:]: (record["sources"][0]["plug"], *(round(record["params"][word], 9) for word in ("scale", "offset"))) for record in records}

    def reading(self, more):
        materials, shader = self.read(HEAD + more)
        return self.maps(materials.reading(shader))

    def test_one_number_that_slides_a_map_is_one_record(self):
        """The one placement lays the color's image and the opacity's: told by the first."""
        self.assertEqual(self.told('connectAttr "plane.opacity" "placed.ofu";\n'), {"baseColor.uv.offset.x": ("/plane.opacity", 1.0, 0.0)})
        self.assertEqual(self.reading('connectAttr "plane.opacity" "placed.ofu";\n')["opacity"]["uv"]["shares"], "baseColor")

    def test_under_a_right_angle_each_offset_moves_the_other_way_across(self):
        turned = 'setAttr "placed.r" 90;\nsetAttr "placed.of" -type "float2" 0.25 0;\n'
        self.assertEqual(self.told(turned + 'connectAttr "plane.opacity" "placed.ofv";\n'), {"baseColor.uv.offset.x": ("/plane.opacity", -1.0, 1.0)})
        self.assertEqual(self.told(turned + 'connectAttr "plane.opacity" "placed.ofu";\n'), {"baseColor.uv.offset.y": ("/plane.opacity", 1.0, 0.0)})
        self.assertNotIn("about", self.reading(turned + 'connectAttr "plane.opacity" "placed.ofv";\n')["baseColor"]["uv"])

    def test_one_that_turns_is_told_about_the_middle(self):
        self.assertEqual(self.told(self.DEGREES), {"baseColor.uv.rotation": ("/plane.opacity", 1.0, 0.0)})
        self.assertEqual(self.reading('setAttr "placed.of" -type "float2" 0.25 0;\n' + self.DEGREES)["baseColor"]["uv"], {"offset": [0.25, 0.0], "rotation": 0.8, "about": [0.5, 0.5]})
        slanted = 'setAttr "placed.r" 30;\n'
        self.assertNotIn("about", self.reading(slanted)["baseColor"]["uv"], "one that lies still is told turned, then moved")
        self.assertEqual(self.told(slanted + 'connectAttr "plane.opacity" "placed.ofu";\n'), {"baseColor.uv.offset.x": ("/plane.opacity", 1.0, 0.0)})

    def test_what_a_file_node_does_to_its_color_and_to_its_alpha(self):
        stated = self.reading('setAttr "tex.cg" -type "float3" 1 0.5 0.25;\nsetAttr "tex.ag" 0.5;\n')
        self.assertEqual(stated["baseColor"]["tint"], {"scale": [1.0, 0.5, 0.25], "bias": [0.0] * 3})
        self.assertEqual(stated["opacity"]["tint"], {"scale": [0.5], "bias": [0.0]})
        self.assertEqual(self.reading('setAttr "tex.ail" yes;\nsetAttr "tex.cg" -type "float3" 1 0.5 0.25;\n')["opacity"].get("tint"), None)
        self.assertEqual(
            self.told('connectAttr "plane.opacity" "tex.cgr";\nconnectAttr "plane.opacity" "tex.ao";\n'),
            {"baseColor.tint.scale.x": ("/plane.opacity", 1.0, 0.0), "opacity.tint.bias": ("/plane.opacity", 1.0, 0.0)},
        )


class TestASequence(_Case):
    """A ``file`` node that shows one image of a numbered sequence: standing, playing by
    itself, keyed, driven. It arrived as the one file it names. Fixed: 2026-12-23"""

    graph = TestAGainTheRigDrives.graph
    ON = 'setAttr "tex.ufe" yes;\nsetAttr "tex.fe" 4;\n'
    PLAYS = 'createNode expression -n "plays";\n\tsetAttr ".ixp" -type "string" ".O[0]=%s";\nconnectAttr ":time1.o" "plays.tim";\nconnectAttr "plays.out[0]" "tex.fe";\n'
    RANGE = 'createNode script -n "range";\n\tsetAttr ".b" -type "string" "playbackOptions -min -9 -max 24 -ast -9 -aet 24 ";\n'

    def stated(self, more):
        materials, shader = self.read(HEAD + more)
        maps = self.maps(materials.reading(shader))
        self.assertEqual(maps["opacity"].get("sequence"), maps["baseColor"].get("sequence"))
        return maps["baseColor"].get("sequence")

    def test_which_it_shows(self):
        self.assertIsNone(self.stated('setAttr "tex.fe" 4;\n'))
        self.assertEqual(self.stated(self.ON + 'setAttr "tex.io" 3;\n'), {"image": 7})
        self.assertEqual(self.stated(self.ON + self.PLAYS % "frame"), {"image": 1, "start": 1})
        self.assertEqual(self.stated(self.ON + 'setAttr "tex.io" 3;\n' + self.PLAYS % "clamp(0, 5, frame - 2)"), {"image": 4, "start": 3, "count": 5})

    def test_one_without_end_plays_from_the_files_first_frame(self):
        """Where its numbers there are images': another app starts one somewhere."""
        self.assertEqual(self.stated(self.ON + self.RANGE + self.PLAYS % "frame"), {"image": 1, "start": 1})
        shifted = self.stated(self.ON + self.RANGE + 'setAttr "tex.io" 20;\n' + self.PLAYS % "frame")
        self.assertEqual(shifted, {"image": 11, "start": -9})
        self.assertEqual([ptk.ImageSequence.of(shifted).shown(frame) for frame in (-9, 1, 8)], [11, 21, 28])

    def test_a_number_a_rig_sets_is_a_record(self):
        for more, want in (
            (self.ON, (1.0, 0.0)),
            (self.ON + 'setAttr "tex.io" 3;\n', (1.0, 3.0)),
        ):
            graph = self.graph(HEAD + more + 'connectAttr "plane.opacity" "tex.fe";\n')
            (record,) = [r for r in graph["records"] if str(r["target"]).startswith("/mat.")]
            self.assertEqual((record["target"], record["sources"][0]["plug"], (record["params"]["scale"], record["params"]["offset"])), ("/mat.baseColor.image", "/plane.opacity", want))
        graph = self.graph(HEAD + self.ON + self.PLAYS % "frame" + 'connectAttr "plane.opacity" "tex.io";\n')
        (record,) = [r for r in graph["records"] if str(r["target"]).startswith("/mat.")]
        self.assertEqual((record["target"], record["params"]["offset"]), ("/mat.baseColor.image", 1.0))

    def test_one_that_plays_by_itself_is_no_rig(self):
        self.assertEqual([r for r in self.graph(HEAD + self.ON + self.PLAYS % "frame")["records"] if "/mat." in str(r)], [])
        path = os.path.join(self.folder, "a.ma")
        self.assertEqual([line for line in ptk.MaReading(path).unread() if "still" in line], [])

    def test_any_other_expression_of_time_is_a_record_of_the_clock(self):
        (record,) = [r for r in self.graph(HEAD + self.ON + self.PLAYS % "frame * 2")["records"] if "/mat." in str(r["target"])]
        self.assertEqual((record["target"], record["sources"][0]["measure"]), ("/mat.baseColor.image", "clock"))

    def test_there_and_back(self):
        """Each is written as Maya plays one, and reads back as it was stated."""
        for stated in ({"image": 7}, {"image": 1, "start": 1}, {"image": 4, "start": 3, "count": 5}, {"image": 0, "start": 0, "count": 4, "cyclic": True}):
            scene = MaText.new()
            maps = [{"channel": channel, "file": "O:/t/a.0001.png", "sequence": stated, **more} for channel, more in (("baseColor", {}), ("opacity", {"output": "a"}))]
            MaShading(scene).material("mat", {"name": "mat", "family": "pbr", "maps": maps})
            path = scene.write(os.path.join(self.folder, "made.ma"))
            text = MaTextScene(MaText.load(path))
            self.assertEqual(len(text.every("file")), 1)
            back = self.maps(MaMaterials(text, path).reading(text.scene.find("mat")[0]))
            self.assertEqual([back[channel].get("sequence") for channel in ("baseColor", "opacity")], [stated, stated])

    def test_keys_on_its_number_stay_the_keys_they_are(self):
        """Told at each frame, and keyed again as they were set, though Maya rounds them."""
        keys = 'createNode animCurveTU -n "reel";\n\tsetAttr ".tan" 2;\n\tsetAttr -s 2 ".ktv[0:1]"  1 1 24 6;\nconnectAttr "reel.o" "tex.fe";\nplaybackOptions -min 1 -max 24 -ast 1 -aet 24;\n'
        path = os.path.join(self.folder, "a.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(HEAD + self.ON + keys)
        replay = ptk.MaReading(path).replays()["materials"]["mat"]
        numbers = [said["sequence"]["baseColor"]["image"] for said in replay.said]
        self.assertEqual((numbers[0], numbers[-1], sorted(set(numbers))), (1, 6, [1, 2, 3, 4, 5, 6]))
        scene = MaText.new()
        shading = MaShading(scene)
        group = shading.material("mat", {"name": "mat", "family": "pbr", "maps": [{"channel": "baseColor", "file": "O:/t/a.0001.png", "sequence": {"image": 1}}]}, replay.said)
        ptk.MaParts(scene).replay(replay.frames, [lambda held=held: shading.say(group, held) for held in replay.said], replay.keys)
        (curve,) = [node for node in scene.nodes.values() if node.type == "animCurveTU"]
        self.assertEqual([(key.time, key.value) for key in MaTextScene(scene).key_curve(curve).keys], [(1.0, 1.0), (24.0, 6.0)])


class TestWhatDrivesAMapBuilt(_Case):
    """The same records built on a material of a new file: each on the number that is it
    there, and read back as they were told. Added: 2026-12-22"""

    SOURCE = TestARecordOnAGainBuilt.SOURCE
    WORN = 'currentUnit -l centimeter -a degree -t film;\ncreateNode transform -n "dial";\ncreateNode mesh -n "dialShape" -p "dial";\n'
    BELT = {"channel": "baseColor", "file": "O:/t/belt.png"}

    def there_and_back(self, maps, plugs, plays=(), props=None):
        """``(the scene, its maps by channel)`` read back of a material of *maps* whose *plugs*
        the dial's own channels drive, each by the one it was driven by, as it was."""
        path = os.path.join(self.folder, "worn.ma")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(self.WORN)
        scene = MaText.load(path)
        shading = MaShading(scene)
        group = shading.material("mat", {"name": "mat", "family": "pbr", "maps": maps, "props": props or {}}, plays)
        self.assertEqual(shading.notices, [])
        scene.wire(scene.find("dialShape")[0], "iog", group, "dsm", "-na")
        records = [
            {"id": f"r{n}", "shape": "channel", "op": "linear", "target": f"/mat.{plug}", "sources": [{"plug": f"/dial.{fed}", "role": "a"}], "params": {"scale": 1.0, "offset": 0.0}}
            for n, (plug, fed) in enumerate(plugs.items())
        ]
        nodes = [{"id": "/dial"}, {"id": "/mat", "path": "mat", "kind": "material"}]
        builder = ptk.MaRigBuilder(scene, ends=lambda kind, name, channel: shading.held(shading.shader_of(group), channel))
        said = builder.build({"version": 1, "source": self.SOURCE, "nodes": nodes, "records": records}, scene.find("dial"))
        self.assertEqual(sorted(said["built"]), sorted(record["id"] for record in records), said["report"])
        read = ptk.MaReading(scene.write(path))
        told = [(r, {"scale": 1.0, "offset": 0.0} if r["params"].get("expr") == "a" else r["params"]) for r in read.graph()["records"] if str(r["target"]).startswith("/mat.")]
        back = {r["target"][5:]: (r["sources"][0]["plug"][6:], round(params["scale"], 6), round(params["offset"], 6)) for r, params in told}
        self.assertEqual(back, {plug: (fed, 1.0, 0.0) for plug, fed in plugs.items()})
        text = MaTextScene(MaText.load(path))
        return text, self.maps(MaMaterials(text, path).reading(text.scene.find("mat")[0]))

    def moving(self, *plays):
        return [ptk.MaterialReading.playing({"maps": [{**self.BELT, "uv": uv}]}) for uv in plays]

    def test_a_belt_is_its_placements_own_offset(self):
        scene, _maps = self.there_and_back([self.BELT], {"baseColor.uv.offset.x": "translate.x", "baseColor.uv.scale.y": "translate.y"}, self.moving({}, {"offset": [1.0, 0.0]}))
        self.assertEqual([sorted(node.sources) for node in scene.every("place2dTexture")], [["offsetU", "repeatV"]])

    def test_one_that_spins_in_place_is_its_own_turn(self):
        spins = {"rotation": 30.0, "offset": [0.25, 0.0], "about": [0.5, 0.5]}
        scene, maps = self.there_and_back([{**self.BELT, "uv": spins}], {"baseColor.uv.rotation": "rotate.z", "baseColor.uv.offset.x": "translate.x"}, self.moving(spins, {**spins, "rotation": 60.0}))
        self.assertEqual([sorted(node.sources) for node in scene.every("place2dTexture")], [["offsetU", "rotateUV"]])
        self.assertEqual(scene.every("expression"), [])
        self.assertEqual(maps["baseColor"]["uv"]["about"], [0.5, 0.5])

    def test_an_order_the_app_has_not_is_one_expression(self):
        """Turned about another point, or moved once it is turned: the offset is worked out of
        the turn, and what drives it is that expression's own input."""
        for uv in ({"rotation": 30.0, "offset": [0.25, 0.0], "about": [0.25, 0.75]}, {"rotation": 30.0, "offset": [0.25, 0.5]}):
            with self.subTest(uv=uv):
                scene, maps = self.there_and_back(
                    [{**self.BELT, "uv": uv}], {"baseColor.uv.rotation": "rotate.z", "baseColor.uv.offset.x": "translate.x"}, self.moving(uv, {**uv, "rotation": 60.0, "offset": [1.0, uv["offset"][1]]})
                )
                (made,) = scene.every("expression")
                self.assertEqual(made.name, "place2dTexture1_offset_EXP")
                self.assertEqual(maps["baseColor"]["uv"].get("about"), uv.get("about"))

    def test_one_placement_of_two_images_is_one_node(self):
        maps = [{**self.BELT, "uv": {"scale": [2.0, 1.0]}}, {"channel": "roughness", "file": "O:/t/belt_r.png", "uv": {"scale": [2.0, 1.0], "shares": "baseColor"}}]
        scene, back = self.there_and_back(maps, {"baseColor.uv.offset.x": "translate.x"})
        self.assertEqual(len(scene.every("place2dTexture")), 1)
        self.assertEqual(back["roughness"]["uv"]["shares"], "baseColor")

    def test_a_tint_is_the_file_nodes_own(self):
        tint = {"scale": [1.0, 0.5, 0.25], "bias": [0.0, 0.0, 0.125]}
        maps = [{**self.BELT, "tint": tint}, {"channel": "opacity", "file": "O:/t/belt.png", "output": "a", "tint": {"scale": [0.5], "bias": [0.0]}}]
        scene, back = self.there_and_back(maps, {"baseColor.tint.scale.y": "translate.y", "opacity.tint.scale": "translate.x"})
        (image,) = scene.every("file")
        self.assertEqual(sorted(plug for plug in image.sources if "Gain" in plug), ["alphaGain", "colorGainG"])
        self.assertEqual(back["baseColor"]["tint"]["bias"], tint["bias"])

    def test_the_number_of_a_sequences_image_is_the_file_nodes_own(self):
        """Its Image Number, or its Frame Offset where it plays by itself."""
        for sequence, held in (({"image": 1}, ["frameExtension"]), ({"image": 1, "start": 1}, ["frameExtension", "frameOffset"])):
            scene, maps = self.there_and_back([{**self.BELT, "sequence": sequence}], {"baseColor.image": "translate.x"})
            (image,) = scene.every("file")
            self.assertEqual(sorted(plug for plug in image.sources if plug.startswith("frame")), held)
            self.assertEqual(maps["baseColor"]["sequence"].get("start"), sequence.get("start"))

    def test_a_file_nodes_invert_is_read_before_its_gain(self):
        # Measured in Maya 2025: the color and the alpha of 1 - image, then the gain and the offset.
        image, gain, offset = 0.157, 0.5, 0.1
        turned = HEAD.replace('createNode file -n "tex";\n', 'createNode file -n "tex";\n\tsetAttr ".i" yes;\n')
        self.assertNotEqual(turned, HEAD)
        gained = turned.replace('\tsetAttr ".i" yes;\n', f'\tsetAttr ".i" yes;\n\tsetAttr ".cg" -type "float3" {gain} {gain} {gain};\n\tsetAttr ".co" -type "float3" {offset} {offset} {offset};\n')
        for text, shown in ((turned, 1 - image), (gained, (1 - image) * gain + offset)):
            materials, shader = self.read(text)
            told = self.maps(materials.reading(shader))["baseColor"]
            tint = told.get("tint") or {"scale": [1.0], "bias": [0.0]}
            read = (image * tint["scale"][0] + tint["bias"][0]) * told.get("scale", 1.0) + told.get("bias", 0.0)
            self.assertAlmostEqual(read, shown, places=6)
        self.assertEqual((told["scale"], told["bias"]), (-1.0, 1.0), "as a map that is inverted")

    def test_a_number_held_in_another_unit_is_told_in_the_readings(self):
        self.there_and_back([self.BELT], {"specular_weight.value": "translate.x", "metallic.value": "translate.y"}, props={"specular_weight": 0.5, "metallic": 0.5})


class TestAWeightTheRigDrives(_Case):
    """A weight whose shader holds it as a half, or that another app shows in its color, is
    told in a reading's unit, with the color it is of: it was keyed. Fixed: 2026-12-22"""

    graph = TestAGainTheRigDrives.graph

    def test_a_base_weight_rests_on_its_color(self):
        flat = HEAD.replace('connectAttr "tex.oc" "mat.bc";\n', 'setAttr "mat.bc" -type "float3" 0.8 0.4 0.2;\n')
        graph = self.graph(flat + 'connectAttr "plane.opacity" "mat.b";\nconnectAttr "plane.opacity" "mat.s";\n')
        (node,) = [node for node in graph["nodes"] if node["id"] == "/mat"]
        self.assertEqual([round(part, 6) for part in node["rest"]["base_color"]], [0.8, 0.4, 0.2])
        told = {record["target"]: record["params"]["scale"] for record in graph["records"] if str(record["target"]).startswith("/mat.")}
        self.assertEqual(told, {"/mat.base_weight.value": 1.0, "/mat.specular_weight.value": 1.0})


if __name__ == "__main__":
    unittest.main()

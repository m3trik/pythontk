# coding=utf-8
"""Animation layers of a Maya scene (``MaLayers``): worked out as Maya plays them, told as
``AnimationLayer``s, and written as Maya's own nodes. The scene is one Maya 2025 wrote, with what
it plays (``fixtures/ma_anim_layers.ma.gz`` and ``.json.gz``); ``ma_layered_rigs`` is another, of
layers over what a rig moves."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pythontk as ptk
from pythontk.file_utils.ma_file.ma_eval import MaEval
from pythontk.file_utils.ma_file.ma_unread import MaUnread
from pythontk.file_utils.mesh_convert.fbx_nodes import FbxChannel

HERE = Path(__file__).parent / "fixtures"


class LayerCase(unittest.TestCase):
    SCENE = "ma_anim_layers"

    @classmethod
    def setUpClass(cls):
        cls.said = gzip.decompress((HERE / f"{cls.SCENE}.ma.gz").read_bytes())
        cls.truth = json.loads(gzip.decompress((HERE / f"{cls.SCENE}.json.gz").read_bytes()))
        cls.truth.pop("moved", None)  # what a hand makes of it
        cls._dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._dir.cleanup)
        cls.path = Path(cls._dir.name) / "layers.ma"
        cls.path.write_bytes(cls.said)

    def scene(self):
        text = ptk.MaText.load(str(self.path))
        return text, lambda name: text.find(name)[0]

    def apart(self, text):
        """What of the truth *text* plays otherwise, all of it worked out."""
        values, off = MaEval(text), {}
        for frame, said in self.truth.items():
            values.go(float(frame))
            for name, wanted in said.items():
                node, _dot, plug = name.partition(".")
                has = [values.number(text.find(node)[0], plug) / values.unit(text.find(node)[0], plug)] if plug else values.world(text.find(node)[0])
                by = float(np.abs(np.subtract(has, wanted[:16])).max())
                if not by <= 2e-3:
                    off[name, frame] = round(by, 4)
        return off


class TestOverRigs(LayerCase):
    """Layers over an aim, over a size, over a constraint mixed with keys of the node's own and over
    some of one's channels; aims with no up, one whose offset is keyed and one let go, in part."""

    SCENE = "ma_layered_rigs"

    def test_the_scene_plays_as_maya_plays_it(self):
        """Bug, fixed 2026-12-23: two sets of angles spell a constraint's turn, and what is added
        to them or mixed with them went by another set than Maya's, up to 7 cm off."""
        self.assertEqual(self.apart(self.scene()[0]), {})


class TestOfNoObject(LayerCase):
    """Layers of what plays in one curve elsewhere: a light, a camera, a material and a visibility, each in
    a layer of its own; one of an object and that light; and one of nothing."""

    SCENE = "ma_layers_apart"

    def test_each_plays_and_what_is_in_no_layer_since_is_told(self):
        """Bug, fixed 2026-12-30: a material's layered number stood still, told of by the plugs of the
        layers' own nodes, and the layers of these, and an empty one, were left out unsaid."""
        self.assertEqual(self.apart(self.scene()[0]), {})
        reading = ptk.MaReading(str(self.path))
        reading.nodes.curves()
        self.assertEqual(reading.unread(), [
            "4 objects (box, lamp, cam, skin) play as one what several animation layers give a channel (diffuse, focalLength, intensity, visibility).",
            "5 layers (lightsOnly, camOnly, matOnly, visOnly and 1 more) stay behind: what is in them plays here with no animation layer "
            "(box.visibility, camShape.focalLength, lampShape.intensity, nothing, skin.diffuse).",
        ])  # fmt: skip
        skin = reading.replays()["materials"]["skin"]
        for frame, said in self.truth.items():
            self.assertAlmostEqual(skin.said[skin.frames.index(int(frame))]["props"]["base_weight"], said["skin.diffuse"][0], 5)


class TestOverSizes(LayerCase):
    """Sizes constraints give, means and offsets, let go of and set aside, and layers over them, on
    transforms and joints."""

    SCENE = "ma_sizes"

    def test_the_scene_plays_as_maya_plays_it(self):
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_a_size_layers_play_over_is_a_record_they_multiply(self):
        """Bug, fixed 2026-12-24: it was no record at all, and came baked."""
        graph = ptk.MaReading(str(self.path)).graph()
        graph = graph if isinstance(graph, dict) else graph.to_dict()
        adds = {record["target"]["id"].rpartition("/")[2]: record["params"].get("blend_adds") for record in graph["records"] if record["target"].get("channels") == ["scale"]}
        layered = {name for name in self.truth["1"] if name.startswith("layered") and not name.endswith("_kid")}
        self.assertEqual({name for name, said in adds.items() if said == {}}, layered - {"layered_place"})  # layers move that one, and leave its size
        self.assertEqual({name for name, said in adds.items() if said is None}, {"mean_free", "mean_hung", "mean_joint", "one_joint", "grouped_joint", "aside_joint", "offset_hung", "offset_joint", "lets_go_joint", "keyed_hung", "skips_joint", "layered_place"})


class TestOverDrivers(LayerCase):
    """Layers over driven keys and a wire: added to them, in the place of a part, by a keyed weight, muted."""

    SCENE = "ma_layers_over_turns"

    def test_the_scene_plays_as_maya_plays_it(self):
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_what_drives_a_channel_beneath_layers_is_a_record_they_play_over(self):
        """Bug, fixed 2026-12-27: it was opaque, and baked its rig. A muted layer leaves it whole, one
        that takes the place of what is under it what its weight leaves."""
        graph = ptk.MaReading(str(self.path)).graph()
        graph = graph if isinstance(graph, dict) else graph.to_dict()
        self.assertEqual({record["op"] for record in graph["records"]}, {"curve", "linear"})
        said = {record["target"]: (record["params"].get("blend"), record["params"].get("blend_adds")) for record in graph["records"]}
        faded = [said.pop(plug) for plug in ("/keyed.translate.z", "/keyed.rotate.x")]
        self.assertEqual([([round(v, 6) for v in ptk.KeyCurve.from_dict(blend["keys"]).values_at([1.0, 12.0, 24.0])], adds) for blend, adds in faded], [([1.0, 0.0, 0.7], 0.0)] * 2)
        whole, part, half = (1.0, 0.0), (0.6, 0.0), (0.5, 0.0)
        self.assertEqual(
            said,
            {
                "/add.rotate.x": whole, "/add.scale.y": (1.0, 1.0), "/part.rotate.z": part, "/part.translate.y": part,
                "/mute.translate.z": whole, "/two.translate.z": half, "/two.rotate.y": whole,
            },
        )  # fmt: skip

    def test_what_is_beneath_layers_is_read_as_the_channel_they_play_over(self):
        """What a driver feeds is the channel, not the blend node of its lowest layer."""
        text, _find = self.scene()
        told = {(node.name, plug): text.nodes[uid].type for (uid, _into), (node, plug) in MaEval(text).layers.bases.items() if node.name == "two"}
        self.assertEqual(told, {("two", "translateZ"): "animBlendNodeAdditiveDL", ("two", "rotateY"): "animBlendNodeAdditiveDA"})


class TestOverNetworks(LayerCase):
    """Layers over what a matrix, math and a place of a curve give, wired axis by axis and whole."""

    SCENE = "ma_layers_over_networks"

    def test_the_scene_plays_as_maya_plays_it(self):
        """Bug, fixed 2026-12-27: a compound wired whole gave each of its parts, one with a wire of its
        own too, which that part plays by."""
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_a_part_with_a_wire_of_its_own_is_none_of_its_compounds(self):
        """Whatever compound, as Maya 2025 plays each: what a whole wire feeds, and what drives a whole."""
        for kind, whole, part, beside in (
            ("transform", "translate", "translateY", "translateX"), ("multiplyDivide", "input1", "input1Y", "input1X"),
            ("lambert", "color", "colorG", "colorR"), ("plusMinusAverage", "input3D[0]", "input3D[0].input3Dy", "input3D[0].input3Dx"),
        ):  # fmt: skip
            with self.subTest(kind):
                text = ptk.MaText()
                all_of_it, one, node = text.make("transform", "all_of_it"), text.make("transform", "one"), text.make(kind, "node")
                text.put(all_of_it, "t", 1.0, 20.0, 30.0)
                text.put(one, "tx", 100.0)
                text.wire(all_of_it, "t", node, whole)
                text.wire(one, "tx", node, part)
                values = MaEval(text)
                values.go(1.0)
                self.assertEqual(values.three(node, whole), [1.0, 100.0, 30.0])
                self.assertIsNone(values.source(node, whole))
                self.assertEqual([values.source(node, plug)[0].name for plug in (part, beside)], ["one", "all_of_it"])

    def test_each_number_beneath_a_layer_is_a_record_it_plays_over(self):
        """One a layer alone plays, the whole wired into it or not, is no record's."""
        graph = ptk.MaReading(str(self.path)).graph()
        graph = graph if isinstance(graph, dict) else graph.to_dict()
        said = {str(record["target"]).rpartition("/")[2]: record["params"].get("blend") for record in graph["records"] if record["shape"] == "channel"}
        self.assertEqual({plug: share for plug, share in said.items() if share is not None}, {"parts_m.translate.y": 1.0, "parts_m.rotate.z": 0.6, "parts_m.scale.y": 1.0, "on_curve.translate.y": 1.0, "on_curve.translate.x": 0.6})
        self.assertEqual([plug for plug in ("whole_m.translate.y", "whole_n.translate.y") if plug in said], [])


class RideCase(LayerCase):
    """What a node rides, over which it plays more: ``{node: (what is ridden, how much of it, how, the
    axes given whole, whether its angles are mixed)}`` of the scene's records."""

    def rides(self):
        graph = ptk.MaReading(str(self.path)).graph()
        graph = graph if isinstance(graph, dict) else graph.to_dict()
        said = [(record["target"]["id"].rpartition("/")[2], record["op"], record["params"]) for record in graph["records"] if record["op"] in ("path", "rivet")]
        self.assertEqual([record["op"] for record in graph["records"] if record["op"] == "opaque"], [])
        words = ("blend", "blend_adds", "blend_whole", "blend_interp")
        return {node: (params.get("kind", op), *(params.get(word) for word in words)) for node, op, params in said}


class TestOverRides(RideCase):
    """Layers over a motion path (its whole, one axis, its place alone, banked, up a node, of a joint), a
    follicle and a point on a mesh, hung in a group and in none."""

    SCENE = "ma_layers_over_rides"

    def test_the_scene_plays_as_maya_plays_it(self):
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_what_a_node_rides_beneath_layers_is_a_record_they_play_over(self):
        """Bug, fixed 2026-12-28: a layer on what a node rides was no part of the ride's record, and the
        whole came as a key on every frame."""
        rides = self.rides()
        faded = rides.pop("eased")
        self.assertEqual([round(v, 6) for v in ptk.KeyCurve.from_dict(faded[1]["keys"]).values_at([1.0, 12.0, 24.0])], [1.0, 0.0, 0.7])
        none = {"translate": [0.0, 0.0, 0.0], "rotate": [0.0, 0.0, 0.0]}
        whole, part = (1.0, none, None, None), (0.6, none, None, "euler")
        self.assertEqual(
            rides,
            {
                "axis": ("path", *whole), "place": ("path", *whole), "part": ("path", *part), "bank": ("path", *whole), "j1": ("path", *whole), "k2": ("path", *part),
                "hair": ("follicle", *whole), "lock": ("follicle", *part), "tuft": ("follicle", *whole), "pin": ("constraint", *whole), "pip": ("constraint", *part),
            },
        )  # fmt: skip


class TestRidesMixed(RideCase):
    """The same rides, each mixed with keys of its node's own by the ``pairBlend`` a key on it makes."""

    SCENE = "ma_rides_mixed"

    def test_the_scene_plays_as_maya_plays_it(self):
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_the_share_of_a_ride_is_said(self):
        """Bug, fixed 2026-12-28: each was opaque, and baked its rig. A share under an attribute that Maya
        numbers by the scene, not the node, is that attribute's."""
        turn, across = ["x", "y", "z"], {"translate": ["y", "z"], "rotate": ["x", "y", "z"]}
        self.assertEqual(
            self.rides(),
            {
                "way_in": ("path", 0.4, None, None, "euler"), "j1": ("path", {"plug": "/j1.blendMotionPath3"}, None, None, "euler"),
                "stands": ("path", {"plug": "/grp/stands.blendAddDoubleLinear4"}, None, {"translate": ["x", "z"]}, None),
                "hair": ("follicle", 0.5, None, across, None), "pin": ("constraint", 0.3, None, across, None), "pip": ("constraint", 0.6, None, {"rotate": turn}, None),
            },
        )  # fmt: skip


class TestDrivenBeside(LayerCase):
    """What drives a channel, a share of it, beside the node's own by a blend node that is no layer's (what
    a layer turned off by hand in another app leaves): its own a number, keys, keys layers play over; and
    a layer over the two."""

    SCENE = "ma_driven_beside"

    def test_the_scene_plays_as_maya_plays_it(self):
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_each_is_the_record_of_what_drives_it(self):
        """Bug, fixed 2026-12-28: each was opaque, and keyed every frame. A number that weighs is one, keys
        are keys, and what adds to it is the node's own."""
        graph = ptk.MaReading(str(self.path)).graph()
        graph = graph if isinstance(graph, dict) else graph.to_dict()
        said = {str(record["target"]["id"] if isinstance(record["target"], dict) else record["target"]).rpartition("/")[2]: (record["op"], record["params"].get("blend")) for record in graph["records"]}
        said = {plug: said for plug, said in said.items() if not plug.startswith("ctl")}
        eases = said.pop("eases.translate.z")
        self.assertEqual([round(v, 6) for v in ptk.KeyCurve.from_dict(eases[1]["keys"]).values_at([1.0, 12.0, 24.0])], [1.0, 0.2, 0.8])
        driven = {plug: share for plug, (op, share) in said.items() if op == "curve"}
        self.assertEqual(
            driven,
            {
                "bare.translate.x": 0.5, "keyed.translate.y": 0.6, "keyed.rotate.z": 0.6, "keyed.scale.x": 1.0, "own_side.translate.x": 0.5, "own_side.rotate.y": 1.0,
                "both.translate.y": 0.6, "both.rotate.x": 0.7,
            },
        )  # fmt: skip
        self.assertEqual({node: said[node] for node in said if node not in driven}, {"held": ("blend", 0.4), "plain": ("blend", 1.0)})

    def test_what_is_beside_it_is_the_nodes_own(self):
        """Its own plays as it does with nothing driving it, whatever layers are on either side."""
        text, find = self.scene()
        values = MaEval(text)
        values.go(12.0)
        own = {(name, plug): round(values.own_apart(find(name), plug), 4) for name, plug in (("bare", "translateX"), ("keyed", "translateY"), ("eases", "translateZ"), ("own_side", "translateX"), ("both", "translateY"))}
        self.assertEqual(own, {("bare", "translateX"): 0.0, ("keyed", "translateY"): 4.0, ("eases", "translateZ"): 3.0, ("own_side", "translateX"): 6.0, ("both", "translateY"): 5.2})


class TestOverMixed(RideCase):
    """Layers over what a ``pairBlend`` mixes with the node's own keys: a constraint's place, turn or both,
    an aim, a motion path; the mix, or the layer, weighed by a number or by keys."""

    SCENE = "ma_layers_over_mixed"

    def test_the_scene_plays_as_maya_plays_it(self):
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_each_is_a_record_taken_by_the_two_shares(self):
        """Bug, fixed 2026-12-28: a layer over a mix was no record's, and the rig was keyed. What reaches
        the node is the share the mix takes of what the layers leave."""
        graph = ptk.MaReading(str(self.path)).graph()
        graph = graph if isinstance(graph, dict) else graph.to_dict()
        said = {record["target"]["id"].rpartition("/")[2]: (record["op"], record["params"]["blend"]) for record in graph["records"] if "blend_adds" in record["params"]}
        keyed = {node: ptk.KeyCurve.from_dict(said.pop(node)[1]["keys"]).values_at([1.0, 12.0, 24.0]) for node in ("eased", "faded")}
        for node, wanted in (("eased", [1.0, 0.2, 0.8]), ("faded", [0.7, 0.0, 0.49])):
            np.testing.assert_allclose(keyed[node], wanted, atol=1e-6, err_msg=node)
        shares = {"both": ("blend", 0.6), "half": ("blend", 0.3), "aims": ("aim", 0.5), "way_in": ("path", 0.4)}
        self.assertEqual({node: (op, round(share, 6)) for node, (op, share) in said.items()}, shares)

    def test_its_own_is_what_the_mix_leaves_of_it(self):
        """Told in parts where one of the two is a number, else played: both keyed, no keys say it."""
        text, find = self.scene()
        values = MaEval(text)
        values.go(12.0)
        own = {(name, plug): round(values.own_apart(find(name), plug), 4) for name, plug in (("both", "translateY"), ("eased", "translateZ"), ("half", "rotateX"), ("faded", "translateZ"))}
        self.assertEqual(own, {("both", "translateY"): 4.8, ("eased", "translateZ"): 1.4, ("half", "rotateX"): 0.0349, ("faded", "translateZ"): -1.0})
        self.assertEqual([len(values.layers.of(find(name), plug)) for name, plug in (("both", "translateY"), ("eased", "translateZ"), ("faded", "translateZ"))], [2, 0, 2])

    def test_a_driven_number_so_mixed_is_left_to_its_keys(self):
        """No record says what drives a ``pairBlend``'s one number: told as given, its driver was in none."""
        text, layer = ptk.MaText(), ptk.AnimationLayer("one", how=ptk.AnimationLayer.ADD)
        lead, box, mix, driven = text.make("transform", "lead"), text.make("transform", "box"), text.make("pairBlend", "mix"), text.make("animCurveUL", "driven")
        ptk.MaLayers.write(text, [layer], {(box, "translateX"): [(None, 0.0), (layer, 2.0)]})
        blend = next(node for node in text.nodes.values() if node.type.startswith(ptk.MaLayers.BLEND))
        text.put(mix, "w", 0.5)
        for one, out, two, into in ((lead, "tx", driven, "i"), (driven, "o", mix, "itx2"), (mix, "otx", blend, "ia")):
            text.wire(one, out, two, into)
        self.assertEqual(MaEval(text).layers.over, {})


class TestReading(LayerCase):
    def test_the_scene_plays_as_maya_plays_it(self):
        """A share, a nested one, a keyed one, an override, a muted layer, and layers under a
        constraint, over one and on an IK's handle."""
        self.assertEqual(self.apart(self.scene()[0]), {})

    def test_each_layer_is_told_from_the_lowest_up(self):
        layers = {layer.name: layer for layer in ptk.MaLayers(MaEval(self.scene()[0])).held.values()}
        how = ptk.AnimationLayer
        self.assertEqual(
            {name: (layer.how, layer.mute, layer.lock) for name, layer in layers.items()},
            {
                "Under": (how.COMBINE, False, False), "Sway": (how.COMBINE, False, False), "Sway_fix": (how.COMBINE, False, False), "Pose": (how.REPLACE, False, True),
                "Unheard": (how.COMBINE, True, False), "Offset": (how.COMBINE, False, False), "Takeover": (how.REPLACE, False, False),
            },
        )  # fmt: skip
        self.assertEqual(layers["Pose"].weight, 0.5)
        keyed = layers["Sway_fix"].weight  # its own half of what the layer it hangs in weighs
        self.assertEqual([(key.time, round(key.value, 6)) for key in keyed.keys], [(1.0, 0.25), (24.0, 0.5)])

    def test_a_channel_is_told_by_what_each_layer_gives_it(self):
        text, find = self.scene()
        layers = ptk.MaLayers(MaEval(text))
        parts = layers.of(find("free"), "translateX")
        self.assertEqual([layer.name if layer else None for layer, _given in parts], [None, "Sway", "Sway_fix", "Unheard"])
        self.assertEqual([round(v, 6) for v in parts[1][1].values_at([1.0, 24.0])], [0.0, -3.0])  # keyed to hold -2 over the 1 beneath
        self.assertEqual(layers.of(find("lead"), "translateX"), [])  # its own keys alone

    def test_a_layer_over_a_constraint_leaves_a_share_of_it(self):
        text, find = self.scene()
        over = ptk.MaLayers(MaEval(text)).over
        plugs = {f"{what}{axis}" for what in ("translate", "rotate") for axis in "XYZ"}
        self.assertEqual({text.nodes[uid].name: set(held) for uid, held in over.items()}, {"held": plugs, "taken": plugs})
        whole, faded = (over[find(name).id]["translateX"][1] for name in ("held", "taken"))
        self.assertEqual(whole, 1.0)
        self.assertEqual([round(v, 6) for v in faded.values_at([1.0, 24.0])], [1.0, 0.0])

    def test_a_layer_played_alone_silences_those_beside_it(self):
        """Bug, fixed 2026-12-23: a layer's ``solo`` is read by the layer it hangs in, which gives
        each what the others say: the evaluator went round for ever."""
        text, find = self.scene()
        text.put(find("Sway"), "solo", True)
        values = MaEval(text)
        values.go(24.0)
        free = find("free")
        alone = 1.0 - 2.0 + 0.5 * 1.0  # its own keys, the layer and the one that hangs in it
        self.assertAlmostEqual(values.number(free, "translateX"), alone, 6)
        self.assertAlmostEqual(values.number(free, "translateY"), 0.0, 6)  # the override is silent

    def test_what_a_layer_moves_is_nothing_it_waits_on(self):
        """Bug, fixed 2026-12-23: a layer holds each channel it moves, and a blend shape's weight
        among them had every other object it moves told of as standing still."""
        text, _find = self.scene()
        self.assertEqual(MaUnread(text, MaEval(text)).motion(), {})


class TestWriting(LayerCase):
    HOW = ptk.AnimationLayer

    def written(self, rows, layers):
        """A cube whose channels play *rows* through *layers*, written and read again."""
        text = ptk.MaText()
        cube = text.make("transform", "cube")
        ptk.MaLayers.write(text, layers, {(cube, plug): parts for plug, parts in rows.items()})
        path = Path(self._dir.name) / "written.ma"
        text.write(str(path))
        back = ptk.MaText.load(str(path))
        return back, back.find("cube")[0]

    @staticmethod
    def keys(*rows):
        return ptk.KeyCurve([ptk.CurveKey(float(at), float(v), interpolation="linear") for at, v in rows])

    def test_layers_written_are_the_layers_read_and_play_the_same(self):
        how, keys = self.HOW, self.keys
        up, half = how("Up", weight=keys((1, 0), (10, 1))), how("Half", how.REPLACE, 0.5)
        kid, off = how("Kid", weight=0.25, own={"parentLayer": "Half"}), how("Off", mute=True)
        rows = {
            "translateX": [(None, keys((1, 1), (10, 4))), (up, keys((1, 0), (10, 2))), (half, keys((1, 8), (10, 8))), (off, 50.0)],
            "translateY": [(None, 3.0), (up, keys((1, 1), (10, 1.5)))],
            "scaleX": [(None, 2.0), (up, keys((1, 1), (10, 3)))],
            "visibility": [(None, 1.0)],
        }
        text, cube = self.written({plug: parts for plug, parts in rows.items() if len(parts) > 1}, [up, half, kid, off])
        values, frames = MaEval(text), [1.0, 4.0, 10.0]
        layers = ptk.MaLayers(values)
        told = [(layer.name, layer.how, layer.mute) for layer in layers.held.values()]
        self.assertEqual(told, [("Up", "combine", False), ("Half", "replace", False), ("Kid", "combine", False), ("Off", "combine", True)])
        # Bug, fixed 2026-12-25: the layer one is in was told of its keys too, as a clip.
        made = {node.name: node for node in text.nodes.values() if node.type == "animLayer"}
        said = [(name, ptk.MaLayers.says(values, made[name], "parentLayer", "Half")) for name in ("Kid", "Up")]
        self.assertEqual(said, [("Kid", True), ("Up", False)])
        self.assertEqual([ptk.MaLayers.says(values, made["Kid"], name, 1) for name in ("solo", "grade")], [True, False])
        for plug, parts in rows.items():
            want = how.together(parts, frames, multiplies=plug.startswith("scale"))
            has = []
            for frame in frames:
                values.go(frame)
                has.append(values.number(cube, plug))
            self.assertTrue(np.allclose(has, want, atol=1e-6), (plug, has, want.tolist()))
            if len(parts) > 1:
                read = how.together(layers.of(cube, plug), frames, multiplies=plug.startswith("scale"))
                self.assertTrue(np.allclose(read, want, atol=1e-6), (plug, read.tolist(), want.tolist()))

    def test_a_layer_made_again_leaves_nothing_of_the_first(self):
        """Bug, fixed 2026-12-31: a layer that plays otherwise with what is said around it is made again
        without, and the curve that keyed the weight of the first stayed, feeding nothing."""
        layers = [self.HOW("Up", weight=self.keys((1, 0), (10, 1)), own={"solo": True}), self.HOW("Over")]
        rows = [(None, 0.0), (layers[0], self.keys((1, 0), (10, 5))), (layers[1], 2.0)]
        text, _cube = self.written({"translateX": rows}, layers)
        curves = {node.name: any(node.outs.values()) for node in text.nodes.values() if node.type.startswith("animCurve")}
        self.assertEqual(curves, {"Up_weight": True, "cube_translateX_Up_inputB": True})

    def test_layers_written_over_what_drives_a_channel_leave_it_driven(self):
        """Bug, fixed 2026-12-27: a driven key was taken for the channel's own keys and dropped."""
        text = ptk.MaText()
        lead, cube, driven = text.make("transform", "lead"), text.make("transform", "cube"), text.make("animCurveUL", "driven")
        text.run(driven, "ktv[]", ["0", "1", "10", "21"], 2)
        text.wire(lead, "tx", driven, "i")
        text.wire(driven, "o", cube, "tx")
        text.put(lead, "tx", 5.0)
        layer = self.HOW("Up")
        ptk.MaLayers.write(text, [layer], {(cube, "translateX"): [(None, 0.0), (layer, self.keys((1, 0), (10, 2)))]})
        path = Path(self._dir.name) / "over.ma"
        text.write(str(path))
        back = ptk.MaText.load(str(path))
        values = MaEval(back)
        values.go(10.0)
        self.assertAlmostEqual(values.number(back.find("cube")[0], "translateX"), 13.0, 5)

    def test_a_share_the_layers_do_not_say_stays_the_drivers(self):
        """A driver put over what is the channel's own by a share, the layers muted or weighed again since,
        or a key set under them all: the share and the own were lost, and the layers faded the driver as
        they weigh now. Added: 2026-12-27."""
        scene = """//Maya ASCII 2025 scene
requires maya "2025";
currentUnit -l centimeter -a degree -t film;
createNode transform -n "box";
createNode multiplyDivide -n "drive";
    setAttr ".i1x" 10;
createNode animBlendNodeAdditiveDL -n "mix";
    setAttr ".wa" 0.5;
connectAttr "drive.ox" "mix.ia";
connectAttr "mix.o" "box.tx";
"""
        path = Path(self._dir.name) / "shared.ma"
        path.write_text(scene, encoding="utf-8")
        over, add = ptk.AnimationLayer.REPLACE, ptk.AnimationLayer.COMBINE
        for case, layer, base, plays, mixed in (
            ("as it was", dict(how=over, weight=0.5), 0.0, 6.0, False),
            ("weighed again", dict(how=over), 0.0, 7.0, True),
            ("muted", dict(how=over, weight=0.5, mute=True), 0.0, 5.0, True),
            ("adding now", dict(how=add), 0.0, 7.0, True),
            ("over a key of its own", dict(how=over, weight=0.5), 1.0, 6.5, True),
        ):
            with self.subTest(case):
                text = ptk.MaText.load(str(path))
                box, layer = text.find("box")[0], ptk.AnimationLayer("one", **layer)
                ptk.MaLayers.write(text, [layer], {(box, "translateX"): [(None, base), (layer, 2.0)]})
                self.assertAlmostEqual(ptk.MaEval(text).number(box, "translateX"), plays)
                self.assertEqual(bool(text.find("mix")), mixed)

    def test_the_base_is_the_scenes_own_beside_that_of_a_file_it_references(self):
        """Bug, fixed 2026-12-30: the one that came first was taken, a referenced file's, so a scene with layers of its
        own came home with those under a layer more."""
        under = lambda base, layer: f'connectAttr "{layer}.play" "{base}.cdly[0]";\nconnectAttr "{base}.fgwt" "{layer}.pwth";\n'  # noqa: E731
        layers = lambda *names: "".join(f'createNode animLayer -n "{name}";\n' for name in names)  # noqa: E731
        theirs = layers("r:BaseAnimation", "r:theirs") + under("r:BaseAnimation", "r:theirs")
        for body, base in (
            (theirs + layers("BaseAnimation", "mine") + under("BaseAnimation", "mine"), "BaseAnimation"),
            (theirs, "r:BaseAnimation"),  # a scene of one that is in a namespace, or that a person named
            (layers("mine", "Foundation") + under("Foundation", "mine"), "Foundation"),
        ):
            with self.subTest(base):
                scene = ptk.MaText.parse(body.encode())
                self.assertEqual(ptk.MaLayers.base(scene).name, base)
        self.assertIsNone(ptk.MaLayers.base(ptk.MaText.parse(b"")))

    def test_every_node_is_named_as_maya_can_hold_it(self):
        layer = self.HOW("My sway!")
        text, _cube = self.written({"translateX": [(None, 0.0), (layer, self.keys((1, 0), (9, 1)))]}, [layer])
        for node in text.nodes.values():
            self.assertRegex(node.name, r"^[A-Za-z_][A-Za-z0-9_]*$")

    def test_together_mixes_as_each_layer_says(self):
        how = self.HOW
        parts = [(None, 2.0), (how("a", how.COMBINE, 0.5), 9.0), (how("b", how.REPLACE, 0.25), 0.0), (how("c", how.ADD), 1.0), (how("d", mute=True), 99.0)]
        self.assertEqual(how.together(parts, [1.0]).tolist(), [(2.0 + 4.5) * 0.75 + 1.0])
        self.assertEqual(how.together(parts, [1.0], multiplies=True).tolist(), [2.0 * 3.0 * 0.75 + 1.0])

    def test_a_layer_combines_with_a_quaternion_as_a_turn(self):
        """Bug, fixed 2026-12-24: the four numbers were added one by one. What each plays over
        (.5, .5, .5, .5) and (.9, .1, 0, 0) was read in the app that combines so, 5.1."""
        how, half = self.HOW, (0.5, 0.5, 0.5, 0.5)
        for below, own, layer, plays in (
            (half, (1.0, 0.2, 0.1, 0.0), how("whole"), (0.34157, 0.53675, 0.63433, 0.43916)),
            (half, (0.8, 0.2, 0.1, 0.0), how("in part", weight=0.5), (0.40423, 0.52574, 0.5865, 0.46499)),
            (half, (-0.8, 0.2, 0.1, 0.0), how("the long way", weight=0.5), (-0.59667, 0.28946, 0.73253, -0.15361)),
            ((0.9, 0.1, 0.0, 0.0), (1.0, 0.2, 0.1, 0.0), how("over an uneven one"), (0.94838, 0.30176, 0.09699, 0.01078)),
            (half, (0.8, 0.2, 0.1, 0.0), how("replaced", how.REPLACE, 0.5), (0.65, 0.35, 0.3, 0.25)),
            (half, (0.8, 0.2, 0.1, 0.0), how("added", how.ADD, 0.5), (0.9, 0.6, 0.55, 0.5)),
            (half, (0.0, 1.0, 0.0, 0.0), how("mute", mute=True), half),
        ):
            with self.subTest(layer.name):
                off = (1.0, 0.0, 0.0, 0.0) if layer.how == how.COMBINE else (0.0,) * 4  # what combines is told off no turn
                parts = [[(None, a), (layer, b - c)] for a, b, c in zip(below, own, off)]
                self.assertTrue(np.allclose(np.ravel(how.turned(parts, [1.0])), plays, atol=2e-5), how.turned(parts, [1.0]).tolist())

    def test_a_channel_of_any_reader_says_its_layers(self):
        """Bug, fixed 2026-12-23: what lands a file's curves asks each for its layers, and an
        FBX's had none to say."""
        self.assertEqual(tuple(FbxChannel({}, "Lcl Translation", 1.0).layers), ())


if __name__ == "__main__":
    unittest.main()

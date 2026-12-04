# !/usr/bin/python
# coding=utf-8
"""Tests for ``pythontk.core_utils.engines.scene_export.material_graph`` --
``MaterialGraph``: a material's node graph as one document, for every host: its
shape, what is wrong with one, how two differ, and which fresh file each of its
images takes."""

import copy
import unittest

import pythontk as ptk
from pythontk.core_utils.engines.scene_export.material_graph import MaterialGraph


def _doc():
    """A document holding one of everything the round-trip audit lost."""
    return {
        "version": MaterialGraph.VERSION,
        "app": "an_app",
        "name": "Audit",
        "settings": {"use_backface_culling": True, "surface_render_method": "BLENDED"},
        "properties": {"owner": "art"},
        "nodes": [
            {"id": "surface", "type": "Surface", "values": {"Coat Weight": 0.5, "Base Color": [0.8, 0.2, 0.1, 1.0]},
             "settings": {"subsurface_method": "BURLEY"}},
            {"id": "albedo", "type": "Image", "label": "albedo", "parent": "notes", "location": [-300.0, 200.0],
             "settings": {"extension": "CLIP"},
             "image": {"map_type": "Base_Color", "colorspace": "sRGB", "file": "C:/tex/Rock_BaseColor.png"}},
            {"id": "decal", "type": "Image",
             "image": {"map_type": "Base_Color", "colorspace": "sRGB", "file": "C:/tex/Decal_BaseColor.png"}},
            {"id": "tiles", "type": "Image",
             "image": {"map_type": "Base_Color", "colorspace": "sRGB", "file": "C:/tex/Tile_BaseColor.<UDIM>.png", "tiles": [1001, 1002]}},
            {"id": "packed", "type": "Image", "image": {"map_type": "ORM", "colorspace": "Non-Color", "stored": True}},
            {"id": "ramp", "type": "Ramp",
             "settings": {"color_ramp": {"interpolation": "EASE", "elements": [
                 {"position": 0.0, "color": [0, 0, 0, 1]}, {"position": 0.5, "color": [1, 0, 0, 1]}, {"position": 1.0, "color": [1, 1, 1, 1]}]}}},
            {"id": "number", "type": "Value", "outputs": {"Value": 0.37}},
            {"id": "notes", "type": "Frame", "label": "notes"},
            {"id": "wear", "type": "Group", "tree": {
                "version": MaterialGraph.VERSION, "app": "an_app", "name": "Wear",
                "nodes": [{"id": "tint", "type": "Color", "outputs": {"Color": [0.1, 0.2, 0.3, 1.0]}},
                          {"id": "out", "type": "GroupOutput"}],
                "links": [{"source": "tint", "output": "Color", "target": "out", "input": "Color"}]}},
        ],
        "links": [
            {"source": "albedo", "output": "Color", "target": "surface", "input": "Base Color"},
            {"source": "number", "output": "Value", "target": "ramp", "input": "Fac"},
            {"source": "wear", "output": "Color", "target": "surface", "input": "Emission Color"},
        ],
    }


class TestTheShape(unittest.TestCase):
    def test_the_root_registers_it(self):
        self.assertIs(ptk.MaterialGraph, MaterialGraph)

    def test_a_document_of_everything_is_sound(self):
        self.assertEqual(MaterialGraph.problems(_doc()), [])

    def test_it_is_plain_data(self):
        import json

        self.assertEqual(json.loads(json.dumps(_doc())), _doc())

    def test_another_version_is_named(self):
        self.assertTrue(MaterialGraph.problems(dict(_doc(), version=MaterialGraph.VERSION + 1)))

    def test_an_id_twice_is_named(self):
        doc = _doc()
        doc["nodes"].append({"id": "albedo", "type": "Image"})
        self.assertTrue(any("albedo" in line for line in MaterialGraph.problems(doc)))

    def test_a_link_to_a_node_that_is_not_there_is_named(self):
        doc = _doc()
        doc["links"].append({"source": "ghost", "output": "Color", "target": "surface", "input": "Alpha"})
        self.assertTrue(any("ghost" in line for line in MaterialGraph.problems(doc)))

    def test_a_link_may_say_its_end_is_one_component_of_a_plug(self):
        document = _doc()
        document["links"][0].update(output_of=["Color", 1], input_of=["Base", 0])
        self.assertEqual(MaterialGraph.problems(document), [])
        document["links"][0]["output_of"] = "Color"
        self.assertTrue(MaterialGraph.problems(document))

    def test_a_parent_that_is_not_there_is_named(self):
        doc = _doc()
        doc["nodes"][1]["parent"] = "nowhere"
        self.assertTrue(any("nowhere" in line for line in MaterialGraph.problems(doc)))

    def test_a_groups_own_tree_is_checked_too(self):
        doc = _doc()
        doc["nodes"][-1]["tree"]["links"].append({"source": "ghost", "output": "x", "target": "out", "input": "Color"})
        self.assertTrue(any("ghost" in line and "wear" in line for line in MaterialGraph.problems(doc)))


class TestDiff(unittest.TestCase):
    """How a rebuilt graph differs from the one that was saved."""

    def test_a_document_is_itself(self):
        self.assertEqual(MaterialGraph.diff(_doc(), copy.deepcopy(_doc())), [])

    def test_order_and_float_noise_are_no_difference(self):
        other = copy.deepcopy(_doc())
        other["nodes"].reverse()
        other["links"].reverse()
        other["nodes"][-1]["values"]["Coat Weight"] = 0.5 + 1e-9
        self.assertEqual(MaterialGraph.diff(_doc(), other), [])

    def test_a_value_that_changed_is_named_by_node_and_key(self):
        other = copy.deepcopy(_doc())
        other["nodes"][0]["values"]["Coat Weight"] = 0.0
        (line,) = MaterialGraph.diff(_doc(), other)
        self.assertIn("surface", line)
        self.assertIn("Coat Weight", line)

    def test_a_number_that_came_back_a_list_is_named(self):
        """A socket rebuilt with another shape (a float saved, a vector
        rebuilt) is one difference named, and a zero is a number, not an empty
        list or mapping (2026-12-04 review: a TypeError, and ``0`` read as
        ``[]`` or ``{}``)."""
        for saved, rebuilt in ((0.5, [0.5, 0.5, 0.5]), ([0.5, 0.5, 0.5], 0.5), (0, []), (0, {})):
            with self.subTest(saved=saved, rebuilt=rebuilt):
                ours, other = copy.deepcopy(_doc()), copy.deepcopy(_doc())
                ours["nodes"][0]["values"]["Coat Weight"] = saved
                other["nodes"][0]["values"]["Coat Weight"] = rebuilt
                self.assertEqual(
                    MaterialGraph.diff(ours, other),
                    [f"surface.values.Coat Weight: {saved!r} became {rebuilt!r}"],
                )

    def test_each_loss_the_audit_measured_is_seen(self):
        cases = {
            "a ramp's stops": lambda d: d["nodes"][5]["settings"]["color_ramp"]["elements"].pop(1),
            "a constant's value": lambda d: d["nodes"][6]["outputs"].update(Value=0.0),
            "a group's tree": lambda d: d["nodes"][8].pop("tree"),
            "a node inside a group": lambda d: d["nodes"][8]["tree"]["nodes"][0]["outputs"].update(Color=[0, 0, 0, 1]),
            "a setting": lambda d: d["nodes"][0]["settings"].pop("subsurface_method"),
            "a label": lambda d: d["nodes"][1].pop("label"),
            "a frame's hold": lambda d: d["nodes"][1].pop("parent"),
            "an image's color space": lambda d: d["nodes"][4]["image"].update(colorspace="sRGB"),
            "a tiled image": lambda d: d["nodes"][3]["image"].pop("tiles"),
            "an image's file": lambda d: d["nodes"][2]["image"].update(file="C:/tex/Rock_BaseColor.png"),
            "the material's setting": lambda d: d["settings"].update(use_backface_culling=False),
            "a custom property": lambda d: d["properties"].pop("owner"),
            "a link": lambda d: d["links"].pop(0),
            "a node": lambda d: d["nodes"].pop(6),
        }
        for what, lose in cases.items():
            with self.subTest(loss=what):
                other = copy.deepcopy(_doc())
                lose(other)
                self.assertTrue(MaterialGraph.diff(_doc(), other), what)

    def test_where_a_node_sits_is_not_compared_unless_asked(self):
        other = copy.deepcopy(_doc())
        other["nodes"][1]["location"] = [0.0, 0.0]
        self.assertEqual(MaterialGraph.diff(_doc(), other), [])
        self.assertTrue(MaterialGraph.diff(_doc(), other, layout=True))


class TestImages(unittest.TestCase):
    def test_every_image_is_listed_a_groups_too(self):
        doc = _doc()
        doc["nodes"][-1]["tree"]["nodes"].append({"id": "grime", "type": "Image", "image": {"map_type": "Roughness"}})
        ids = [path for path, _ in MaterialGraph.images(doc)]
        self.assertEqual(ids, ["albedo", "decal", "tiles", "packed", "wear/grime"])

    def test_two_images_of_one_map_type_take_two_files_in_order(self):
        """A base color and a decal are both a Base_Color: they stay two."""
        files = ["D:/new/Hull_BaseColor.png", "D:/new/Stripe_BaseColor.png", "D:/new/Hull_ORM.png"]
        bound = MaterialGraph.rebind(_doc(), files)
        self.assertEqual(bound["albedo"], files[0])
        self.assertEqual(bound["decal"], files[1])
        self.assertEqual(bound["packed"], files[2])

    def test_fewer_files_than_images_of_a_type_share_the_last(self):
        """One fresh base color for a template with three: each takes it, as
        the one file of a type always did."""
        bound = MaterialGraph.rebind(_doc(), ["D:/new/Hull_BaseColor.png"])
        self.assertEqual({bound["albedo"], bound["decal"], bound["tiles"]}, {"D:/new/Hull_BaseColor.png"})
        self.assertNotIn("packed", bound)

    def test_the_tiles_of_one_set_are_one_file(self):
        """A tile set is one image: its second tile is not the decal's file."""
        files = ["D:/new/Hull_BaseColor.1001.png", "D:/new/Hull_BaseColor.1002.png", "D:/new/Stripe_BaseColor.png"]
        bound = MaterialGraph.rebind(_doc(), files)
        self.assertEqual(bound["albedo"], files[0])
        self.assertEqual(bound["decal"], files[2])

    def test_a_file_of_no_type_binds_nothing(self):
        self.assertEqual(MaterialGraph.rebind(_doc(), ["D:/new/crate.png"]), {})


if __name__ == "__main__":
    unittest.main()

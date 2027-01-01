# !/usr/bin/python
# coding=utf-8
"""FbxNodes (where an FBX's nodes stand and how each moves) and the copy of the file
an importer makes the objects of, ``FbxMedia.plain_copy``.

Every place asserted here is worked out by hand from FBX's own rule, not read back
from the code. Added: 2026-12-15.
"""

import os
import tempfile
import unittest

import numpy as np

from pythontk import FbxFile, FbxMedia, FbxNode, FbxNodes, FbxWriter

LINE, STEP, STEP_AHEAD, EASE = 0x4, 0x2, 0x102, 0x408
SECOND = FbxWriter.TICKS_PER_SECOND


class Sheet:
    """A small FBX written by hand: objects, their links and their keys."""

    def __init__(self, fps=30.0, up="Y", original=None):
        self.fps, self.up, self.original = fps, up, original
        self.objects, self.links = FbxNode("Objects"), FbxNode("Connections")
        self.ids, self.last = {}, 1000

    def add(self, record, name="", kind="", under=0, prop=None, rows=None, flags=""):
        self.last += 1
        held = self.objects.add(record, FbxWriter.i64(self.last), f"{name}\x00\x01{record}", kind)
        if rows:
            stated = held.add("Properties70")
            for key, value in rows.items():
                values = value if isinstance(value, tuple) else (value,)
                stated.p(key, "", "", flags, *values)
        self.link(self.last, under, prop)
        return self.last, held

    def link(self, child, parent, prop=None):
        self.links.add("C", "OP" if prop else "OO", FbxWriter.i64(child), FbxWriter.i64(parent), *([prop] if prop else []))

    def node(self, name, kind="Null", under=0, **rows):
        uid, _held = self.add("Model", name, kind, under, rows={k.replace("_", " "): v for k, v in rows.items()})
        self.ids[name] = uid
        return uid

    def key(self, node, prop, axis, rows, flag=LINE, take="Take", layer="", ends=(), flags=None):
        stack = self.ids.get(take) or self.ids.setdefault(take, self.add("AnimationStack", take)[0])
        layer = (take, layer)
        over = self.ids.get(layer) or self.ids.setdefault(layer, self.add("AnimationLayer", "L", under=stack)[0])
        driver, _held = self.add("AnimationCurveNode", "T", under=over)
        self.link(driver, node, prop)
        _id, curve = self.add("AnimationCurve", under=driver, prop=f"d|{axis}")
        flags = flags or [flag]
        counts = [1] * len(flags) if len(flags) > 1 else [len(rows)]
        curve.add("KeyTime", FbxWriter.array("l", [round(frame * SECOND / self.fps) for frame, _v in rows]))
        curve.add("KeyValueFloat", FbxWriter.array("f", [v for _f, v in rows]))
        curve.add("KeyAttrFlags", FbxWriter.array("i", flags))
        curve.add("KeyAttrDataFloat", FbxWriter.array("f", [0.0] * 4 * len(flags)))
        curve.add("KeyAttrRefCount", FbxWriter.array("i", counts))
        for side, letter in zip(("Pre-Extrapolation", "Post-Extrapolation"), ends):
            curve.add(side).add("Type", letter)
        return curve

    def skin(self, mesh, joints):
        """Bind *mesh* to *joints* (``{joint: where it stood}``), the mesh at the origin."""
        geometry, _held = self.add("Geometry", "", "Mesh", mesh)
        skin, _held = self.add("Deformer", "", "Skin", geometry)
        for joint, place in joints.items():
            cluster, held = self.add("Deformer", "", "Cluster", skin)
            held.add("Transform", FbxWriter.array("d", np.linalg.inv(place).T.ravel().tolist()))
            held.add("TransformLink", FbxWriter.array("d", np.asarray(place, dtype=float).T.ravel().tolist()))
            self.link(joint, cluster)

    def write(self, path):
        settings = FbxNode("GlobalSettings")
        rows = settings.add("Properties70")
        up, front = (1, 2) if self.up == "Y" else (2, 1)
        stated = {"UpAxis": up, "UpAxisSign": 1, "FrontAxis": front, "FrontAxisSign": 1 if self.up == "Y" else -1}
        if self.original is not None:
            stated.update(OriginalUpAxis=self.original, OriginalUpAxisSign=1)
        for name, value in {**stated, "CoordAxis": 0, "CoordAxisSign": 1, "TimeMode": 14}.items():
            rows.p(name, "int", "Integer", "", value)
        rows.p("UnitScaleFactor", "double", "Number", "", 1.0)
        rows.p("CustomFrameRate", "double", "Number", "", float(self.fps))
        return FbxWriter.write(path, [*FbxWriter.header_records("a test"), settings, self.objects, self.links])


class _Files(unittest.TestCase):
    def setUp(self):
        held = tempfile.TemporaryDirectory()
        self.addCleanup(held.cleanup)
        self.dir = held.name

    def path(self, name):
        return os.path.join(self.dir, name)

    def nodes(self, sheet):
        return FbxNodes.load(sheet.write(self.path("a.fbx")))

    def assertStands(self, place, point, lands, msg=None):
        got = np.asarray(place) @ np.array([*point, 1.0])
        np.testing.assert_allclose(got[:3], lands, atol=1e-6, err_msg=msg or "")


class TestPlaces(_Files):
    """Where a node stands."""

    def test_a_turn_is_about_its_pivot(self):
        sheet = Sheet()
        uid = sheet.node("a", RotationPivot=(10.0, 0.0, 0.0), Lcl_Rotation=(0.0, 0.0, 90.0), Lcl_Translation=(0.0, 5.0, 0.0))
        place = self.nodes(sheet).local(uid)
        self.assertStands(place, (10, 0, 0), (10, 5, 0), "the pivot keeps its place")
        self.assertStands(place, (11, 0, 0), (10, 6, 0))

    def test_no_node_of_this_format_rides(self):
        """Every reader answers what the landing asks of a node: here, that none takes
        nothing of its parent while a skin places what it holds."""
        sheet = Sheet()
        uid = sheet.node("a")
        self.assertIs(self.nodes(sheet).rides(uid), False)

    def test_no_node_of_this_format_is_measured_from_its_pivot(self):
        """A reader says which nodes land with their origin at their pivot; this format's
        importer has made each object's data already, so none does."""
        sheet = Sheet()
        uid = sheet.node("a", RotationPivot=(10.0, 0.0, 0.0), ScalingPivot=(10.0, 0.0, 0.0))
        self.assertIsNone(self.nodes(sheet).origin(uid))

    def test_a_size_is_about_its_own_pivot(self):
        sheet = Sheet()
        uid = sheet.node("a", ScalingPivot=(10.0, 0.0, 0.0), Lcl_Scaling=(3.0, 1.0, 1.0))
        place = self.nodes(sheet).local(uid)
        self.assertStands(place, (10, 0, 0), (10, 0, 0))
        self.assertStands(place, (11, 0, 0), (13, 0, 0))

    def test_the_turns_before_and_after_its_own(self):
        """Before * own * after undone, each X then Y then Z; its own in its order. A
        node that is not said to heed them turns by its own alone."""
        sheet = Sheet()
        heeded = {"PreRotation": (0.0, 0.0, 90.0), "PostRotation": (0.0, 0.0, 90.0), "RotationOrder": 4}
        before = sheet.node("before", RotationActive=1, PreRotation=(0.0, 0.0, 90.0), Lcl_Rotation=(0.0, 90.0, 0.0))
        after = sheet.node("after", RotationActive=1, PostRotation=(0.0, 0.0, 90.0))
        order = sheet.node("order", RotationActive=1, RotationOrder=4, Lcl_Rotation=(90.0, 0.0, 90.0))
        plain = sheet.node("plain", **heeded, Lcl_Rotation=(90.0, 0.0, 90.0))
        nodes = self.nodes(sheet)
        self.assertStands(nodes.local(before), (0, 0, 1), (0, 1, 0), "its own first, to X, then the one before")
        self.assertStands(nodes.local(after), (1, 0, 0), (0, -1, 0))
        self.assertEqual((nodes.order(order), nodes.order(plain)), ("ZXY", "XYZ"))
        self.assertStands(nodes.local(order), (1, 0, 0), (0, 0, 1), "Z first, then X")
        self.assertStands(nodes.local(plain), (1, 0, 0), (0, 1, 0), "X first, then Z")

    def test_a_nodes_own_offset_moves_what_it_draws_and_no_child(self):
        sheet = Sheet()
        frozen = sheet.node("frozen", GeometricTranslation=(100.0, 0.0, 0.0))
        held = sheet.node("held", under=frozen, Lcl_Translation=(1.0, 2.0, 3.0))
        nodes = self.nodes(sheet)
        self.assertStands(nodes.offset(frozen), (0, 0, 0), (100, 0, 0))
        self.assertIsNone(nodes.offset(held))
        self.assertStands(nodes.world(held), (0, 0, 0), (1, 2, 3))

    def test_a_node_that_sets_its_parents_size_aside(self):
        """FBX's third rule of inheritance: its place is measured in the parent's
        size, its own drawing is not, and the size over the parent still holds."""
        sheet = Sheet()
        grown = sheet.node("grown", Lcl_Scaling=(2.0, 2.0, 2.0))
        upper = sheet.node("upper", "LimbNode", grown, Lcl_Scaling=(3.0, 3.0, 3.0))
        lower = sheet.node("lower", "LimbNode", upper, Lcl_Translation=(1.0, 0.0, 0.0), InheritType=2)
        usual = sheet.node("usual", "LimbNode", upper, Lcl_Translation=(1.0, 0.0, 0.0))
        nodes = self.nodes(sheet)
        self.assertStands(nodes.world(lower), (1, 0, 0), (6 + 2, 0, 0))
        self.assertStands(nodes.world(usual), (1, 0, 0), (6 + 6, 0, 0))

    def test_a_joint_is_bound_where_its_skin_says(self):
        """And what its skin does not name hangs from the one over it, as it stood then."""
        sheet = Sheet()
        grown = sheet.node("grown", Lcl_Scaling=(2.0, 2.0, 2.0))
        joint = sheet.node("joint", "LimbNode", grown, Lcl_Translation=(5.0, 0.0, 0.0))
        loose = sheet.node("loose", "LimbNode", joint, Lcl_Translation=(0.0, 3.0, 0.0))
        mesh = sheet.node("mesh", "Mesh")
        sheet.skin(mesh, {joint: FbxNodes.moved((5.0, 0.0, 0.0))[0]})
        nodes = self.nodes(sheet)
        self.assertEqual(nodes.linked, {joint})
        self.assertStands(nodes.world(joint), (0, 0, 0), (10, 0, 0))
        self.assertStands(nodes.bound(joint), (1, 0, 0), (6, 0, 0))
        self.assertStands(nodes.bound(loose), (0, 0, 0), (5, 3, 0))
        self.assertStands(nodes.skins[mesh], (1, 2, 3), (1, 2, 3))

    def test_a_group_sized_since_its_skin_was_bound_stood_at_the_size_it_had_then(self):
        """With no bind stated for it: the first joint bound under it tells, less the size
        that joint has of its own. Bug: a joint no skin names was taken to be bound at the
        group's size now, and stood at half of it."""
        for own in (1.0, 1.5):
            sheet = Sheet()
            grown = sheet.node("grown", Lcl_Scaling=(2.0, 2.0, 2.0))
            joint = sheet.node("joint", "LimbNode", grown, Lcl_Scaling=(own, own, own))
            lower = sheet.node("lower", "LimbNode", joint, Lcl_Translation=(4.0, 0.0, 0.0), InheritType=2)
            loose = sheet.node("loose", "LimbNode", lower, Lcl_Translation=(4.0, 0.0, 0.0), InheritType=2)
            mesh = sheet.node("mesh", "Mesh")
            sheet.skin(mesh, {joint: FbxNodes.sized((own, own, own))[0], lower: FbxNodes.moved((4.0 * own, 0.0, 0.0))[0]})
            nodes = self.nodes(sheet)
            self.assertStands(nodes.bound(grown), (1, 0, 0), (1, 0, 0))
            self.assertStands(nodes.bound(loose), (1, 0, 0), (4 * own + 4 + 1, 0, 0))
            self.assertStands(nodes.world(grown), (1, 0, 0), (2, 0, 0))

    def test_a_joint_nothing_is_bound_to_rests_at_no_size_of_its_own(self):
        """A stretched chain no skin reads (a rig's solver chain) rests as long as
        its joints are apart, its stretch left to its scale: a rest that held it
        counted it twice in a solver that reads length times scale."""
        sheet = Sheet()
        grown = sheet.node("grown", Lcl_Scaling=(2.0, 2.0, 2.0))
        upper = sheet.node("upper", "LimbNode", grown, Lcl_Scaling=(1.5, 1.0, 1.0))
        lower = sheet.node("lower", "LimbNode", upper, Lcl_Translation=(10.0, 0.0, 0.0), Lcl_Scaling=(1.5, 1.0, 1.0))
        held = sheet.node("held", "LimbNode", grown, Lcl_Scaling=(1.5, 1.0, 1.0))
        skinned = sheet.node("skinned", "LimbNode", held, Lcl_Translation=(10.0, 0.0, 0.0))
        mesh = sheet.node("mesh", "Mesh")
        sheet.skin(mesh, {skinned: FbxNodes.moved((30.0, 0.0, 0.0))[0]})
        nodes = self.nodes(sheet)
        self.assertStands(nodes.world(lower), (1, 0, 0), (30 + 2 * 1.5 * 1.5, 0, 0))
        self.assertStands(nodes.bound(lower), (1, 0, 0), (20 + 2, 0, 0))
        # One over a bound joint stands as it did when that was bound.
        self.assertStands(nodes.bound(held), (1, 0, 0), (3, 0, 0))

    def test_upright_is_meters_with_z_up(self):
        self.assertStands(self.nodes(Sheet(up="Y")).upright, (100, 200, 300), (1, -3, 2))
        self.assertStands(self.nodes(Sheet(up="Z")).upright, (100, 200, 300), (1, 2, 3))

    def test_a_file_says_whether_its_axes_are_its_scenes_own(self):
        """A writer states the up axis its scene stood on (``OriginalUpAxis``): the
        file's own where it turned nothing, so a root's settings are as they were set
        there; another, or none it knows, where it turned each root into the file's
        axes, as one that writes a Z-up scene Y up does. Added: 2026-12-19."""
        self.assertTrue(self.nodes(Sheet(up="Y", original=1)).own_axes)
        self.assertTrue(self.nodes(Sheet(up="Z", original=2)).own_axes)
        self.assertFalse(self.nodes(Sheet(up="Y", original=-1)).own_axes)
        self.assertFalse(self.nodes(Sheet(up="Y", original=2)).own_axes)
        self.assertFalse(self.nodes(Sheet(up="Y")).own_axes)  # it states none

    def test_a_setting_a_person_flagged_stands_where_no_other_does(self):
        """An importer writes a setting it could not read back as a person's property."""
        sheet = Sheet()
        uid, held = sheet.add("Model", "a", "Null", rows={"RotationActive": 1, "RotationOrder": 4}, flags="U")
        self.assertEqual(self.nodes(sheet).order(uid), "ZXY")
        held.children[0].p("RotationOrder", "enum", "", "", 1)
        self.assertEqual(self.nodes(sheet).order(uid), "XZY")


class TestMotion(_Files):
    """How a node moves."""

    def channel(self, rows, flag=LINE, **more):
        sheet = Sheet()
        uid = sheet.node("a")
        sheet.key(uid, "Lcl Translation", "X", rows, flag, **more)
        return self.nodes(sheet).curves("Take")[uid]["Lcl Translation"][0]

    def at(self, channel, *frames):
        return [round(v, 5) for v in channel.sample([round(f * SECOND / 30) for f in frames])]

    def test_a_line_a_step_and_an_ease(self):
        rows = ((0, 0.0), (10, 8.0), (20, 2.0))
        self.assertEqual(self.at(self.channel(rows), -5, 0, 5, 10, 15, 30), [0, 0, 4, 8, 5, 2])
        self.assertEqual(self.at(self.channel(rows, STEP), 0, 9, 10, 19, 20), [0, 0, 8, 8, 2])
        self.assertEqual(self.at(self.channel(rows, STEP_AHEAD), 0, 1, 10, 11, 20), [0, 8, 8, 2, 2])
        eased = self.at(self.channel(rows, EASE), 2.5, 5)
        self.assertEqual(eased, [8 * (3 * 0.25**2 - 2 * 0.25**3), 4], "flat tangents")

    def test_each_key_has_its_own_mode(self):
        rows = ((0, 0.0), (10, 8.0), (20, 2.0))
        self.assertEqual(self.at(self.channel(rows, flags=[STEP, LINE, LINE]), 5, 15), [0, 5])

    def test_it_repeats_past_its_ends(self):
        rows = ((0, 0.0), (10, 8.0), (20, 2.0))
        channel = self.channel(rows, ends="RA")
        self.assertEqual(self.at(channel, -5, 25, 45), [5, 6, 8], "a cycle before; after, one adding its rise")

    def test_what_it_says_of_itself(self):
        self.assertTrue(self.channel(((0, 3.0), (10, 3.0))).holds())
        self.assertFalse(self.channel(((0, 3.0), (10, 3.1))).holds())
        every = tuple((f, float(f * f)) for f in range(6))
        self.assertTrue(self.channel(every, EASE).baked(30.0), "a key on every frame leaves nothing between")
        self.assertTrue(self.channel(((0, 0.0), (10, 8.0))).baked(30.0), "straight")
        self.assertFalse(self.channel(((0, 0.0), (10, 8.0)), EASE).baked(30.0))
        self.assertFalse(self.channel(((0, 0.0), (10, 8.0)), ends="RR").baked(30.0))

    def test_a_node_is_sampled_whole(self):
        """The axes a take keys, the rest as the node rests."""
        sheet = Sheet()
        uid = sheet.node("a", Lcl_Translation=(1.0, 2.0, 3.0), Lcl_Scaling=(2.0, 2.0, 2.0))
        sheet.key(uid, "Lcl Translation", "Y", ((0, 0.0), (10, 10.0)))
        nodes = self.nodes(sheet)
        held = nodes.sampled(uid, nodes.curves("Take")[uid], [0, round(5 * SECOND / 30)])
        np.testing.assert_allclose(held["Lcl Translation"], [[1, 0, 3], [1, 5, 3]], atol=1e-6)
        self.assertStands(nodes.local(uid, held)[1], (1, 0, 0), (3, 5, 3))

    def test_a_takes_first_layer_and_its_alone(self):
        sheet = Sheet()
        uid = sheet.node("a")
        sheet.key(uid, "Lcl Translation", "X", ((0, 1.0), (10, 1.0)), layer="base")
        sheet.key(uid, "Lcl Translation", "X", ((0, 9.0), (10, 9.0)), layer="over")
        sheet.key(uid, "Lcl Translation", "Z", ((0, 5.0), (10, 5.0)), take="Other")
        nodes = self.nodes(sheet)
        self.assertEqual(nodes.takes(), ["Take", "Other"])
        self.assertEqual({a: self.at(c, 0) for a, c in nodes.curves("Take")[uid]["Lcl Translation"].items()}, {0: [1]})
        self.assertEqual(sorted(nodes.curves("Other")[uid]["Lcl Translation"]), [2])
        self.assertEqual(nodes.curves("None of it"), {})

    def test_the_frames_lines_need(self):
        """Every key; and every frame inside an ease, a step or a turn of them."""
        nodes = self.nodes(Sheet())
        frames = lambda c: [round(t * 30 / SECOND, 3) for t in nodes.frames([c], 30.0)]  # noqa: E731
        self.assertEqual(frames(self.channel(((0, 1.0), (4, 1.0)))), [0, 4], "it holds")
        self.assertEqual(frames(self.channel(((0.5, 0.0), (4, 8.0)), EASE)), [0.5, 1, 2, 3, 4])
        self.assertEqual(nodes.frames([], 30.0).size, 0)

    def test_a_file_at_a_rate_of_its_own(self):
        self.assertAlmostEqual(self.nodes(Sheet(fps=23.976)).fps, 23.976, places=6)

    def test_a_curve_that_is_damaged_says_so(self):
        sheet = Sheet()
        curve = sheet.key(sheet.node("a"), "Lcl Translation", "X", ((0, 0.0), (10, 1.0)))
        curve.children[1].props = [FbxWriter.array("f", [0.0])]
        with self.assertRaisesRegex(ValueError, "2 key times and 1 values"):
            self.nodes(sheet).curves("Take")

    def test_a_file_that_is_no_fbx_says_so(self):
        with open(self.path("a.fbx"), "w") as fh:
            fh.write("; FBX 7.4.0 project file\n")
        with self.assertRaises(ValueError):
            FbxNodes.load(self.path("a.fbx"))


class TestOpacity(_Files):
    """How clear a plain material says it is."""

    def opacity(self, model, **rows):
        sheet = Sheet()
        mesh = sheet.node("mesh", "Mesh")
        uid, held = sheet.add("Material", "m", under=mesh, rows=rows or {"DiffuseFactor": 1.0})
        held.add("ShadingModel", model)
        nodes = self.nodes(sheet)
        self.assertEqual(nodes.nodes[mesh].material_ids, [uid])
        return nodes.opacities.get(uid)

    def test_the_two_rows_multiply(self):
        rows = {"TransparentColor": (0.5, 0.5, 0.5), "TransparencyFactor": 0.5}
        self.assertEqual(self.opacity("Phong", **rows), 0.75)
        self.assertEqual(self.opacity("lambert", TransparentColor=(0.0, 0.0, 0.0), TransparencyFactor=1.0), 1.0)

    def test_the_one_number_wins(self):
        self.assertEqual(self.opacity("phong", TransparentColor=(1.0, 1.0, 1.0), TransparencyFactor=1.0, Opacity=0.25), 0.25)

    def test_one_that_says_nothing_or_is_another_kind_has_none(self):
        self.assertIsNone(self.opacity("phong"))
        self.assertIsNone(self.opacity("unknown", Opacity=0.25))

    def test_what_a_delivery_states_reads_back(self):
        """Each reader's rule of the three rows gives the one opacity: the two rows'
        product, the factor alone, and the number."""
        for alpha in (1.0, 0.4, 0.0):
            stated = FbxMedia.legacy_material_values({"pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, alpha]}})
            color, (factor,) = stated["TransparentColor"], stated["TransparencyFactor"]
            self.assertAlmostEqual(1 - sum(color) / 3 * factor, alpha)
            self.assertAlmostEqual(1 - factor, alpha)
            self.assertEqual(stated["Opacity"], (alpha,))


class TestPlainCopy(_Files):
    """The copy an importer makes the objects of."""

    def copy(self, sheet, **options):
        src = sheet.write(self.path("a.fbx"))
        with open(src, "rb") as fh:
            before = fh.read()
        told = FbxMedia.plain_copy(src, self.path("copy.fbx"), **options)
        with open(src, "rb") as fh:
            self.assertEqual(fh.read(), before, "the source is read and not written")
        self.assertEqual(told["path"], self.path("copy.fbx"))
        return told, FbxFile.load(told["path"], decode_arrays=FbxNodes.ARRAYS)

    @staticmethod
    def rows(fbx):
        """``{model name: {row: value}}``"""
        out = {}
        for record in fbx.iter_objects():
            if record["name"] == "Model":
                held = next((c["children"] for c in record["children"] if c["name"] == "Properties70"), ())
                out[fbx.object_name(record)] = {r["props"][0].decode(): r["props"][4:] for r in held}
        return out

    def test_it_says_no_place_and_no_motion(self):
        sheet = Sheet()
        uid = sheet.node(
            "a", Lcl_Translation=(1.0, 2.0, 3.0), PreRotation=(0.0, 0.0, 9.0), RotationOrder=4, InheritType=2,
            GeometricTranslation=(1.0, 0.0, 0.0), Visibility=0.0,
        )  # fmt: skip
        sheet.key(uid, "Lcl Translation", "X", ((0, 0.0), (10, 1.0)))
        told, copy = self.copy(sheet)
        self.assertEqual(self.rows(copy), {"a": {"Visibility": [0.0], FbxMedia.NODE_ID: [str(uid).encode()]}})
        self.assertEqual(copy.take_names(), [])
        self.assertFalse([kind for kind in copy.objects_census() if kind.startswith("Animation")])
        self.assertIsNone(told["root_skeleton"])

    def test_it_keeps_what_an_importer_reads_well(self):
        sheet = Sheet()
        joint = sheet.node("joint", "LimbNode", sheet.node("rig"))
        mesh = sheet.node("mesh", "Mesh")
        sheet.skin(mesh, {joint: np.eye(4)})
        sheet.add("Material", "m", under=mesh, rows={"DiffuseFactor": 1.0})
        _told, copy = self.copy(sheet)
        census = copy.objects_census()
        self.assertEqual({k: census.get(k) for k in ("Model", "Geometry", "Deformer", "Material")},
                         {"Model": 3, "Geometry": 1, "Deformer": 2, "Material": 1})  # fmt: skip
        self.assertEqual(len(copy.connections()), len(FbxFile.load(self.path("a.fbx")).connections()))

    def test_joints_at_the_root_stand_under_one_group(self):
        """An importer makes a skeleton of what is over a joint, and of the scene where
        nothing is."""
        sheet = Sheet()
        first, second = sheet.node("first", "LimbNode"), sheet.node("second", "LimbNode")
        held = sheet.node("held", "LimbNode", first)
        loose = sheet.node("loose")
        told, copy = self.copy(sheet)
        group = told["root_skeleton"]
        self.assertIn(FbxMedia.ROOT_SKELETON, self.rows(copy))
        over = {child: parent for kind, child, parent, _prop in copy.connections() if kind == "OO"}
        self.assertEqual({k: over[k] for k in (first, second, held, loose, group)},
                         {first: group, second: group, held: first, loose: 0, group: 0})  # fmt: skip

    def test_a_persons_properties_are_kept_and_the_formats_own_are_not(self):
        sheet = Sheet()
        _uid, held = sheet.add("Model", "a", "Null", rows={"owner": "a person"}, flags="U")
        held.children[0].p("RotationActive", "bool", "", "U", 1)
        _told, copy = self.copy(sheet)
        self.assertEqual(set(self.rows(copy)["a"]), {"owner", FbxMedia.NODE_ID})
        _told, copy = self.copy(sheet, properties=False)
        self.assertEqual(set(self.rows(copy)["a"]), {FbxMedia.NODE_ID})

    def picture(self, relative, whole, **options):
        sheet = Sheet()
        _uid, held = sheet.add("Texture", "t")
        held.add("FileName", whole)
        held.add("RelativeFilename", relative)
        _told, copy = self.copy(sheet, **options)
        record = next(r for r in copy.iter_objects() if r["name"] == "Texture")
        named = {c["props"][0].decode() for c in record["children"] if c["name"].lower().endswith("filename")}
        self.assertEqual(len(named), 1, "both its names are the one path")
        return os.path.normcase(named.pop())

    def test_a_picture_is_named_by_its_full_path(self):
        """From where the file is; else where it says it was; else beside it."""
        os.mkdir(self.path("maps"))
        for name in ("maps/wall.png", "far.png"):
            open(self.path(name), "wb").close()
        here = lambda name: os.path.normcase(os.path.normpath(self.path(name)))  # noqa: E731
        self.assertEqual(self.picture("maps\\wall.png", "Z:/gone/wall.png"), here("maps/wall.png"))
        self.assertEqual(self.picture("gone/wall.png", self.path("far.png")), here("far.png"))
        self.assertEqual(self.picture("gone/far.png", "Z:\\gone\\far.png"), here("far.png"))
        self.assertEqual(self.picture("gone/lost.png", "Z:/gone/lost.png"), here("gone/lost.png"), "none is there")

    def test_a_picture_may_be_another_file(self):
        open(self.path("far.png"), "wb").close()
        asked = []

        def file_of(path):
            asked.append(os.path.normcase(path))
            return self.path("empty.png")

        self.assertEqual(self.picture("far.png", "", file_of=file_of), os.path.normcase(self.path("empty.png")))
        self.assertEqual(asked, [os.path.normcase(self.path("far.png"))])

    def test_a_picture_on_disk_is_named_and_not_carried(self):
        """An importer packs what a file embeds, beside the picture it names: the
        copy names the one that is here, and carries only one that is not."""
        here = lambda name: os.path.normcase(os.path.normpath(self.path(name)))  # noqa: E731

        def copied(name):
            sheet = Sheet()
            _uid, held = sheet.add("Video", "v", "Clip")
            held.add("Filename", "Z:/gone/" + name)
            held.add("RelativeFilename", "gone/" + name)
            held.add("Content", b"the bytes")
            _told, copy = self.copy(sheet)
            record = next(r for r in copy.iter_objects() if r["name"] == "Video")
            rows = {c["name"]: c["props"] for c in record["children"]}
            return os.path.normcase(rows["Filename"][0].decode()), rows.get("Content")

        # Where the FBX SDK's readers write what a file embeds: <its name>.fbm.
        os.mkdir(self.path("a.fbm"))
        for name in ("beside.png", "a.fbm/brought.png"):
            open(self.path(name), "wb").close()
        self.assertEqual(copied("beside.png"), (here("beside.png"), None))
        self.assertEqual(copied("brought.png"), (here("a.fbm/brought.png"), None))
        self.assertEqual(copied("lost.png"), (here("gone/lost.png"), [b"the bytes"]))

    def test_a_file_it_cannot_copy_says_so(self):
        with open(self.path("text.fbx"), "w") as fh:
            fh.write("; FBX 7.4.0 project file\n")
        with self.assertRaises(ValueError):
            FbxMedia.plain_copy(self.path("text.fbx"), self.path("copy.fbx"))
        self.assertFalse(os.path.exists(self.path("copy.fbx")))


if __name__ == "__main__":
    unittest.main()

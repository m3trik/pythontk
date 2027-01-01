# !/usr/bin/python
# coding=utf-8
"""``ShadowRecord`` (``geo_utils/shadow_record.py``): the ``shadows`` record's
payload, v5, held to what every producer writes rather than to itself: the
one builder both DCC rigs' ``plane_record`` calls (``ShadowRecord.plane``),
over a plane's stamps as a scene holds them.

Pure Python, no DCC. A GLB carries the record as it stands (one layout, two
containers), so no second shape exists to hold it to.
"""

import json
import os
import sys
import unittest
from dataclasses import fields

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import pythontk as ptk  # noqa: E402

from pythontk.geo_utils import shadow_record  # noqa: E402

ShadowRecord = shadow_record.ShadowRecord

# ============================================================================
# The producers' side: a plane's stamps, and the record made of them
# ============================================================================

# Each twin's HORIZON_FRAME: Blender's exporter maps local +Y to FBX -Z.
_Y_UP_FRAME = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0))
_Z_UP_FRAME = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0))


def _stamps(kind="projected", *, atlas=False, horizon=True, **overrides):
    """A plane's stamps as both rigs name them: a *kind* rig in centimeters,
    *atlas* packed into the silhouette atlas, *horizon* baked (every rig's
    map at export, v3) and packed into the horizon atlas."""
    stamps = {
        "shadowRigType": kind,
        "sourceSize": 3.0,
        "shadowIntensity": 0.54,
        "falloffPower": 1.4,
        "fadeHeight": 240.0,
        "followSource": True,
        "groundHeight": 0.0,
        "footprintRadius": 42.4264,
        "objectHeight": 120.0,
        "maxStretch": 6.0,
        "canvasU0": -0.8,
        "canvasU1": 1.2,
        "canvasW0": -0.5,
        "canvasW1": 0.5,
    }
    if atlas:
        stamps.update(
            {
                "atlasTexture": "shadow_atlas_projected.png",
                "atlasScaleX": 0.5,
                "atlasScaleY": 0.5,
                "atlasOffsetX": 0.0,
                "atlasOffsetY": 0.5,
            }
        )
    if horizon:
        stamps.update(
            {
                "horizonTexture": "Lamp_horizon.png",
                "horizonSize": 128,
                "horizonSpans": 2,
                "horizonLevels": 7,
                "horizonBoundsA0": -60.0,
                "horizonBoundsA1": 60.0,
                "horizonBoundsB0": -55.0,
                "horizonBoundsB1": 65.0,
                "horizonHeightScale": 150.0,
                "horizonAtlas": "shadow_atlas_horizon.png",
                "horizonScaleX": 0.5,
                "horizonScaleY": 1.0,
                "horizonOffsetX": 0.5,
                "horizonOffsetY": 0.0,
            }
        )
    stamps.update(overrides)
    return stamps


def _reader(stamps):
    """A host's stamp read: a stamp's value, or the default given."""
    return lambda name, default=None: stamps.get(name, default)


def _plane_record(
    stamps,
    frame=_Y_UP_FRAME,
    *,
    name="Lamp_shadow",
    texture="C:/project/sourceimages/Lamp_shadow.png",
    source="shadow_source",
    contact="Lamp_contact_loc",
    directional=False,
    unit=0.01,
):
    """What a rig's ``ShadowRig.plane_record`` publishes of *stamps*, *unit*
    meters per unit of its lengths (a centimeter rig's 0.01): the hosts hand
    over their nodes' names, their exporter's *frame* and a stamp read."""
    read = _reader(stamps)
    return ShadowRecord.plane(
        read,
        name=name,
        source=source or "",
        contact=contact or "",
        directional=directional,
        texture=texture,
        unit_scale=unit,
        horizon=ShadowRecord.horizon(read, unit, frame),
    )


def _payload(planes):
    """The record ``ShadowRig.export_record`` makes of *planes* (the
    declaration stamps the version; every length is meters, so it states no
    unit)."""
    return ptk.SceneRecords.SHADOWS.make({"planes": list(planes)}).payload


#: Every plane a rig publishes, by what it carries: ``{label: (stamps,
#: producer overrides)}`` -- the overrides spelled for each twin's arguments.
_VARIANTS = {
    "projected": (_stamps(), {}),
    "projected, packed": (_stamps(atlas=True), {}),
    "horizon, both maps packed": (_stamps("horizon", atlas=True), {}),
    "horizon, its own map": (_stamps("horizon", horizonAtlas=""), {}),
    "no source, no contact, no silhouette": (
        _stamps(),
        {"source": "", "contact": "", "texture": ""},
    ),
    "directional source": (
        _stamps("horizon", sourceSize=0.0093),
        {"source": "sun", "directional": True},
    ),
}


# ============================================================================
# Tests
# ============================================================================


class TestRecordShape(unittest.TestCase):
    """What both DCC rigs publish is a ``ShadowRecord``."""

    def assertDeclared(self, payload):
        res = ShadowRecord.validate(payload)
        self.assertEqual((res.errors, res.warnings), ([], []))

    def test_every_plane_record_is_the_declared_shape(self):
        for frame in (_Y_UP_FRAME, _Z_UP_FRAME):
            for label, (stamps, overrides) in _VARIANTS.items():
                with self.subTest(variant=label, frame=frame):
                    plane = _plane_record(stamps, frame, **overrides)
                    self.assertDeclared(_payload([plane]))

    def test_a_centimeter_rig_is_written_in_meters(self):
        """Version 4 (2026-12-05) is in the frame: each length stamp goes
        from its rig's unit to meters -- the fade height among them -- and
        the ramp is a length in meters, one centimeter for every rig (the
        decision of 2026-12-05: it was one unit of the rig in Maya and of the
        record in Blender, so one scene saved in two units shadowed apart)."""
        plane = _plane_record(_stamps("horizon", atlas=True))
        self.assertAlmostEqual(plane["radius"], 0.424264)
        self.assertAlmostEqual(plane["fade_height"], 2.4)
        self.assertEqual(plane["falloff_power"], 1.4, "a ratio: never converted")
        self.assertEqual(plane["source_ramp"], 0.01, "one centimeter, in meters")
        self.assertDeclared(_payload([plane]))

    def test_a_length_keeps_the_precision_its_stamp_has(self):
        """To the nanometer: at six decimals a centimeter rig's 42.426407 was
        written as 0.424264 m by one host and 0.42426407 by the other. Added:
        2026-12-23"""
        plane = _plane_record(_stamps(footprintRadius=42.426407))
        self.assertEqual(plane["radius"], 0.42426407)

    def test_an_unstamped_plane_states_the_dials_defaults(self):
        """A plane from before a stamp existed is read as a new one is made:
        the same value, from the one table."""
        bare = {"objectHeight": 2.0, "footprintRadius": 1.0, "basePlaneSize": 1.0}
        plane = _plane_record(bare, unit=1.0)
        dials = ShadowRecord.dials(2.0)
        self.assertEqual(
            [plane[k] for k in ("intensity", "falloff_power", "max_stretch", "fade_height")],
            [dials[k][0] for k in ("shadowIntensity", "falloffPower", "maxStretch", "fadeHeight")],
        )
        self.assertEqual(plane["canvas"], list(ptk.ShadowConformance.CANVAS))
        self.assertTrue(plane["follow_source"])
        self.assertNotIn("horizon", plane)
        for name, (value, least, most) in dials.items():
            with self.subTest(dial=name):
                self.assertTrue(least <= value and (most is None or value <= most))

    def test_the_record_is_version_5_in_the_frame(self):
        """No ``unit_scale``: every length is meters, +Y up. A version 3
        record is refused with rule 6's sentence, naming the release whose
        writer writes version 5. Added: 2026-12-05"""
        spec = ptk.SceneRecords.SHADOWS
        self.assertEqual(spec.version, 5)
        self.assertTrue(spec.in_frame)
        self.assertEqual(spec.outside_frame, "")
        self.assertNotIn("unit_scale", ShadowRecord.json_schema()["properties"])
        self.assertNotIn("unit_scale", spec.assembly_for())
        self.assertNotIn("record's unit", spec.assembly_for())
        self.assertEqual(spec.since, "pythontk 0.33.0")
        v3 = {"version": 3, "unit_scale": 0.01, "planes": [_plane_record(_stamps())]}
        record, refusal = ptk.SceneRecords.accepted(spec, v3)
        self.assertIsNone(record)
        self.assertTrue(
            refusal.endswith("export the delivery again with pythontk 0.33.0 or later"),
            refusal,
        )

    def test_the_ground_lift_and_the_ramp_are_lengths_in_meters(self):
        """A plane's quad sits 0.0001 m (0.1 mm) over its ground and its
        source ramps in over 0.01 m, whatever unit the scene was saved in --
        stated once, here, and quoted by the record's text (the decision of
        2026-12-05; a count of a unit put one scene's planes 9.9 mm apart).
        Added: 2026-12-05"""
        self.assertEqual(ShadowRecord.GROUND_LIFT, 0.0001)
        self.assertEqual(ShadowRecord.SOURCE_RAMP, 0.01)
        text = ptk.SceneRecords.SHADOWS.assembly_for({"planes": [{"follow_source": True}]})
        self.assertIn(f"{ShadowRecord.GROUND_LIFT} m above the ground", text)
        (ramp,) = [f for f in shadow_record.ShadowPlane.describe() if f.name == "source_ramp"]
        self.assertIn("meters", ramp.help)
        self.assertNotIn("unit", ramp.help)

    def test_every_rig_type_carries_its_horizon_and_states_its_draw(self):
        """v3 (2026-11-07): a horizon map on every plane, whatever the rig's
        type; the type is the silhouette's draw choice, never a field."""
        for label, (stamps, overrides) in _VARIANTS.items():
            with self.subTest(variant=label):
                plane = _plane_record(stamps, **overrides)
                self.assertIn("horizon", plane)
                self.assertNotIn("type", plane)
                if "silhouette" in plane:
                    self.assertEqual(
                        plane["silhouette"]["draw"], stamps["shadowRigType"] == "projected"
                    )
        planes = [_plane_record(s, **o) for s, o in _VARIANTS.values()]
        self.assertTrue(any("silhouette" not in p for p in planes))
        self.assertTrue(any("atlas" in p.get("silhouette", {}) for p in planes))

    def test_the_horizon_builder_writes_the_declared_block(self):
        """``ShadowRecord.horizon`` -- the one builder both rigs call."""
        block = ShadowRecord.horizon(_reader(_stamps("horizon")), 1.0, _Y_UP_FRAME)
        res = shadow_record.ShadowPlaneHorizon.validate(block)
        self.assertEqual((res.errors, res.warnings), ([], []))
        self.assertEqual(ShadowRecord.horizon(_reader({}), 1.0, _Y_UP_FRAME), {})

    def test_a_baked_maps_stamps_are_the_block_it_publishes(self):
        """What a bake stamps is what the record reads, the names a saved
        scene holds; a plane packed already keeps its rect."""
        box = ptk.ShadowHorizonConformance._box(-1, 1, 0, 2, -1, 1)
        hmap, key = ptk.ShadowHorizon.bake_in_frame([box], np.eye(4), (0, 0, 0), 0.0, size=32)
        stamps = ShadowRecord.horizon_stamps(_reader({}), "C:/tex/Box_horizon.png", hmap, key)
        self.assertEqual(
            set(stamps),
            {
                "horizonTexture", "horizonHash",
                "horizonSize", "horizonSpans", "horizonLevels",
                "horizonBoundsA0", "horizonBoundsA1", "horizonBoundsB0", "horizonBoundsB1",
                "horizonHeightScale",
                "horizonScaleX", "horizonScaleY", "horizonOffsetX", "horizonOffsetY",
            },
        )  # fmt: skip
        self.assertEqual({type(v) for v in stamps.values()}, {str, int, float})
        self.assertEqual(stamps["horizonHash"], key)
        block = ShadowRecord.horizon(_reader(stamps), 0.5, _Y_UP_FRAME)
        self.assertEqual(
            (block["texture"], block["size"], block["spans"]),
            ("Box_horizon.png", hmap.size, hmap.spans),
        )
        self.assertEqual(block["bounds"], [round(v * 0.5, 6) for v in hmap.bounds])
        self.assertEqual(block["height_scale"], round(hmap.height_scale * 0.5, 6))
        packed = _stamps(atlas=True)
        again = ShadowRecord.horizon_stamps(_reader(packed), "Lamp_horizon.png", hmap, key)
        self.assertNotIn("horizonScaleX", again)

    def test_every_stamp_a_plane_is_read_by_is_listed(self):
        """What a detached plane sheds: a stamp the record reads and the list
        misses would ship with a plain plane."""
        asked = set()

        def read(name, default=None):
            asked.add(name)
            return _stamps("horizon", atlas=True).get(name, default)

        ShadowRecord.plane(read, name="p", texture="p.png", horizon=None)
        ShadowRecord.horizon(read, 1.0, _Y_UP_FRAME)
        self.assertLessEqual(asked, ShadowRecord.stamps())

    def test_a_rig_is_named_for_its_target_and_its_source(self):
        """Every node, material and image of a rig is named off its base:
        saved data."""

        def base(targets, source="", taken=()):
            return ShadowRecord.rig_base(targets, source, lambda name: name in taken)

        self.assertEqual(base(["Box"]), "Box")
        self.assertEqual(base(["Box"], "shadow_source"), "Box")
        self.assertEqual(base(["Box"], "sun"), "Box_sun")
        self.assertEqual(base(["Box", "Crate"], "sun"), "combined_sun")
        self.assertEqual(base([]), "combined")
        self.assertEqual(base(["Box"], taken=("Box_shadow_grp",)), "Box1")
        self.assertEqual(
            base(["Box"], "sun", ("Box_sun_shadow_grp", "Box_sun1_shadow_grp")), "Box_sun2"
        )

    def test_a_copy_of_a_rigs_group_is_one(self):
        """A host numbers the copy. Bug: Set Source on a rig copied whole found no
        group of it, and a delete left it. Fixed: 2026-12-24"""
        for name in ("Box_shadow_grp", "Box_shadow_grp1", "Box_shadow_grp.001"):
            self.assertTrue(ShadowRecord.is_rig_group(name), name)
        for name in ("Box_shadow", "shadow_grp_Box", "Box_shadow_grp_old", "grp1"):
            self.assertFalse(ShadowRecord.is_rig_group(name), name)

    def test_the_published_fade_terms_are_the_models(self):
        """What a plane states is what ``ShadowProjection.fade`` reads: its
        lengths, its ``source_ramp`` among them, are meters; the contact and
        source points a host reads in its own unit are times *unit* (meters
        per unit, ``ShadowRecord.fade``); a plane whose contact or source does
        not resolve draws at its intensity. Changed: 2026-12-05 (version 4:
        the plane's lengths are meters, no record unit)."""
        unit = 0.01
        C, L = (0.0, 0.0, 0.0), (120.0, 0.6, 40.0)  # the source 0.6 cm up
        for stamps in (_stamps(), _stamps(objectHeight=60.0)):
            plane = _plane_record(stamps)
            with self.subTest(height=plane["height"]):
                fade = ptk.ShadowProjection.fade(
                    [v * unit for v in C],
                    [v * unit for v in L],
                    plane["ground"],
                    plane["radius"],
                    plane["height"],
                    max_stretch=plane["max_stretch"],
                    intensity=plane["intensity"],
                    falloff_power=plane["falloff_power"],
                    fade_height=plane["fade_height"],
                    source_ramp=plane["source_ramp"],
                )
                self.assertTrue(0.0 < fade <= plane["intensity"])
                self.assertEqual(ptk.ShadowRecord.fade(plane, unit, C, L), fade)
                self.assertEqual(ptk.ShadowRecord.fade(plane, unit), plane["intensity"])
        # The ramp scales the source's term alone: twice the ramp, half the fade.
        one, two = _plane_record(_stamps()), _plane_record(_stamps())
        two["source_ramp"] = 2.0 * one["source_ramp"]
        self.assertAlmostEqual(
            ptk.ShadowRecord.fade(two, unit, C, L) / ptk.ShadowRecord.fade(one, unit, C, L),
            0.5,
            places=9,
        )

    def test_the_canvas_is_the_planes_for_every_reader(self):
        """The canvas decides where a following plane is placed, so every
        reader holds it -- never the GLB-only silhouette, whose absence left
        a reader placing by the default and clipping the penumbra. Added:
        2026-11-07."""
        plane = _plane_record(_stamps())
        self.assertEqual(plane["canvas"], [-0.8, 1.2, -0.5, 0.5])
        self.assertNotIn("canvas", plane["silhouette"])
        other = ShadowRecord.json_schema(reader="another")["$defs"]["ShadowPlane"]
        self.assertIn("canvas", other["required"])
        self.assertIn("source_ramp", other["required"])


class TestRejections(unittest.TestCase):
    """A payload that breaks the shape is named where it breaks."""

    def _plane(self):
        return _plane_record(_stamps("horizon", atlas=True))

    def test_a_missing_required_key_is_an_error(self):
        plane = self._plane()
        del plane["contact"]
        del plane["horizon"]["frame_b"]
        del plane["silhouette"]["draw"]
        res = ShadowRecord.validate(_payload([plane]))
        self.assertEqual(
            res.errors,
            [
                "planes[0].missing required key 'contact'",
                "planes[0].horizon.missing required key 'frame_b'",
                "planes[0].silhouette.missing required key 'draw'",
            ],
        )

    def test_a_plane_with_no_horizon_map_is_refused(self):
        """Every plane's map is required: a producer bakes it at export, and
        leaves out a plane it cannot bake rather than publish it without."""
        plane = _plane_record(_stamps(horizon=False))
        self.assertNotIn("horizon", plane)
        res = ShadowRecord.validate(_payload([plane]))
        self.assertEqual(res.errors, ["planes[0].missing required key 'horizon'"])

    def test_a_value_of_the_wrong_type_is_an_error(self):
        """No producer writes a null here: ``source`` is ``""`` when the rig
        has none, and a block the plane does not carry is absent."""
        plane = self._plane()
        plane.update(
            source=None, follow_source=1, radius="60", fade_height=None, canvas=[-1.0, 1.0]
        )
        plane["silhouette"].update(atlas=None, draw="yes")
        plane["horizon"]["size"] = 128.5
        res = ShadowRecord.validate(_payload([plane]))
        self.assertCountEqual(
            res.errors,
            [
                "planes[0].follow_source: expected boolean, got integer",
                "planes[0].radius: expected number, got string",
                "planes[0].source: expected string, got null",
                "planes[0].fade_height: expected number, got null",
                "planes[0].horizon.size: expected integer, got number",
                "planes[0].canvas: expected 4 items, got 2",
                "planes[0].silhouette.draw: expected boolean, got string",
                "planes[0].silhouette.atlas: expected a mapping for nested schema",
            ],
        )

    def test_a_whole_number_written_as_a_float_is_that_integer(self):
        """A horizon map's ``size`` written ``128.0`` is the integer 128 (JSON
        Schema's rule), as a reader in another language reads it: it was
        refused here. A
        record a reader accepts holds it as the integer, which a Python
        reader can index and count by. Added: 2026-12-04"""
        plane = self._plane()
        plane["horizon"]["size"] = 128.0
        payload = json.loads(json.dumps(_payload([plane])))
        self.assertEqual(ShadowRecord.validate(payload).errors, [])
        record, refusal = ptk.SceneRecords.accepted(ptk.SceneRecords.SHADOWS, payload)
        self.assertIsNone(refusal)
        size = record["planes"][0]["horizon"]["size"]
        self.assertEqual((size, type(size)), (128, int))

    def test_a_ramp_a_reader_would_divide_by_zero_is_an_error(self):
        """``source_ramp`` is the fade's divisor: none, or under none, is
        refused rather than left to each reader's arithmetic. Added:
        2026-11-07."""
        for ramp in (0.0, -0.01):
            with self.subTest(ramp=ramp):
                plane = self._plane()
                plane["source_ramp"] = ramp
                res = ShadowRecord.validate(_payload([plane]))
                self.assertEqual(len(res.errors), 1, res.errors)
                self.assertIn("planes[0].source_ramp", res.errors[0])

    def test_a_value_outside_its_vocabulary_is_an_error(self):
        plane = self._plane()
        plane.update(source_type="spot")
        res = ShadowRecord.validate(_payload([plane]))
        self.assertEqual(
            res.errors,
            ["planes[0].source_type: 'spot' is not one of ['point', 'directional']"],
        )

    def test_a_v2_plane_leaves_its_retired_fields_behind(self):
        """A v2 plane's ``type`` and its silhouette's image on the plane
        itself (``texture``, ``atlas``) are no v3 field: ``make`` drops each,
        and the plane still lacks its fade terms -- and the record's version
        refuses it whole (``SceneRecords.problems``)."""
        v2 = {
            k: v
            for k, v in _plane_record(_stamps()).items()
            if k not in ("silhouette", "falloff_power", "fade_height", "source_ramp")
        }
        v2.update(type="projected", texture="Lamp_shadow.png", atlas="atlas.png")
        made = _payload([v2])["planes"][0]
        for retired in ("type", "texture", "atlas"):
            self.assertNotIn(retired, made)
        res = ShadowRecord.validate(_payload([made]))
        self.assertEqual(
            res.errors,
            [
                "planes[0].missing required key 'falloff_power'",
                "planes[0].missing required key 'fade_height'",
                "planes[0].missing required key 'source_ramp'",
            ],
        )


class TestPublishedForms(unittest.TestCase):
    """The JSON Schema other languages generate their types from, and the
    defaults a reader fills an unsaid field with."""

    def test_the_shape_publishes_a_json_schema(self):
        schema = ShadowRecord.json_schema()
        json.dumps(schema)
        self.assertEqual(schema["title"], "ShadowRecord")
        self.assertEqual(
            set(schema["$defs"]),
            {"ShadowPlane", "ShadowPlaneHorizon", "ShadowPlaneSilhouette", "ShadowPlaneAtlas"},
        )
        self.assertEqual(schema["required"], ["version", "planes"])
        plane = schema["$defs"]["ShadowPlane"]
        self.assertIn("horizon", plane["required"])
        self.assertNotIn("silhouette", plane["required"])
        self.assertNotIn("type", plane["properties"])

    def test_the_silhouette_is_the_glbs_alone(self):
        """An extension (``readers=("glb",)``): every other reader's view, the
        one its generated types come from, holds no silhouette, and a reader
        without it draws the horizon."""
        other = ShadowRecord.json_schema(reader="another")
        self.assertEqual(set(other["$defs"]), {"ShadowPlane", "ShadowPlaneHorizon"})
        self.assertNotIn("silhouette", other["$defs"]["ShadowPlane"]["properties"])
        glb = ShadowRecord.json_schema(reader="glb")
        self.assertIn("silhouette", glb["$defs"]["ShadowPlane"]["properties"])

    def test_every_field_says_what_it_is(self):
        schema = ShadowRecord.json_schema()
        objects = {"ShadowRecord": schema, **schema["$defs"]}
        for name, node in objects.items():
            for key, prop in node["properties"].items():
                with self.subTest(field=f"{name}.{key}"):
                    self.assertTrue(prop.get("description"))

    def test_the_vocabularies_are_pythontks_own(self):
        plane = ShadowRecord.json_schema()["$defs"]["ShadowPlane"]["properties"]
        self.assertEqual(plane["source_type"]["enum"], list(shadow_record.SOURCE_TYPES))

    def test_the_rig_types_are_reachable_from_the_root(self):
        """Both DCC rigs read the vocabulary off ``ptk.ShadowRecord`` -- never
        the submodule -- and it stays a class constant, not a record field."""
        self.assertEqual(ptk.ShadowRecord.RIG_TYPES, shadow_record.RIG_TYPES)
        self.assertNotIn("RIG_TYPES", {f.name for f in fields(ShadowRecord)})
        self.assertNotIn("RIG_TYPES", ShadowRecord.json_schema()["properties"])

    def test_a_plane_starts_as_the_rigs_write_it(self):
        """A plane's defaults are a rig's starting values; "" is no node, the
        spelling both rigs write and every reader takes as none; the fade's
        terms are the model's defaults."""
        plane = shadow_record.ShadowPlane()
        self.assertEqual((plane.source, plane.contact), ("", ""))
        self.assertEqual(plane.falloff_power, ptk.ShadowProjection.DEFAULT_FALLOFF_POWER)
        self.assertEqual(plane.fade_height, 2.0 * plane.height)
        self.assertEqual(plane.source_ramp, ShadowRecord.SOURCE_RAMP)
        # A mutable default is the plane's own, never shared.
        self.assertEqual(plane.canvas, list(ptk.ShadowConformance.CANVAS))
        self.assertIsNot(plane.canvas, shadow_record.ShadowPlane().canvas)

    def test_the_retired_block_names_say_where_they_went(self):
        """The v2 GLB block (``ShadowBlock`` and its parts) retired with v3:
        the moved-names table names the record that replaced it."""
        for name in ("ShadowBlock", "ShadowBlockPlane", "ShadowBlockHorizon"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(shadow_record, name))
                self.assertEqual(ptk.MOVED_NAMES[name][0], "pythontk.ShadowRecord")


if __name__ == "__main__":
    unittest.main()

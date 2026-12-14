#!/usr/bin/python
# coding=utf-8
"""
Tests for MapFactory grouping/filtering helpers used by mayatk.MatConverter:
- group_textures_by_set
- filter_redundant_maps

These drive multi-set detection and PBR map dedup. They have no on-disk
side effects — pure dict transforms.
"""

import os
import unittest

from pythontk import MapFactory

from conftest import BaseTestCase


class GroupTexturesBySetTest(BaseTestCase):
    def test_single_set(self):
        files = [
            "/x/asset_BaseColor.png",
            "/x/asset_Normal.png",
            "/x/asset_Roughness.png",
        ]
        sets = MapFactory.group_textures_by_set(files)
        self.assertEqual(len(sets), 1, f"Expected one set, got {sets}")
        only = next(iter(sets.values()))
        self.assertEqual(len(only), 3)

    def test_multiple_sets(self):
        files = [
            "/x/wood_BaseColor.png",
            "/x/wood_Normal.png",
            "/x/metal_BaseColor.png",
            "/x/metal_Roughness.png",
        ]
        sets = MapFactory.group_textures_by_set(files)
        self.assertEqual(len(sets), 2, f"Expected two sets, got {list(sets)}")
        # Each set has 2 files
        for files_in_set in sets.values():
            self.assertEqual(len(files_in_set), 2)

    def test_empty_input(self):
        self.assertEqual(MapFactory.group_textures_by_set([]), {})

    def test_returns_full_paths_not_basenames(self):
        files = ["/some/dir/asset_Normal.png"]
        sets = MapFactory.group_textures_by_set(files)
        only_files = next(iter(sets.values()))
        self.assertEqual(only_files, files)


class LobeNamedSetTest(BaseTestCase):
    """A set whose OWN name ends in a lobe word is read against its neighbors.

    ``Hero_Coat_Roughness`` is a coat roughness of set ``Hero`` (OpenPBR) or the
    roughness of a garment set ``Hero_Coat``; the name alone cannot say which.
    Once the OpenPBR lobe types were registered every such garment map read as
    a lobe map, so ``Hero_Coat_BaseColor`` stayed in ``Hero_Coat`` while its
    normal, roughness and color split off into a phantom set ``Hero`` as coat
    maps. ``MapFactory.classify_textures`` reads each file against the others:
    a set named for a lobe keeps its base maps, an OpenPBR set keeps its lobes.
    """

    @staticmethod
    def types(paths, **affixes):
        return [
            MapFactory.classify_textures(paths, **affixes)[path][0] for path in paths
        ]

    def test_a_garment_set_with_its_base_colour_stays_one_set(self):
        files = [
            "/x/Hero_Coat_BaseColor.png",
            "/x/Hero_Coat_Normal.png",
            "/x/Hero_Coat_Roughness.png",
            "/x/Hero_Coat_Color.png",
        ]
        self.assertEqual(MapFactory.group_textures_by_set(files), {"Hero_Coat": files})
        self.assertEqual(
            self.types(files), ["Base_Color", "Normal", "Roughness", "Base_Color"]
        )
        self.assertEqual(
            {base for _type, base in MapFactory.classify_textures(files).values()},
            {"Hero_Coat"},
        )

    def test_a_set_named_for_emission_keeps_its_base_colour(self):
        """Emissive's compound spellings (``Emission_Color``, 2026-10-10) misread
        a set named ``<x>_Emission`` the same way: v0.13.0 read
        ``Truck_Emission_Color`` as the Base_Color of set ``Truck_Emission``."""
        files = [
            "/x/Truck_Emission_Color.png",
            "/x/Truck_Emission_Normal.png",
            "/x/Truck_Emission_Roughness.png",
        ]
        self.assertEqual(
            MapFactory.group_textures_by_set(files), {"Truck_Emission": files}
        )
        self.assertEqual(self.types(files), ["Base_Color", "Normal", "Roughness"])

    def test_an_emission_colour_beside_its_base_colour_stays_emissive(self):
        files = ["/x/rock_BaseColor.png", "/x/rock_Emission_Color.png"]
        self.assertEqual(MapFactory.group_textures_by_set(files), {"rock": files})
        self.assertEqual(self.types(files), ["Base_Color", "Emissive"])

    def test_a_set_of_only_lobe_named_maps_reads_as_base_maps(self):
        """A set of lobe maps with no base map is not a material."""
        files = [
            "/x/Hero_Coat_Normal.png",
            "/x/Hero_Coat_Roughness.png",
            "/x/Hero_Coat_Color.png",
        ]
        self.assertEqual(MapFactory.group_textures_by_set(files), {"Hero_Coat": files})
        self.assertEqual(self.types(files), ["Normal", "Roughness", "Base_Color"])

    def test_an_openpbr_set_keeps_its_lobes(self):
        files = [
            "/x/rock_BaseColor.png",
            "/x/rock_Coat_Roughness.png",
            "/x/rock_Coat_Normal.png",
            "/x/rock_Sheen_Color.png",
        ]
        self.assertEqual(MapFactory.group_textures_by_set(files), {"rock": files})
        self.assertEqual(
            self.types(files),
            ["Base_Color", "Clearcoat_Roughness", "Clearcoat_Normal", "Sheen_Color"],
        )

    def test_both_sets_present_the_lobe_named_set_keeps_its_maps(self):
        """``Hero`` and ``Hero_Coat`` both exist: the garment keeps its roughness."""
        hero = ["/x/Hero_BaseColor.png", "/x/Hero_Normal.png"]
        coat = ["/x/Hero_Coat_BaseColor.png", "/x/Hero_Coat_Roughness.png"]
        self.assertEqual(
            MapFactory.group_textures_by_set(hero + coat),
            {"Hero": hero, "Hero_Coat": coat},
        )
        self.assertEqual(
            MapFactory.classify_textures(hero + coat)["/x/Hero_Coat_Roughness.png"],
            ("Roughness", "Hero_Coat"),
        )

    def test_a_transmission_named_set(self):
        files = ["/x/Truck_Transmission_Color.png", "/x/Truck_Transmission_Normal.png"]
        self.assertEqual(
            MapFactory.group_textures_by_set(files), {"Truck_Transmission": files}
        )
        self.assertEqual(self.types(files), ["Base_Color", "Normal"])

    def test_the_shortest_lobe_prefix_that_leaves_a_base_map(self):
        """``Clear`` + ``Coat_Roughness`` is still a lobe; ``Clear_Coat`` +
        ``Roughness`` is the base reading."""
        files = ["/x/Hero_Clear_Coat_Roughness.png"]
        self.assertEqual(
            MapFactory.classify_textures(files),
            {files[0]: ("Roughness", "Hero_Clear_Coat")},
        )

    def test_the_lobe_word_keeps_its_spelling(self):
        files = ["/x/hero_coat_basecolor.png", "/x/hero_coat_roughness.png"]
        self.assertEqual(MapFactory.group_textures_by_set(files), {"hero_coat": files})

    def test_udim_tiles_keep_their_own_keys(self):
        files = [
            "/x/Hero_Coat_Roughness.1001.png",
            "/x/Hero_Coat_Roughness.1002.png",
            "/x/Hero_Coat_Normal.1001.png",
            "/x/Hero_Coat_Normal.1002.png",
        ]
        self.assertEqual(
            MapFactory.group_textures_by_set(files),
            {
                "Hero_Coat.1001": [files[0], files[2]],
                "Hero_Coat.1002": [files[1], files[3]],
            },
        )
        self.assertEqual(
            self.types(files), ["Roughness", "Roughness", "Normal", "Normal"]
        )

    def test_a_tiled_base_map_anchors_every_tile_of_an_openpbr_set(self):
        files = ["/x/rock_BaseColor.1001.png", "/x/rock_Coat_Roughness.1002.png"]
        self.assertEqual(
            sorted(MapFactory.group_textures_by_set(files)), ["rock.1001", "rock.1002"]
        )
        self.assertEqual(self.types(files), ["Base_Color", "Clearcoat_Roughness"])

    def test_a_configured_affix_is_stripped_before_the_sets_are_compared(self):
        garment = ["/x/Mat_Hero_Coat_BaseColor.png", "/x/Hero_Coat_Roughness.png"]
        self.assertEqual(
            MapFactory.group_textures_by_set(garment, prefix="Mat_"),
            {"Hero_Coat": garment},
        )
        self.assertEqual(self.types(garment, prefix="Mat_")[1], "Roughness")

        openpbr = ["/x/Mat_rock_BaseColor.png", "/x/rock_Coat_Roughness.png"]
        self.assertEqual(
            MapFactory.group_textures_by_set(openpbr, prefix="Mat_"),
            {"rock": openpbr},
        )
        self.assertEqual(self.types(openpbr, prefix="Mat_")[1], "Clearcoat_Roughness")

        suffixed = ["/x/Hero_Coat_v2_BaseColor.png", "/x/Hero_Coat_v2_Roughness.png"]
        self.assertEqual(
            MapFactory.group_textures_by_set(suffixed, suffix="_v2"),
            {"Hero_Coat": suffixed},
        )

    def test_one_file_alone_keeps_its_per_file_reading_unless_ambiguous(self):
        """Per-file APIs keep the lobe reading; the batch reads a lone lobe-
        named map as the base map its set name spells."""
        path = "/x/Hero_Coat_Roughness.png"
        self.assertEqual(MapFactory.resolve_map_type(path), "Clearcoat_Roughness")
        self.assertEqual(MapFactory.get_base_texture_name(path), "Hero")
        self.assertEqual(
            MapFactory.classify_textures([path]), {path: ("Roughness", "Hero_Coat")}
        )
        # A lobe map whose suffix splits no further is never ambiguous.
        for path in ("/x/rock_Transmission.png", "/x/rock_CoatRoughness.png"):
            self.assertEqual(
                MapFactory.classify_textures([path])[path],
                (MapFactory.resolve_map_type(path), "rock"),
            )

    def test_resolve_map_types_is_the_batch_reading(self):
        files = ["/x/Hero_Coat_BaseColor.png", "/x/Hero_Coat_Roughness.png"]
        self.assertEqual(
            MapFactory.resolve_map_types(files),
            {files[0]: "Base_Color", files[1]: "Roughness"},
        )

    def test_sort_and_filter_read_the_batch(self):
        files = ["/x/Hero_Coat_BaseColor.png", "/x/Hero_Coat_Roughness.png"]
        self.assertEqual(
            MapFactory.sort_images_by_type(files),
            {"Base_Color": [files[0]], "Roughness": [files[1]]},
        )
        self.assertEqual(
            MapFactory.filter_images_by_type(files, "Roughness"), [files[1]]
        )

    def test_the_dominant_set_of_a_garment(self):
        files = [
            "/t/Hero_Coat_Normal.png",
            "/t/Hero_Coat_Roughness.png",
            "/t/Hero_Coat_Color.png",
        ]
        self.assertEqual(
            MapFactory.dominant_texture_set(files),
            ("Hero_Coat", os.path.normpath("/t")),
        )


class FilterRedundantMapsTest(BaseTestCase):
    def first_precedence_rule(self):
        """Return the first ``(dominant, redundants)`` pair that has redundants.

        The precedence table is derived from ``MapType.replaces`` over
        ``MapRegistry._maps`` -- a hard-coded class attribute, with no optional
        dependency or environment behind it. An empty table is therefore a
        regression, never a valid environment. Assert instead of skipping: a
        skip counts as a pass, so an emptied registry would read green.

        Returns:
            tuple: ``(dominant_map_name, [redundant_map_name, ...])``.
        """
        rules = MapFactory.get_precedence_rules()
        self.assertTrue(
            rules,
            "Precedence-rule registry is empty; MapRegistry._maps carries the "
            "'replaces' relationships as source, so this is a regression",
        )
        dominant, redundants = next(
            ((d, r) for d, r in rules.items() if r), (None, None)
        )
        self.assertIsNotNone(
            dominant,
            "No precedence rule declares any redundants; every 'replaces' list "
            "in MapRegistry._maps is empty, so this is a regression",
        )
        return dominant, redundants

    def test_empty_dict_no_op(self):
        d = {}
        MapFactory.filter_redundant_maps(d)
        self.assertEqual(d, {})

    def test_no_redundancy_preserved(self):
        d = {
            "Base_Color": ["/x/a_BaseColor.png"],
            "Normal": ["/x/a_Normal.png"],
        }
        original = {k: list(v) for k, v in d.items()}
        MapFactory.filter_redundant_maps(d)
        self.assertEqual(d, original)

    def test_in_place_mutation_with_report(self):
        """Mutates the dict in place; the return value is a decision report."""
        d = {"Base_Color": ["/x/a.png"]}
        ret = MapFactory.filter_redundant_maps(d)
        self.assertEqual(ret, {"dropped": {}, "extracted": {}})

    def test_dominant_removes_redundant(self):
        """Verify a precedence rule actually removes a redundant entry.

        Uses live precedence rules so this stays correct as the registry
        evolves.
        """
        # Find a rule where dominant has a non-empty redundant list
        dominant, redundants = self.first_precedence_rule()
        redundant = redundants[0]
        d = {
            dominant: ["/x/dominant.png"],
            redundant: ["/x/redundant.png"],
        }
        MapFactory.filter_redundant_maps(d)
        self.assertIn(dominant, d)
        self.assertNotIn(redundant, d, f"{redundant} should have been removed")

    def test_redundant_kept_when_dominant_empty(self):
        dominant, redundants = self.first_precedence_rule()
        redundant = redundants[0]
        d = {
            dominant: [],  # empty -> not actually present
            redundant: ["/x/redundant.png"],
        }
        MapFactory.filter_redundant_maps(d)
        self.assertIn(redundant, d, "Redundant kept when dominant has no files")

    # --- Workflow-aware redundancy (packed vs. separate maps) ---
    #
    # Regression: the "PBR Metallic/Roughness" preset (mask_map=False) left the
    # packed MSAO connected and dropped the separate Metallic/Roughness/AO maps,
    # because the packed map unconditionally "replaced" its loose components.

    def test_unpacked_preset_drops_packed_keeps_separate(self):
        """mask_map=False with separates present -> MSAO dropped, separates kept."""
        d = {
            "MSAO": ["/x/asset_MSAO.png"],
            "Metallic": ["/x/asset_Metallic.png"],
            "Roughness": ["/x/asset_Roughness.png"],
            "Ambient_Occlusion": ["/x/asset_AO.png"],
        }
        MapFactory.filter_redundant_maps(d, config={"mask_map": False})
        self.assertNotIn(
            "MSAO", d, "Redundant MSAO should be dropped for an unpacked preset"
        )
        self.assertIn("Metallic", d)
        self.assertIn("Roughness", d)
        self.assertIn("Ambient_Occlusion", d)

    def test_packed_preset_keeps_packed_drops_separate(self):
        """mask_map=True -> MSAO supersedes the separate components."""
        d = {
            "MSAO": ["/x/asset_MSAO.png"],
            "Metallic": ["/x/asset_Metallic.png"],
            "Roughness": ["/x/asset_Roughness.png"],
            "Ambient_Occlusion": ["/x/asset_AO.png"],
        }
        MapFactory.filter_redundant_maps(d, config={"mask_map": True})
        self.assertIn("MSAO", d)
        self.assertNotIn("Metallic", d)
        self.assertNotIn("Roughness", d)
        self.assertNotIn("Ambient_Occlusion", d)

    def test_unpacked_preset_keeps_unreadable_lone_packed(self):
        """mask_map=False, only MSAO, and it cannot be read -> keep it.

        A lone packed map is unpacked for an unpacked preset (see
        ``test_a_lone_packed_map_is_unpacked_for_an_unpacked_preset``), but only
        when its channels can actually be recovered. This path is the lossless
        fallback: the entry is not a readable file, so extraction returns
        nothing and dropping the packed map would lose every channel it holds.
        """
        d = {"MSAO": ["/x/asset_MSAO.png"]}
        MapFactory.filter_redundant_maps(d, config={"mask_map": False})
        self.assertIn(
            "MSAO", d, "Packed map kept when its channels cannot be recovered"
        )

    def test_force_packed_overrides_unpacked_preset(self):
        """force_packed_maps=True keeps the packed map even when its flag is off."""
        d = {
            "MSAO": ["/x/asset_MSAO.png"],
            "Metallic": ["/x/asset_Metallic.png"],
        }
        MapFactory.filter_redundant_maps(
            d, config={"mask_map": False, "force_packed_maps": True}
        )
        self.assertIn("MSAO", d)
        self.assertNotIn("Metallic", d)

    def test_no_config_preserves_legacy_packed_wins(self):
        """Omitting config keeps the original packed-wins behavior."""
        d = {
            "MSAO": ["/x/asset_MSAO.png"],
            "Metallic": ["/x/asset_Metallic.png"],
        }
        MapFactory.filter_redundant_maps(d)
        self.assertIn("MSAO", d)
        self.assertNotIn("Metallic", d)

    # --- Albedo_Transparency / Metallic_Smoothness precedence ---
    #
    # Regression: neither declared what it replaces, so packing opacity into the
    # albedo (or smoothness into the metallic) left the separate Opacity /
    # Roughness maps in the set — both then wired into the same material slot,
    # and the loose map won.

    def test_albedo_transparency_supersedes_base_color_and_opacity(self):
        """albedo_transparency=True -> the packed albedo is the only source."""
        d = {
            "Albedo_Transparency": ["/x/asset_Albedo_Transparency.png"],
            "Base_Color": ["/x/asset_Base_color.png"],
            "Opacity": ["/x/asset_Opacity.png"],
        }
        MapFactory.filter_redundant_maps(d, config={"albedo_transparency": True})
        self.assertIn("Albedo_Transparency", d)
        self.assertNotIn("Base_Color", d)
        self.assertNotIn("Opacity", d)

    def test_unpacked_preset_drops_albedo_transparency(self):
        """albedo_transparency=False with separates present -> packed dropped."""
        d = {
            "Albedo_Transparency": ["/x/asset_Albedo_Transparency.png"],
            "Base_Color": ["/x/asset_Base_color.png"],
            "Opacity": ["/x/asset_Opacity.png"],
        }
        MapFactory.filter_redundant_maps(d, config={"albedo_transparency": False})
        self.assertNotIn("Albedo_Transparency", d)
        self.assertIn("Base_Color", d)
        self.assertIn("Opacity", d)

    def test_metallic_smoothness_supersedes_its_components(self):
        """metallic_smoothness=True -> the packed map supersedes the separates."""
        d = {
            "Metallic_Smoothness": ["/x/asset_MetallicSmoothness.png"],
            "Metallic": ["/x/asset_Metallic.png"],
            "Roughness": ["/x/asset_Roughness.png"],
        }
        MapFactory.filter_redundant_maps(d, config={"metallic_smoothness": True})
        self.assertIn("Metallic_Smoothness", d)
        self.assertNotIn("Metallic", d)
        self.assertNotIn("Roughness", d)


class CoverageAwareRedundancyTest(BaseTestCase):
    """Dropping a packed map must not lose channels no loose map covers.

    Regression class (flagged live): an unpacked preset meeting an MSAO with no
    separate AO dropped the MSAO — and its AO channel with it. The filter now
    extracts exactly the uncovered channels (via the conversion registry) before
    dropping the packed map, and reports every decision.
    """

    def setUp(self):
        super().setUp()
        import tempfile

        self.tmp = tempfile.mkdtemp(prefix="cov_")

    def tearDown(self):
        import shutil

        shutil.rmtree(self.tmp, ignore_errors=True)
        super().tearDown()

    def _msao(self, name="asset_MSAO.png", ao=200):
        """Write an RGBA MSAO: R=Metallic 30, G=AO `ao`, B=Detail 0, A=Smooth 90."""
        import os
        from PIL import Image

        path = os.path.join(self.tmp, name)
        Image.merge(
            "RGBA",
            [Image.new("L", (8, 8), v) for v in (30, ao, 0, 90)],
        ).save(path)
        return path

    def _loose(self, name, value=128):
        import os
        from PIL import Image

        path = os.path.join(self.tmp, name)
        Image.new("L", (8, 8), value).save(path)
        return path

    def test_uncovered_channel_is_extracted_before_drop(self):
        """MSAO + Metallic + Roughness, no AO: AO is extracted, MSAO dropped."""
        import os
        from PIL import Image

        d = {
            "MSAO": [self._msao()],
            "Metallic": [self._loose("asset_Metallic.png")],
            "Roughness": [self._loose("asset_Roughness.png")],
        }
        report = MapFactory.filter_redundant_maps(d, config={"mask_map": False})

        self.assertNotIn("MSAO", d, "packed map should drop once channels are safe")
        self.assertIn("Ambient_Occlusion", d, "uncovered AO channel not extracted")
        ao_path = d["Ambient_Occlusion"][0]
        self.assertTrue(os.path.isfile(ao_path), "extracted AO not on disk")
        # The extracted file carries the packed G channel's data.
        self.assertEqual(Image.open(ao_path).convert("L").getpixel((4, 4)), 200)
        self.assertIn("Ambient_Occlusion", report["extracted"])
        self.assertIn("MSAO", report["dropped"])

    def test_covered_by_conversion_equivalent_needs_no_extraction(self):
        """A loose Roughness covers MSAO's Smoothness channel (derivable)."""
        d = {
            "MSAO": [self._msao()],
            "Metallic": [self._loose("asset_Metallic.png")],
            "Roughness": [self._loose("asset_Roughness.png")],
            "Ambient_Occlusion": [self._loose("asset_AO.png")],
        }
        report = MapFactory.filter_redundant_maps(d, config={"mask_map": False})

        self.assertNotIn("MSAO", d)
        self.assertEqual(
            report["extracted"], {}, "fully covered map must not extract anything"
        )

    def test_optional_filler_channel_never_demands_extraction(self):
        """MSAO's Detail channel is filler — no Detail_Mask is synthesized."""
        d = {
            "MSAO": [self._msao()],
            "Metallic": [self._loose("asset_Metallic.png")],
            "Roughness": [self._loose("asset_Roughness.png")],
            "Ambient_Occlusion": [self._loose("asset_AO.png")],
        }
        MapFactory.filter_redundant_maps(d, config={"mask_map": False})
        self.assertNotIn("Detail_Mask", d)

    def test_a_lone_packed_map_is_unpacked_for_an_unpacked_preset(self):
        """MSAO alone + mask_map=False -> every channel extracted, MSAO dropped.

        A preset has to mean the same thing whatever the material happened to
        start with. It already did once ANY loose component was present -- the
        uncovered channels were extracted and the packing retired -- and a set
        carrying only the packing was the one case that quietly kept it, so the
        same material under the same preset came out packed or unpacked
        depending on whether a stray loose map happened to sit beside it.
        """
        import os

        d = {"MSAO": [self._msao()]}
        report = MapFactory.filter_redundant_maps(d, config={"mask_map": False})

        self.assertNotIn(
            "MSAO", d, "a lone packing must not survive an unpacked preset"
        )
        for map_type in ("Metallic", "Ambient_Occlusion", "Smoothness"):
            self.assertIn(map_type, d, f"{map_type} was not extracted from the MSAO")
            self.assertTrue(
                os.path.isfile(d[map_type][0]), f"extracted {map_type} not on disk"
            )
            self.assertIn(map_type, report["extracted"])
        self.assertIn("MSAO", report["dropped"])

    def test_a_packing_that_carries_nothing_checkable_is_kept(self):
        """All-optional channels + nothing loose -> keep it, don't vanish it.

        The unpacked branch drops the packing once its channels are accounted
        for, and a packing whose ``carried_types()`` is empty accounts for
        nothing — so without a guard it would be dropped with nothing put in
        its place. ``MapType.__post_init__`` blocks the no-``channels`` shape,
        which leaves this one: every channel marked optional.
        """
        from pythontk.core_utils.engines.textures.map_registry import (
            MapRegistry,
            MapType,
        )

        saved = dict(MapRegistry._maps)
        try:
            MapRegistry().register(
                MapType(
                    name="Filler_Pack",
                    aliases=["FillerPack"],
                    is_packed=True,
                    replaces=["Detail_Mask"],
                    config_key="filler_pack",
                    channels={"r": "Detail_Mask?", "g": "Detail_Mask?"},
                )
            )
            self.assertEqual(
                MapRegistry().get("Filler_Pack").carried_types(),
                [],
                "fixture is wrong: this type must carry nothing non-optional",
            )

            d = {"Filler_Pack": [self._loose("asset_FillerPack.png")]}
            MapFactory.filter_redundant_maps(d, config={"filler_pack": False})
            self.assertIn("Filler_Pack", d, "a packing was dropped for nothing")
        finally:
            MapRegistry._maps.clear()
            MapRegistry._maps.update(saved)
            MapRegistry._invalidate_caches()

    def test_a_lone_packed_map_survives_a_packed_preset(self):
        """mask_map=True -> the packing is the requested output; nothing unpacks."""
        d = {"MSAO": [self._msao()]}
        report = MapFactory.filter_redundant_maps(d, config={"mask_map": True})

        self.assertIn("MSAO", d)
        self.assertEqual(report["extracted"], {})

    def test_a_lone_packed_map_is_kept_when_extraction_is_disabled(self):
        """extract_missing=False -> the lossless direction, even for a real file."""
        d = {"MSAO": [self._msao()]}
        MapFactory.filter_redundant_maps(
            d, config={"mask_map": False}, extract_missing=False
        )
        self.assertIn("MSAO", d)

    def test_extraction_disabled_keeps_packed_over_losing_data(self):
        """extract_missing=False with an uncovered channel: packed map stays."""
        d = {
            "MSAO": [self._msao()],
            "Metallic": [self._loose("asset_Metallic.png")],
            "Roughness": [self._loose("asset_Roughness.png")],
        }
        report = MapFactory.filter_redundant_maps(
            d, config={"mask_map": False}, extract_missing=False
        )

        self.assertIn("MSAO", d, "dropping the packed map would lose its AO")
        self.assertNotIn("Metallic", d, "packed won — its components retire")
        self.assertIn("MSAO", str(report["dropped"].get("Metallic", "")))

    def test_dry_run_reports_extraction_without_writing(self):
        """dry_run plans the same outcome but writes nothing to disk."""
        import os

        d = {
            "MSAO": [self._msao()],
            "Metallic": [self._loose("asset_Metallic.png")],
            "Roughness": [self._loose("asset_Roughness.png")],
        }
        report = MapFactory.filter_redundant_maps(
            d, config={"mask_map": False, "dry_run": True}
        )

        self.assertNotIn("MSAO", d)
        self.assertIn("Ambient_Occlusion", report["extracted"])
        self.assertFalse(
            os.path.isfile(report["extracted"]["Ambient_Occlusion"]),
            "dry run must not write the extracted file",
        )

    def test_albedo_transparency_opacity_extracted_when_uncovered(self):
        """AT beside a loose Base_Color but no loose Opacity: opacity recovered.

        (A *lone* AT with no loose components stays — sole source of its
        channels; this pins the conflict shape.)
        """
        import os
        from PIL import Image

        at = os.path.join(self.tmp, "asset_Albedo_Transparency.png")
        Image.merge(
            "RGBA",
            [Image.new("L", (8, 8), v) for v in (180, 90, 40, 77)],
        ).save(at)

        d = {
            "Albedo_Transparency": [at],
            "Base_Color": [self._loose("asset_Base_color.png")],
        }
        report = MapFactory.filter_redundant_maps(
            d, config={"albedo_transparency": False}
        )

        self.assertNotIn("Albedo_Transparency", d)
        self.assertIn("Base_Color", d)
        self.assertIn("Opacity", d)
        opacity = Image.open(d["Opacity"][0]).convert("L")
        self.assertEqual(opacity.getpixel((4, 4)), 77, "opacity != packed alpha")
        self.assertEqual(list(report["extracted"]), ["Opacity"])

    def test_extraction_reuses_existing_file_instead_of_overwriting(self):
        """A real loose map on disk under the canonical name must survive.

        The set didn't list it, but extraction writes to exactly that name —
        overwriting user data with extracted channel data would make the
        'lossless' feature destructive.
        """
        from PIL import Image

        msao = self._msao()  # G (AO) channel = 200
        existing_ao = self._loose("asset_Ambient_Occlusion.png", value=55)

        d = {
            "MSAO": [msao],
            "Metallic": [self._loose("asset_Metallic.png")],
            "Roughness": [self._loose("asset_Roughness.png")],
        }
        report = MapFactory.filter_redundant_maps(d, config={"mask_map": False})

        self.assertNotIn("MSAO", d)
        self.assertEqual(d["Ambient_Occlusion"], [existing_ao])
        self.assertEqual(
            Image.open(existing_ao).convert("L").getpixel((4, 4)),
            55,
            "existing loose AO was overwritten with extracted channel data",
        )
        self.assertEqual(report["extracted"]["Ambient_Occlusion"], existing_ao)

    def test_single_path_values_supported(self):
        """mat_converter passes {type: path} (not lists) — both shapes work."""
        d = {
            "MSAO": self._msao(),
            "Metallic": self._loose("asset_Metallic.png"),
            "Roughness": self._loose("asset_Roughness.png"),
        }
        MapFactory.filter_redundant_maps(d, config={"mask_map": False})
        self.assertNotIn("MSAO", d)
        self.assertIn("Ambient_Occlusion", d)


class PackedVsPackedTest(BaseTestCase):
    """Two PACKED maps carrying the same channels must not both survive.

    Regression (found live): the glTF preset connected BOTH an ORM and an HDRP
    MSAO. Precedence is keyed off `replaces`, and no packing lists another
    packing — so the requested ORM retired the loose Metallic/Roughness/AO
    first, after which the MSAO saw no loose components left and took the
    "sole source of its channels" branch. Both then wired into the same
    metallic / roughness / AO slots, and the FBX-safe connection carried the
    foreign mask map into the GLB as dead payload.
    """

    def _preset(self, workflow, **overrides):
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        cfg = dict(MapRegistry().get_workflow_presets()[workflow])
        cfg.update(overrides)
        return cfg

    def test_gltf_preset_drops_the_hdrp_mask_map(self):
        """The reported bug: glTF wants ORM, so the MSAO is foreign."""
        from pythontk.core_utils.engines.textures.map_registry import WF

        d = {
            "Base_Color": "/x/a_Base_color.png",
            "Normal_OpenGL": "/x/a_Normal_OpenGL.png",
            "ORM": "/x/a_ORM.png",
            "MSAO": "/x/a_MSAO.png",
        }
        report = MapFactory.filter_redundant_maps(d, config=self._preset(WF.GLTF))

        self.assertIn("ORM", d, "glTF's own packing must survive")
        self.assertNotIn("MSAO", d, "the HDRP mask map must not stay wired")
        self.assertIn("MSAO", report["dropped"])
        self.assertIn("ORM", report["dropped"]["MSAO"])
        self.assertEqual(sorted(d), ["Base_Color", "Normal_OpenGL", "ORM"])

    def test_hdrp_preset_drops_the_gltf_orm(self):
        """Symmetric: the gap kept whichever packing the preset did not want."""
        from pythontk.core_utils.engines.textures.map_registry import WF

        d = {"ORM": "/x/a_ORM.png", "MSAO": "/x/a_MSAO.png"}
        MapFactory.filter_redundant_maps(d, config=self._preset(WF.HDRP))

        self.assertEqual(list(d), ["MSAO"])

    def test_explicit_flag_outranks_force_packed_maps(self):
        """`force_packed_maps` must not promote a foreign packing to a peer.

        It means "emit a packed map even with a source channel missing", not
        "keep every packing" — otherwise ticking it re-opens the double-wire.
        """
        from pythontk.core_utils.engines.textures.map_registry import WF

        d = {"ORM": "/x/a_ORM.png", "MSAO": "/x/a_MSAO.png"}
        MapFactory.filter_redundant_maps(
            d, config=self._preset(WF.GLTF, force_packed_maps=True)
        )

        self.assertEqual(list(d), ["ORM"])

    def test_no_config_keeps_exactly_one_packing(self):
        """With no stated target, the broadly-targeted packing wins.

        The compositor calls this with no config; "legacy packed-wins" is about
        packed-vs-LOOSE and never licensed two packings fighting for one slot.
        ORM declares UE/glTF/Godot, MSAO only HDRP.
        """
        d = {"ORM": "/x/a_ORM.png", "MSAO": "/x/a_MSAO.png"}
        MapFactory.filter_redundant_maps(d)

        self.assertEqual(list(d), ["ORM"])

    def test_a_three_way_pile_up_collapses_in_one_pass(self):
        """All three drive metallic / roughness / AO, so only one may survive.

        Pins the descending walk: the MSAO is judged against both survivors
        that outrank it, and the Metallic_Smoothness against the ORM, in a
        single pass. This is the blendertk `resolve_pbr_plan` case at the SSoT
        layer, where the behavior is actually decided.
        """
        d = {
            "ORM": "/x/a_ORM.png",
            "MSAO": "/x/a_MaskMap.png",
            "Metallic_Smoothness": "/x/a_MetallicSmoothness.png",
        }
        report = MapFactory.filter_redundant_maps(d)

        self.assertEqual(list(d), ["ORM"])
        self.assertEqual(sorted(report["dropped"]), ["MSAO", "Metallic_Smoothness"])
        self.assertEqual(
            report["extracted"], {}, "every channel is derivable from the ORM"
        )

    def test_non_overlapping_packings_both_survive(self):
        """Albedo_Transparency shares no channel with ORM — it is not a rival."""
        from pythontk.core_utils.engines.textures.map_registry import WF

        d = {
            "Albedo_Transparency": "/x/a_Albedo_Transparency.png",
            "ORM": "/x/a_ORM.png",
        }
        MapFactory.filter_redundant_maps(d, config=self._preset(WF.GLTF))

        self.assertEqual(sorted(d), ["Albedo_Transparency", "ORM"])

    def test_lone_packed_map_is_untouched(self):
        """No rival packing: the MSAO is still the sole source of its channels."""
        from pythontk.core_utils.engines.textures.map_registry import WF

        d = {"MSAO": "/x/a_MSAO.png"}
        MapFactory.filter_redundant_maps(d, config=self._preset(WF.GLTF))

        self.assertEqual(list(d), ["MSAO"])

    def test_loose_maps_still_retire_behind_the_surviving_packing(self):
        """The packed-vs-loose pass must still run on what the pre-pass leaves."""
        from pythontk.core_utils.engines.textures.map_registry import WF

        d = {
            "ORM": "/x/a_ORM.png",
            "MSAO": "/x/a_MSAO.png",
            "Metallic": "/x/a_Metallic.png",
            "Roughness": "/x/a_Roughness.png",
            "Ambient_Occlusion": "/x/a_AO.png",
        }
        MapFactory.filter_redundant_maps(d, config=self._preset(WF.GLTF))

        self.assertEqual(list(d), ["ORM"])


class PackedVsPackedExtractionTest(BaseTestCase):
    """A losing packing may carry a channel the winner does not — never lose it."""

    def setUp(self):
        super().setUp()
        import pythontk as ptk

        self._artifacts = ptk.TempArtifacts("packed_conflict", policy="scoped")
        self.tmp = self._artifacts.dir_path()

    def tearDown(self):
        self._artifacts.cleanup()
        super().tearDown()

    def _msao(self, name="asset_MSAO.png", ao=200):
        """RGBA MSAO: R=Metallic 30, G=AO `ao`, B=Detail 0, A=Smoothness 90."""
        from PIL import Image

        path = os.path.join(self.tmp, name)
        Image.merge("RGBA", [Image.new("L", (8, 8), v) for v in (30, ao, 0, 90)]).save(
            path
        )
        return path

    def _metallic_smoothness(self, name="asset_MetallicSmoothness.png"):
        from PIL import Image

        path = os.path.join(self.tmp, name)
        Image.merge(
            "RGBA", [Image.new("L", (8, 8), v) for v in (60, 60, 60, 150)]
        ).save(path)
        return path

    def test_uncovered_channel_is_extracted_before_the_loser_drops(self):
        """URP wants Metallic_Smoothness, which carries no AO — extract MSAO's."""
        from PIL import Image
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry, WF

        d = {
            "MSAO": self._msao(),
            "Metallic_Smoothness": self._metallic_smoothness(),
        }
        report = MapFactory.filter_redundant_maps(
            d, config=dict(MapRegistry().get_workflow_presets()[WF.URP])
        )

        self.assertNotIn("MSAO", d, "the foreign packing should retire")
        self.assertIn("Metallic_Smoothness", d)
        self.assertIn("Ambient_Occlusion", d, "AO channel lost with the MSAO")
        self.assertEqual(
            list(report["extracted"]),
            ["Ambient_Occlusion"],
            "only the channel the winner cannot supply should be written",
        )
        self.assertEqual(
            Image.open(d["Ambient_Occlusion"]).convert("L").getpixel((4, 4)), 200
        )

    def test_a_surviving_loose_map_is_not_re_extracted_from_the_loser(self):
        """A channel the inventory already carries loose must not be rewritten.

        The winner (Metallic_Smoothness) carries no AO, but the caller listed
        their own AO map. Extracting the loser's AO channel anyway swaps that
        inventory entry for a derived file — so the material gets channel data
        in place of the authored map, plus a redundant write. The on-disk
        `output_path_for` guard does not catch it: the caller's file need not
        sit under the canonical name (measured — it produced
        `asset_Ambient_Occlusion.png` beside an `asset_Mixed_AO.png`).
        """
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry, WF

        loose_ao = os.path.join(self.tmp, "asset_Mixed_AO.png")
        from PIL import Image

        Image.new("L", (8, 8), 55).save(loose_ao)

        d = {
            "MSAO": self._msao(),
            "Metallic_Smoothness": self._metallic_smoothness(),
            "Ambient_Occlusion": loose_ao,
        }
        report = MapFactory.filter_redundant_maps(
            d, config=dict(MapRegistry().get_workflow_presets()[WF.URP])
        )

        self.assertNotIn("MSAO", d)
        self.assertEqual(report["extracted"], {}, "nothing needed extracting")
        self.assertEqual(
            d["Ambient_Occlusion"], loose_ao, "the caller's own AO was replaced"
        )
        self.assertNotIn(
            "asset_Ambient_Occlusion.png",
            os.listdir(self.tmp),
            "a redundant AO was extracted beside the caller's own",
        )

    def test_extraction_unavailable_keeps_both_rather_than_losing_a_channel(self):
        """Lossless direction: keep the rival rather than drop its only AO."""
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry, WF

        d = {
            "MSAO": self._msao(),
            "Metallic_Smoothness": self._metallic_smoothness(),
        }
        MapFactory.filter_redundant_maps(
            d,
            config=dict(MapRegistry().get_workflow_presets()[WF.URP]),
            extract_missing=False,
        )

        self.assertIn("MSAO", d, "dropping it would lose the AO channel")
        self.assertIn("Metallic_Smoothness", d)


class PackedPrecedenceTest(BaseTestCase):
    """`MapRegistry.packed_precedence` — the deterministic packed-map ranking."""

    def setUp(self):
        super().setUp()
        from pythontk.core_utils.engines.textures.map_registry import MapRegistry

        self.registry = MapRegistry()

    def _rank(self, config, *names):
        order = self.registry.packed_precedence(config)
        return [n for n in order if n in names]

    def test_requested_packing_outranks_every_other(self):
        from pythontk.core_utils.engines.textures.map_registry import WF

        preset = self.registry.get_workflow_presets()[WF.GLTF]
        self.assertEqual(self._rank(preset, "ORM", "MSAO", "MRAO")[0], "ORM")

    def test_a_named_request_outranks_both_force_and_breadth(self):
        """MSAO is asked for by name; ORM only by force — and ORM is broader.

        If the force escape hatch conferred the same level as a named flag,
        the breadth tiebreak would put the ORM first and the mask map would
        lose under a preset that explicitly asked for it.
        """
        order = self._rank(
            {"mask_map": True, "orm_map": False, "force_packed_maps": True},
            "ORM",
            "MSAO",
        )
        self.assertEqual(order, ["MSAO", "ORM"])

    def test_breadth_breaks_ties_when_nothing_is_requested(self):
        """ORM targets UE/glTF/Godot; MSAO only HDRP; MRAO declares none."""
        self.assertEqual(
            self._rank(None, "ORM", "MSAO", "MRAO"), ["ORM", "MSAO", "MRAO"]
        )

    def test_every_packed_type_is_listed_exactly_once(self):
        order = self.registry.packed_precedence(None)
        packed = [
            n for n in self.registry.get_map_types() if self.registry.get(n).is_packed
        ]
        self.assertEqual(sorted(order), sorted(packed))
        self.assertEqual(len(order), len(set(order)), "duplicate entries")

    def test_loose_types_are_never_listed(self):
        order = self.registry.packed_precedence(None)
        self.assertNotIn("Metallic", order)
        self.assertNotIn("Base_Color", order)


class ResolveNormalMapsTest(BaseTestCase):
    """One normal map per inventory, optionally in a requested convention.

    `Normal`, `Normal_OpenGL` and `Normal_DirectX` have no `replaces` relation,
    so `filter_redundant_maps` never collapses them — yet all three drive the
    same shader input, and a set carrying two wired it twice.
    """

    def setUp(self):
        super().setUp()
        import pythontk as ptk

        self._artifacts = ptk.TempArtifacts("resolve_normals", policy="scoped")
        self.tmp = self._artifacts.dir_path()

    def tearDown(self):
        self._artifacts.cleanup()
        super().tearDown()

    def _normal(self, name, color=(120, 60, 240)):
        from PIL import Image

        path = os.path.join(self.tmp, name)
        Image.new("RGB", (8, 8), color).save(path)
        return path

    def test_explicit_tag_supersedes_the_ambiguous_map(self):
        inv = {"Normal": "/x/a.png", "Normal_OpenGL": "/x/b.png"}
        report = MapFactory.resolve_normal_maps(inv)
        self.assertEqual(list(inv), ["Normal_OpenGL"])
        self.assertIn("Normal", report["dropped"])

    def test_all_losing_types_are_dropped(self):
        inv = {
            "Normal": "/x/a.png",
            "Normal_OpenGL": "/x/b.png",
            "Normal_DirectX": "/x/c.png",
            "Roughness": "/x/r.png",
        }
        MapFactory.resolve_normal_maps(inv)
        self.assertEqual(sorted(inv), ["Normal_OpenGL", "Roughness"])

    def test_no_target_format_leaves_the_survivor_untouched(self):
        """Blender's path: the graph flips green, nothing is written."""
        inv = {"Normal_DirectX": "/x/c.png"}
        report = MapFactory.resolve_normal_maps(inv)
        self.assertEqual(inv, {"Normal_DirectX": "/x/c.png"})
        self.assertEqual(report["converted"], {})

    def test_target_format_converts_the_opposite_tag(self):
        """Maya's path: the file has to be right, so it is rewritten."""
        from PIL import Image

        src = self._normal("conv_Normal_DirectX.png")
        inv = {"Normal_DirectX": src}
        report = MapFactory.resolve_normal_maps(inv, target_format="OpenGL")

        self.assertEqual(list(inv), ["Normal_OpenGL"])
        out = inv["Normal_OpenGL"]
        self.assertTrue(os.path.isfile(out), out)
        self.assertEqual(report["converted"]["Normal_OpenGL"], out)
        # The source type must ALSO be reported dropped, or a caller mapping the
        # report onto real paths keeps the original file and double-wires.
        self.assertIn("Normal_DirectX", report["dropped"])
        self.assertEqual(
            Image.open(out).convert("RGB").getpixel((4, 4))[1],
            255 - Image.open(src).convert("RGB").getpixel((4, 4))[1],
        )

    def test_matching_target_format_is_a_no_op(self):
        inv = {"Normal_OpenGL": "/x/b.png"}
        report = MapFactory.resolve_normal_maps(inv, target_format="OpenGL")
        self.assertEqual(inv, {"Normal_OpenGL": "/x/b.png"})
        self.assertEqual(report["converted"], {})

    def test_ambiguous_map_is_never_converted(self):
        """Its convention is unknown — flipping could invert a correct map."""
        inv = {"Normal": "/x/a.png"}
        report = MapFactory.resolve_normal_maps(inv, target_format="DirectX")
        self.assertEqual(inv, {"Normal": "/x/a.png"})
        self.assertEqual(report["converted"], {})

    def test_convert_false_keeps_the_mismatched_map(self):
        inv = {"Normal_DirectX": "/x/c.png"}
        MapFactory.resolve_normal_maps(inv, target_format="OpenGL", convert=False)
        self.assertEqual(inv, {"Normal_DirectX": "/x/c.png"})

    def test_target_format_is_matched_case_insensitively(self):
        """`convert_normal_map_format` takes "opengl"; so must this.

        Building the type by interpolation instead would yield the unregistered
        `Normal_opengl` and put a type nothing in the taxonomy recognizes into
        the caller's inventory.
        """
        src = self._normal("case_Normal_DirectX.png")
        inv = {"Normal_DirectX": src}
        MapFactory.resolve_normal_maps(inv, target_format="opengl")
        self.assertEqual(list(inv), ["Normal_OpenGL"])

    def test_unknown_convention_leaves_the_map_untouched(self):
        inv = {"Normal_DirectX": "/x/c.png"}
        report = MapFactory.resolve_normal_maps(inv, target_format="Vulkan")
        self.assertEqual(inv, {"Normal_DirectX": "/x/c.png"})
        self.assertEqual(report["converted"], {})

    def test_empty_inventory_entry_does_not_raise(self):
        inv = {"Normal_DirectX": []}
        report = MapFactory.resolve_normal_maps(inv, target_format="OpenGL")
        self.assertEqual(report["converted"], {})

    def test_no_normals_is_a_no_op(self):
        inv = {"Base_Color": "/x/bc.png"}
        report = MapFactory.resolve_normal_maps(inv, target_format="OpenGL")
        self.assertEqual(inv, {"Base_Color": "/x/bc.png"})
        self.assertEqual(report, {"dropped": {}, "converted": {}})

    def test_list_valued_inventories_keep_their_shape(self):
        src = self._normal("shape_Normal_DirectX.png")
        inv = {"Normal_DirectX": [src]}
        MapFactory.resolve_normal_maps(inv, target_format="OpenGL")
        self.assertIsInstance(inv["Normal_OpenGL"], list)


class UdimGroupingTest(BaseTestCase):
    """A UDIM set is one complete texture set PER TILE.

    Each tile is an independent image, so it is its own processable set — but
    the tiles of one material must not fragment by map type the way they did
    when the tile token hid the suffix (``rock_Normal.1001`` grouped alone,
    keyed by its own full stem).
    """

    FILES = [
        "/x/rock_BaseColor.1001.png",
        "/x/rock_Normal.1001.png",
        "/x/rock_Roughness.1001.png",
        "/x/rock_BaseColor.1002.png",
        "/x/rock_Normal.1002.png",
        "/x/rock_Roughness.1002.png",
    ]

    def test_tiles_group_into_one_set_each(self):
        sets = MapFactory.group_textures_by_set(self.FILES)
        self.assertEqual(sorted(sets), ["rock.1001", "rock.1002"], f"got {list(sets)}")
        for key, files in sets.items():
            self.assertEqual(len(files), 3, f"{key}: {files}")

    def test_base_name_drops_the_tile_token(self):
        """The material name is the material's, not the tile's."""
        for name in ("/x/rock_Normal.1001.png", "/x/rock_Normal.1002.png"):
            self.assertEqual(MapFactory.get_base_texture_name(name), "rock")

    def test_get_tile_token_reads_the_token_back(self):
        self.assertEqual(MapFactory.get_tile_token("/x/rock_Normal.1001.png"), ".1001")
        self.assertEqual(MapFactory.get_tile_token("/x/rock_Normal.png"), "")

    def test_sort_by_type_sees_every_tile(self):
        by_type = MapFactory.sort_images_by_type(self.FILES)
        self.assertEqual(
            sorted(by_type), ["Base_Color", "Normal", "Roughness"], f"got {by_type}"
        )
        for map_type, paths in by_type.items():
            self.assertEqual(len(paths), 2, f"{map_type}: expected both tiles")

    def test_output_name_keeps_the_tile_token_last(self):
        """``rock_Normal_OpenGL.1001.png`` — a name Maya/Substance still reads
        as a tile sequence, and that two tiles cannot collide on."""
        from pythontk.core_utils.engines.textures.map_factory.processor import (
            TextureProcessor,
        )

        ctx = TextureProcessor(
            inventory={},
            config={},
            output_dir="/out",
            base_name="rock",
            tile_token=".1001",
            ext="png",
            conversion_registry=None,
        )
        self.assertEqual(
            os.path.normpath(ctx.output_path_for("Normal_OpenGL")),
            os.path.normpath("/out/rock_Normal_OpenGL.1001.png"),
        )

    def test_two_tiles_do_not_collide_on_output(self):
        a = MapFactory.resolve_texture_filename(
            "/x/rock_Normal.1001.png", "Normal_OpenGL"
        )
        b = MapFactory.resolve_texture_filename(
            "/x/rock_Normal.1002.png", "Normal_OpenGL"
        )
        self.assertNotEqual(a, b)
        self.assertTrue(a.endswith("rock_Normal_OpenGL.1001.png"), a)

    def test_collapse_joins_a_materials_tiles_into_one_set(self):
        """The shader builder's view: one set per MATERIAL, each map once.

        The factory keeps a set per tile; a 10-tile material built one shader
        per tile. Each map stays a real tile file -- the host tiles from it.
        """
        sets = MapFactory.group_textures_by_set(self.FILES + ["/x/wall_BaseColor.png"])
        self.assertEqual(
            MapFactory.collapse_tile_sets(sets),
            {
                "rock": [
                    "/x/rock_BaseColor.1001.png",
                    "/x/rock_Normal.1001.png",
                    "/x/rock_Roughness.1001.png",
                ],
                "wall": ["/x/wall_BaseColor.png"],
            },
        )

    def test_a_named_asset_still_converts_every_tile(self):
        """``group_by_set=False`` is ONE asset, yet each tile converts on its own.

        The inventory holds one path per map type, so a named 2-tile set used to
        convert tile 1001 alone and drop 1002 without a word -- and a network that
        tiles from 1001 would then find no 1002 to tile to.
        """
        import shutil
        import tempfile

        from PIL import Image

        from pythontk import MapRegistry

        root = tempfile.mkdtemp(prefix="named_tiles_")
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        files = []
        for kind in ("BaseColor", "Roughness"):
            for tile in (1001, 1002):
                path = os.path.join(root, f"rock_{kind}.{tile}.png")
                Image.new("RGBA", (8, 8), (128, 128, 128, 255)).save(path)
                files.append(path)

        out = MapFactory.prepare_maps(
            files,
            group_by_set=False,
            max_workers=1,
            **MapRegistry().resolve_config(None),
        )

        self.assertIsInstance(out, list, "a named asset comes back as one list")
        self.assertEqual(
            sorted({MapFactory.get_tile_token(path) for path in out}),
            [".1001", ".1002"],
            f"{out}",
        )

    def test_collapse_keeps_the_lowest_tile_and_the_materials_untiled_maps(self):
        sets = {
            "rock.1002": ["/x/rock_BaseColor.1002.png"],
            "rock.1001": ["/x/rock_BaseColor.1001.png"],
            "rock": ["/x/rock_Normal.png"],
        }
        self.assertEqual(
            MapFactory.collapse_tile_sets(sets),
            {"rock": ["/x/rock_BaseColor.1001.png", "/x/rock_Normal.png"]},
        )

    def test_tile_paths_are_the_sets_tiles_on_disk(self):
        """What a host asks before it tiles: a lone tile-numbered file is no set.

        Tiled, ``wall_BaseColor.1024.png`` leaves 0-1 UVs for tile 1024 and
        renders black; read as one image it renders wherever the UVs sit.
        """
        import shutil
        import tempfile

        root = tempfile.mkdtemp(prefix="tile_paths_")
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        for name in (
            "rock_BaseColor.1001.png",
            "rock_BaseColor.1002.png",
            "rock_BaseColor.1003.jpg",  # another container
            "rock_BaseColor_1004.png",  # a resolution tag, not a tile
            "rock_BaseColor.u1_v1.png",  # another scheme
            "rock_Normal.1001.png",  # another map
            "mud_BaseColor.u1_v1.png",
            "mud_BaseColor.u2_v1.png",
            "mud_BaseColor.u1_v1.old_v2.png",  # no tile name at all
            "wall_BaseColor.1024.png",
        ):
            open(os.path.join(root, name), "wb").close()

        def tiles(name):
            return [
                os.path.basename(path)
                for path in MapFactory.get_tile_paths(os.path.join(root, name))
            ]

        rock = ["rock_BaseColor.1001.png", "rock_BaseColor.1002.png"]
        self.assertEqual(tiles("rock_BaseColor.1001.png"), rock)
        self.assertEqual(tiles("rock_BaseColor.<UDIM>.png"), rock)
        mud = ["mud_BaseColor.u1_v1.png", "mud_BaseColor.u2_v1.png"]
        self.assertEqual(tiles("mud_BaseColor.u2_v1.png"), mud)
        self.assertEqual(tiles("mud_BaseColor.<UVTILE>.png"), mud)
        self.assertEqual(tiles("mud_BaseColor.<u>_<v>.png"), mud)  # ptk.TiledPath
        self.assertEqual(tiles("wall_BaseColor.1024.png"), ["wall_BaseColor.1024.png"])
        self.assertEqual(tiles("rock_BaseColor.png"), [], "no tile token")
        self.assertEqual(tiles(os.path.join("gone", "rock_BaseColor.1001.png")), [])
        self.assertTrue(
            MapFactory.get_tile_paths(os.path.join(root, "rock_BaseColor.1001.png"))[
                0
            ].startswith(root),
            "the tiles keep the caller's directory spelling",
        )


class DominantTextureSetTest(BaseTestCase):
    """``MapFactory.dominant_texture_set`` -- what a map derived from a
    material's textures (a baked lightmap) is named after."""

    def test_the_majority_set_and_its_folder(self):
        paths = [
            "/tex/wood/Crate_BaseColor.png",
            "/tex/wood/Crate_Normal.png",
            "/tex/other/Crate_Roughness.png",
            "/tex/metal/Rail_BaseColor.png",
        ]
        self.assertEqual(
            MapFactory.dominant_texture_set(paths),
            ("Crate", os.path.normpath("/tex/wood")),
        )

    def test_only_material_maps_vote(self):
        """An environment cube carries no map-type token; it must not name the map."""
        paths = ["/t/diffuse_cube.dds", "/t/diffuse_cube.dds", "/t/Table_BaseColor.png"]
        self.assertEqual(MapFactory.dominant_texture_set(paths)[0], "Table")
        self.assertIsNone(MapFactory.dominant_texture_set(["/t/diffuse_cube.dds"]))

    def test_a_tie_goes_to_the_name_not_the_order(self):
        paths = ["/t/Zinc_BaseColor.png", "/t/Alder_BaseColor.png"]
        self.assertEqual(MapFactory.dominant_texture_set(paths)[0], "Alder")
        self.assertEqual(
            MapFactory.dominant_texture_set(list(reversed(paths)))[0], "Alder"
        )

    def test_a_bare_name_has_no_folder(self):
        self.assertEqual(
            MapFactory.dominant_texture_set(["Crate_BaseColor.png"]), ("Crate", "")
        )

    def test_nothing_votes_for_nothing(self):
        self.assertIsNone(MapFactory.dominant_texture_set([]))
        self.assertIsNone(MapFactory.dominant_texture_set(None))


class LightmapForBaseTest(BaseTestCase):
    """``MapFactory.lightmap_for_base`` -- a set renamed takes the lightmap a bake
    named after it along. mayatk's and blendertk's name syncs each carried a
    copy (added 2026-10-05). The affix is the live convention's, so a studio's
    own lightmap affix reads the same."""

    def setUp(self):
        from pythontk import NamingConvention

        self.prefix, self.suffix = NamingConvention.affix_parts("lightmap")

    def name(self, base, tail=".exr"):
        return f"{self.prefix}{base}{self.suffix}{tail}"

    def test_the_set_s_lightmap_is_spelled_for_the_new_base(self):
        for tail in (".exr", "_1.exr", "-2.hdr"):
            with self.subTest(tail=tail):
                self.assertEqual(
                    MapFactory.lightmap_for_base(
                        self.name("rock", tail), "rock", "stone"
                    ),
                    self.name("stone", tail),
                )

    def test_matched_case_aside_the_affix_kept_as_spelled(self):
        self.assertEqual(
            MapFactory.lightmap_for_base(self.name("ROCK"), "rock", "stone"),
            self.name("stone"),
        )
        lower = f"{self.prefix.lower()}rock{self.suffix.lower()}.exr"
        self.assertEqual(
            MapFactory.lightmap_for_base(lower, "rock", "stone"),
            f"{self.prefix.lower()}stone{self.suffix.lower()}.exr",
        )

    def test_only_a_map_whose_whole_stem_is_the_set_s(self):
        for other in (
            self.name("rockery"),  # another set
            self.name("my_rock"),
            "rock_Normal.png",  # a material map, not a lightmap
        ):
            with self.subTest(other=other):
                self.assertIsNone(MapFactory.lightmap_for_base(other, "rock", "stone"))


if __name__ == "__main__":
    unittest.main()

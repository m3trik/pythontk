# !/usr/bin/python
# coding=utf-8
"""The Scene Exporter panels' rows, each declared once.

A row is a widget the panel builds and the export button reads back
(:class:`ExportProfile`): ``{name: {"widget_type", "object_name", "setChecked",
...}}``, the fields in the order the panel applies them. The hosts' panels show
the same rows with the same keys, defaults and choices, so an edit here reaches
both and a preset reads the same in each. What a task or a check does to a scene
is its host's, so a host says that part itself: the tooltip of each row that
leaves its own blank here (``"setToolTip": ""``), and the rows only it has.

Saved settings and presets hold a row by its key (``object_name``, else its
name) and a combo by the index of its choice (by its text where the row says
``"restore_by": "text"``): none may change without a row in ``ExportProfile``'s
retired tables.

A host is released apart from pythontk, so a released one meets rows it was not
written against. Its panel opens all the same: a table is built from what still
fits (:meth:`ExportRows.tasks`), and :meth:`ExportRows.mismatches` lists what
does not, which each host's own test holds empty. A row added here carries its
own words, or the hosts already out there show it with a blank tooltip (their
export skips a task they do not have, with a warning).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from pythontk.core_utils.engines.scene_export.export_profile import ExportProfile
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.str_utils.tooltip_format import TooltipFormat

#: One host's part in a table, as :meth:`ExportRows.tasks` takes it: ``(words, own)``.
_HostPart = Tuple[Mapping[str, str], Mapping[str, Mapping[str, Any]]]


class ExportRows:
    """The rows every host's Scene Exporter panel shows, with one host's part in them.

    Each table is built anew for its caller, who may change it. Write a tooltip as a
    ``TooltipFormat.fmt`` call of literal arguments, here and in a host:
    ``m3trik/scripts/check_tooltips.py`` renders each from the source.
    """

    @classmethod
    def tasks(
        cls,
        words: Mapping[str, str],
        own: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """The task rows: the panel's Settings (``panel``) and Tasks (``group``).

        Parameters:
            words: ``{row: tooltip}``, this host's words for each row that has none here
                (and for any other row it says in its own way).
            own: ``{row: fields}``, the rows only this host has. ``after`` names the row
                each stands behind, a shared one or one given before it.

        Returns:
            ``{row: fields}`` in the panel's order. Nothing here raises over a part that
            does not fit (:meth:`mismatches`): words for no shared row are left out, a row
            without words has a blank tooltip, the host's own row stands in for a shared
            one of its name, and an own row that stands behind no row comes last.
        """
        return cls._for_host(cls._task_rows(), words, own or {})

    @classmethod
    def checks(
        cls,
        words: Mapping[str, str],
        own: Optional[Mapping[str, Mapping[str, Any]]] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """The check rows: the panel's Validation Checks, under their ``group``.

        A failed check stops the export, so its tooltip leads with what fails it.
        Parameters and result: as :meth:`tasks`.
        """
        return cls._for_host(cls._check_rows(), words, own or {})

    @classmethod
    def mismatches(cls, tasks: _HostPart, checks: _HostPart) -> List[str]:
        """What of one host's part no longer fits the shared rows, a line each.

        For a host's own test, which holds it empty: the panel itself opens over any of these.

        Parameters:
            tasks: ``(words, own)`` as the host gives them to :meth:`tasks`.
            checks: ``(words, own)`` as the host gives them to :meth:`checks`.

        Returns:
            One line for each row with words here that no shared row takes, each shared row
            left without words, each own row whose name a shared row has, and each own row
            that stands behind no row. Empty when all of it fits.
        """
        found = []
        for table, rows, (words, own) in (
            ("tasks", cls._task_rows(), tasks),
            ("checks", cls._check_rows(), checks),
        ):
            found += [
                f"{table}: words for {name}, which is no shared row"
                for name in words
                if name not in rows
            ]
            found += [
                f"{table}: no words for {name}, which leaves them to the host"
                for name, spec in rows.items()
                if not (words.get(name) or spec["setToolTip"])
            ]
            places = set(rows)
            for name, spec in (own or {}).items():
                if name in rows:
                    found.append(f"{table}: its own {name} is a shared row now")
                if spec.get("after") not in places:
                    found.append(
                        f"{table}: its own {name} stands behind {spec.get('after')}, which is no row"
                    )
                places.add(name)
        return found

    @staticmethod
    def _for_host(
        rows: Dict[str, Dict[str, Any]],
        words: Mapping[str, str],
        own: Mapping[str, Mapping[str, Any]],
    ) -> Dict[str, Dict[str, Any]]:
        """*rows* with what fits of one host's *words* and *own* rows in them (:meth:`tasks`)."""
        for name, spec in rows.items():
            spec["setToolTip"] = words.get(name) or spec["setToolTip"]
            if "add" in spec:  # a combo's choices are often ExportProfile's own table
                spec["add"] = dict(spec["add"])
        for name, spec in own.items():
            fields = dict(spec)
            after = fields.pop("after", None)
            rows.pop(name, None)
            names = list(rows)
            index = names.index(after) + 1 if after in rows else len(names)
            rows = IterUtils.insert_into_dict(rows, name, fields, index)
        return rows

    @classmethod
    def _task_rows(cls) -> Dict[str, Dict[str, Any]]:
        """The task rows the hosts share, before any host's part (:meth:`tasks`)."""
        return {
            "export_visible_objects": {
                "widget_type": "ComboBox",
                "panel": "settings",
                "set_row_label": "Scope",
                "setToolTip": "",
                "add": ExportProfile.EXPORT_MODE_OPTIONS,
                "value_method": "currentData",
            },
            "export_data_node": {
                "widget_type": "QCheckBox",
                "panel": "settings",
                "setText": "Export Scene Data Node",
                "setToolTip": "",
                "setChecked": True,
            },
            # The Exclude rows read under their section's title (the panel's
            # Settings layout), so each names only what it leaves out; the
            # tooltip titles keep the whole name.
            "exclude_hdr": {
                "widget_type": "QCheckBox",
                "panel": "settings",
                "setText": "HDR Environment",
                "setToolTip": "",
                "setChecked": True,
            },
            # The next four are modes, not tasks: ``ExportRun.from_tasks`` takes
            # them out of the run's tasks.
            "drop_rig_apparatus": {
                "widget_type": "QCheckBox",
                "panel": "settings",
                "setText": "Rig Helpers",
                "setToolTip": "",
                "setChecked": True,
            },
            "exclude_audio": {
                "widget_type": "QCheckBox",
                "panel": "settings",
                "setText": "Audio",
                "setToolTip": "",
                "setChecked": False,
            },
            "lods": {
                "widget_type": "ComboBox",
                "panel": "settings",
                "set_row_label": "LODs",
                "setToolTip": "",
                "add": ExportProfile.LOD_OPTIONS,
            },
            "lod_write_back": {
                "widget_type": "ComboBox",
                "panel": "settings",
                "set_row_label": "LOD Output",
                "setToolTip": "",
                "add": ExportProfile.LOD_OUTPUT_OPTIONS,
            },
            "reassign_duplicate_materials": {
                "widget_type": "QCheckBox",
                "group": "Materials",
                "setText": "Reassign Duplicate Materials",
                "setToolTip": "",
                "setChecked": True,
            },
            "convert_to_relative_paths": {
                "widget_type": "QCheckBox",
                "group": "Materials",
                "setText": "Convert To Relative Paths",
                "setToolTip": "",
                "setChecked": True,
            },
            "resolve_invalid_texture_paths": {
                "widget_type": "QCheckBox",
                "group": "Materials",
                "setText": "Resolve Invalid Texture Paths",
                "setToolTip": "",
                "setChecked": True,
            },
            # -- Textures group: the Texture Output gate FIRST, then the
            # dials it governs directly beneath it, so the gate and the gated
            # read as one block in the Tasks combo.
            "texture_write_back": {
                "widget_type": "ComboBox",
                "group": "Textures",
                "set_row_label": "Texture Output",
                "setToolTip": "",
                "add": ExportProfile.TEXTURE_OUTPUT_OPTIONS,
            },
            "convert_textures": {
                "widget_type": "ComboBox",
                "group": "Textures",
                # The widget keeps the objectName it had as a Settings row, so
                # every saved template key, ``cmb005_init`` and b000's reads
                # stay valid across the move into the Tasks combo.
                "object_name": "cmb005",
                "set_row_label": "Texture Template",
                "setToolTip": TooltipFormat.fmt(
                    title="Texture Template",
                    body="Convert the export's textures to a target texture "
                    "template (a pythontk map-registry workflow) before the "
                    "write — channel packing and shading model re-authored to "
                    "match what the destination engine expects.",
                    bullets=[
                        "<b>As Authored</b> (default) — send textures exactly "
                        "as the scene references them; converts nothing.",
                        "A template — materials are rebuilt through the Material "
                        "Converter, and a paired check fails the export if any "
                        "mask map still does not match.",
                    ],
                    notes=[
                        "Also drives <b>Optimize Textures</b>: the template's "
                        "per-map-type output spec supplies each map's bit "
                        "depth and container, and its size budget is what "
                        "that combo's Template Budget option enforces.",
                        "Where the rebuilt maps land — export copies or the "
                        "scene's own files — is <b>Texture Output</b>.",
                    ],
                ),
            },
            "optimize_textures": {
                "widget_type": "ComboBox",
                "group": "Textures",
                # NOT the old checkbox's objectName: a preset saved before the
                # merge carries optimize_textures (a bool) plus a separate
                # texture_max_size (an index), and letting the bool restore
                # onto this combo would keep the pass while silently dropping
                # the preset's size ceiling. A fresh name makes such a preset
                # trip the PresetManager's uncovered-keys warning instead, so
                # the user re-saves and the template is whole again. (The TASK
                # key stays optimize_textures: the export button takes this
                # widget's value apart into the optimize_textures +
                # texture_max_size inputs the engine has always taken.)
                "object_name": "texture_optimize",
                "set_row_label": "Optimize Textures",
                "setToolTip": TooltipFormat.fmt(
                    title="Optimize Textures",
                    body="Run the Map Converter's per-map-type optimization "
                    "pass on the textures shipping with this export — mode "
                    "and bit depth corrected per map type, the export reads "
                    "the optimized copies — with an optional longest-edge "
                    "ceiling: larger maps are downsampled, smaller ones "
                    "never grown.",
                    bullets=[
                        "<b>OFF</b> — ship every map as it is: a GLB's "
                        "embedded copies keep their own resolution too.",
                        "<b>Optimize</b> — the pass without resampling (a "
                        "template's size budget is only reported).",
                        "<b>Optimize + Max 512 … 8192</b> — the pass plus a "
                        "hard pixel ceiling, whatever the template says.",
                        "<b>Optimize + Template Budget</b> — the pass plus "
                        "the selected <b>Textures</b> template's own size "
                        "budget (e.g. glTF/URP 2048, HDRP/Unreal 4096; the "
                        "power-of-two rule is not applied). No resize with "
                        "Textures at <b>As Authored</b> or an unbudgeted "
                        "template.",
                    ],
                    notes=[
                        "With a <b>Textures</b> template selected, the "
                        "template's per-map-type output spec also drives each "
                        "map's container and bit depth (delivery containers "
                        "like KTX2 stay with the GLB half of <b>Texture File "
                        "Type</b>); at <b>As Authored</b> it is a generic "
                        "per-map-type pass and each map keeps its container.",
                        "The ceiling also caps a GLB deliverable's embedded "
                        "copies — one size policy for everything the export "
                        "ships. A plain <b>Optimize</b> names no ceiling, so a "
                        "GLB takes the web delivery ceiling, 2048 px; "
                        "<b>OFF</b> resizes nothing.",
                        "Where the optimized maps go — export copies or the "
                        "scene's own files — is <b>Texture Output</b>.",
                        "Already-optimal maps are left untouched; the paired "
                        "check names anything the pass could not optimize.",
                    ],
                ),
                # Registry-derived: the item list comes from pythontk's
                # container/format registry, so inserting a format upstream
                # shifts every index after it and a template that stored
                # "JPG" would silently start selecting its neighbor. Persist
                # the VALUE (see StateManager.restore_by); indices already on
                # disk are migrated once by _legacy_combo_index.
                "restore_by": "text",
                "add": ExportProfile.optimize_textures_options(),
            },
            "texture_file_type": {
                "widget_type": "ComboBox",
                "group": "Textures",
                "set_row_label": "Texture File Type",
                "setToolTip": TooltipFormat.fmt(
                    title="Texture File Type",
                    body="Container every texture shipping with this export is "
                    "written in — the maps beside (or inside) the FBX and the "
                    "images embedded in a GLB alike.",
                    bullets=[
                        "<b>Original</b> — keep each source's container; with "
                        "a <b>Textures</b> template selected, the template's "
                        "per-map-type container decides.",
                        "<b>PNG … HDR</b> — write every map as that format.",
                        "<b>KTX2</b> — GPU-compressed Basis for web/XR "
                        "runtimes (UASTC for normals, data and lightmaps, ETC1S "
                        "for color). Ships only inside a "
                        "GLB, as KTX2 alone: the smallest deliverable, but it "
                        "needs a basisu-capable viewer (three.js KTX2Loader) "
                        "— Blender, Unreal or stock Unity cannot read its "
                        "textures.",
                        "<b>KTX2 + PNG/JPEG</b> — the same KTX2 set plus a "
                        "standard copy of every map as its KHR_texture_basisu "
                        "fallback (PNG for normals, ORM and alpha; JPEG for "
                        "opaque color; lightmaps stay PNG), so the GLB also "
                        "opens in Blender, Unreal or stock Unity. The copies "
                        "cost about as much again as the KTX2 (146 MB beside "
                        "123 MB on a 4K production assembly).",
                    ],
                    notes=[
                        "Both KTX2 entries need KTX-Software's <b>toktx</b>, "
                        "offered as a managed install when it is missing.",
                        "Naming a type outranks the template's per-map-type "
                        "container, which still supplies bit depth and budget.",
                        "Each destination clamps what it cannot carry: a "
                        "scene file node and an FBX cannot read KTX2, so the "
                        "scene keeps its own container there, and a GLB's "
                        "images keep theirs for anything glTF cannot embed "
                        "(PNG/JPEG/WebP/KTX2 are the ones it can).",
                        "Applied by <b>Optimize Textures</b> for scene maps; "
                        "a GLB's images take a type named here whether or not "
                        "that pass runs.",
                    ],
                ),
                "restore_by": "text",  # registry-derived, as Optimize Textures
                "add": ExportProfile.texture_file_type_options(),
            },
            "secondary_max_size": {
                "widget_type": "ComboBox",
                "group": "Textures",
                "set_row_label": "Secondary Map Size",
                "setToolTip": TooltipFormat.fmt(
                    title="Secondary Map Size",
                    body="A lower size ceiling for the GLB deliverable's packed "
                    "data maps — metallic-roughness and occlusion — under the "
                    "ceiling Optimize Textures sets. Smooth masks read the same "
                    "at half the resolution; color keeps the primary ceiling "
                    "(the perceptual detail) and so do normal maps (the surface "
                    "detail a resample visibly softens).",
                    bullets=[
                        "<b>Same As Other Maps</b> — one ceiling for every map.",
                        "<b>Max 512 … 2048</b> — the data maps' own ceiling, "
                        "never above the primary.",
                    ],
                    notes=[
                        "GLB only: the FBX and the scene's own maps are untouched.",
                        "Measured on a 4K production assembly: the eight ORM "
                        "packs were 63 MB of a 155 MB GLB; at 2K they cost a "
                        "quarter of that.",
                    ],
                ),
                "restore_by": "text",
                "add": ExportProfile.SECONDARY_MAX_SIZE_OPTIONS,
            },
            "uastc_rdo": {
                "widget_type": "ComboBox",
                "group": "Textures",
                "set_row_label": "KTX2 RDO",
                "setToolTip": TooltipFormat.fmt(
                    title="KTX2 UASTC RDO",
                    body="Rate-distortion optimization for the GLB's UASTC "
                    "encodes (normal and data maps): the blocks are steered "
                    "toward what the Zstandard stage compresses, at a "
                    "controlled quality cost.",
                    bullets=[
                        "<b>OFF</b> — plain UASTC, the largest encode.",
                        "<b>Light / Standard / Strong</b> — lambda 0.5 / 1 / 2: "
                        "more bytes saved, more quality spent. Normal maps are "
                        "capped at 0.75 whatever the dial says (toktx's own "
                        "guidance).",
                    ],
                    notes=[
                        "Measured on a 4K production set: ORM packs −30% at "
                        "lambda 1 (PSNR 50/44/48 dB); normal maps −1 to −14% at "
                        "their 0.75 cap, a noisy one −45% (PSNR 46–56 dB); the "
                        "encode runs 3–4× longer.",
                        "Only with <b>Texture File Type</b> at KTX2; ETC1S "
                        "(color) has no RDO stage.",
                    ],
                ),
                "restore_by": "text",
                "add": ExportProfile.UASTC_RDO_OPTIONS,
            },
            # -- Animation group: the Animation Output gate FIRST, then the
            # rows it governs, the same way the Textures group reads.
            "animation_write_back": {
                "widget_type": "ComboBox",
                "group": "Animation",
                "set_row_label": "Animation Output",
                "setToolTip": "",
                "add": ExportProfile.ANIMATION_OUTPUT_OPTIONS,
            },
            "smart_bake": {
                "widget_type": "QCheckBox",
                "group": "Animation",
                "setText": "Smart Bake",
                "setToolTip": "",
                "setChecked": True,
            },
            "optimize_keys": {
                "widget_type": "ComboBox",
                "group": "Animation",
                # NOT the old checkbox's objectName. A template saved before
                # this merge carries optimize_keys as a BOOL, and combos
                # persist by index: restoring `true` onto this widget would
                # silently select index 1 (Static Curves Only), a level the
                # user never chose. A fresh name makes such a template trip
                # the PresetManager's uncovered-keys warning instead, so the
                # user re-saves and the template is whole again. (The TASK key
                # stays optimize_keys: the task method takes the level, and
                # a headless caller's legacy True still means what it did.)
                "object_name": "optimize_level",
                "set_row_label": "Optimize Keys",
                "setToolTip": "",
                "add": ExportProfile.OPTIMIZE_KEYS_OPTIONS,
                # Applied after 'add' (which lands on index 0): index 2 is
                # Static + Flat Keys, exactly what the old checked box did.
                "setCurrentIndex": 2,
            },
            "glb_key_tolerance": {
                "widget_type": "ComboBox",
                "group": "Animation",
                "set_row_label": "GLB Key Tolerance",
                "setToolTip": TooltipFormat.fmt(
                    title="GLB Key Tolerance",
                    body="The GLB half of Optimize Keys. The converter bakes a "
                    "key on every frame of every channel, so the optimization "
                    "above never reaches the GLB; its clips are reduced to this "
                    "bound instead. Each clip keeps the keys that reproduce "
                    "every original sample within the bound under the viewer's "
                    "own interpolation (slerp for rotations); the first and "
                    "last key always stay, so no clip changes length or origin.",
                    bullets=[
                        "<b>Keep Every Key</b> — the converter's per-frame keys.",
                        "<b>Within 1e-6 … 1e-3</b> — the largest deviation any "
                        "sample may show: scene units (meters) for translation "
                        "and scale, quaternion components for rotation; 1e-4 "
                        "is 0.1 mm / 0.006°.",
                    ],
                    notes=[
                        "Rides Optimize Keys: OFF there keeps every key here. "
                        "GLB only; the FBX keeps its optimized curves.",
                        "Measured on a 4K production assembly: 2.18 M keys, "
                        "6.8% kept within 1e-4 — 23.5 MB of animation to 2.4.",
                        "Stepped channels (visibility gates, fades) lose only "
                        "repeated values, which is lossless.",
                    ],
                ),
                "restore_by": "text",
                "add": ExportProfile.GLB_KEY_REDUCTION_OPTIONS,
                # Applied after 'add' (which lands on index 0): index 2 is
                # Within 1e-4, the bound the production measurements used.
                "setCurrentIndex": 2,
            },
            "tie_all_keyframes": {
                "widget_type": "QCheckBox",
                "group": "Animation",
                "setText": "Tie All Keyframes",
                "setToolTip": "",
                "setChecked": True,
            },
            "snap_keys_to_frame": {
                "widget_type": "QCheckBox",
                "group": "Animation",
                "setText": "Snap Keys To Frame",
                "setToolTip": TooltipFormat.fmt(
                    title="Snap Keys To Frame",
                    body="Round every key on the exported objects to the nearest "
                    "whole frame — the fractional key times retiming, scaling, or "
                    "an import at a different rate leave behind.",
                    notes=[
                        "Checked after it runs: a key still off a whole frame "
                        "fails the export.",
                        "Whether the scene keeps this is <b>Animation Output</b>'s "
                        "call; by default the curves are restored after the write.",
                    ],
                ),
                "setChecked": True,
            },
            "set_bake_animation_range": {
                "widget_type": "ComboBox",
                "group": "Animation",
                # New objectName for the same reason as optimize_level above:
                # the retired checkbox's `true` would restore as index 1 here.
                # Index 1 happens to be Auto, the right default, but that is
                # a coincidence, not a migration, and the next inserted row
                # would end it.
                "object_name": "bake_range",
                "set_row_label": "Bake Range",
                "setToolTip": "",
                "add": ExportProfile.BAKE_RANGE_OPTIONS,
                # Applied after 'add' (which lands on index 0): index 1 is
                # Auto. With shots declared this reproduces what the old
                # default pair did (the split's union won); with none, the
                # keyframe extent the old checkbox measured. The one behavior
                # change is a scene WITH shots and the split switched off,
                # which now clamps to them instead of shipping everything.
                "setCurrentIndex": 1,
            },
            "ignore_groups": {
                "widget_type": "QLineEdit",
                "panel": "settings",
                "set_row_label": "Groups",
                "setPlaceholderText": "Group names to leave out "
                "(comma-separated, wildcards ok)",
                "setToolTip": "",
                "setText": "temp",
                "value_method": "text",
            },
        }

    @classmethod
    def _check_rows(cls) -> Dict[str, Dict[str, Any]]:
        """The check rows the hosts share, before any host's part (:meth:`checks`)."""
        from pythontk.file_utils._file_utils import FileUtils

        return {
            "check_referenced_objects": {
                "widget_type": "QCheckBox",
                "group": "General",
                "setText": "Check For Referenced Objects",
                "setToolTip": "",
                "setChecked": True,
            },
            "check_duplicate_names": {
                "widget_type": "ComboBox",
                "group": "Hierarchy & Naming",
                "set_row_label": "Duplicate Names",
                "setToolTip": "",
                "add": ExportProfile.DUPLICATE_NAME_OPTIONS,
                # Applied after 'add' (which lands on index 0): Locators is the
                # scope the check shipped with as a plain checkbox.
                "setCurrentIndex": 1,
            },
            "check_root_default_transforms": {
                "widget_type": "QCheckBox",
                "group": "Hierarchy & Naming",
                "setText": "Check Root Default Transforms",
                "setToolTip": "",
                "setChecked": True,
            },
            "check_hierarchy_vs_existing_fbx": {
                "widget_type": "ComboBox",
                "group": "Hierarchy & Naming",
                "set_row_label": "Hierarchy vs Previous",
                "setToolTip": "",
                # OFF, Strict (where a preset keeps the old checkbox's true),
                # New Nodes Pass.
                "add": ExportProfile.HIERARCHY_CHECK_OPTIONS,
            },
            "check_hidden_geometry": {
                "widget_type": "QCheckBox",
                "group": "Geometry",
                "setText": "Check For Hidden Geometry",
                "setToolTip": "",
                "setChecked": True,
            },
            "check_overlapping_duplicate_mesh": {
                "widget_type": "QCheckBox",
                "group": "Geometry",
                "setText": "Check For Overlapping Duplicates",
                "setToolTip": "",
                "setChecked": True,
            },
            "check_objects_below_floor": {
                # A depth is a bounded number, so it gets a spin box (same
                # rationale as the size and path budgets): the value IS how far
                # geometry may reach below the floor, and 0 reads back as
                # "OFF". NOT the old checkbox's objectName: a template saved in
                # the checkbox era carries this check as a BOOL, and a spin box
                # restoring `true` would read it as a depth of 1.0, a limit
                # the user never chose. A fresh name makes such a template trip
                # the PresetManager's uncovered-keys warning instead, so the
                # user re-saves and the template is whole again. (The TASK key
                # stays check_objects_below_floor: the check takes the depth,
                # and a headless caller's legacy True still means the default.)
                "widget_type": "SpinBox",
                "object_name": "floor_depth",
                "group": "Geometry",
                "set_row_label": "Max Depth Below Floor",
                "set_limits": [0, 1000, 0.1, 2],
                "setValue": 0.5,
                "setCustomDisplayValues": {0: "OFF"},
                "setToolTip": "",
                "value_method": "value",
            },
            "check_path_length": {
                # A character budget is a bounded number, so it gets a spin box
                # (same rationale as the texture size limit): the default is
                # THIS machine's OS limit, and 0 reads back as "OFF".
                "widget_type": "SpinBox",
                "group": "Materials & Paths",
                "set_row_label": "Max Path Length",
                "set_limits": [0, 32767, 1, 0],
                "setValue": FileUtils.path_length_limit(),
                "setCustomDisplayValues": {0: "OFF"},
                "setToolTip": "",
                "value_method": "value",
            },
            "check_valid_paths": {
                "widget_type": "QCheckBox",
                "group": "Materials & Paths",
                "setText": "Check For Valid Paths",
                "setToolTip": "",
                "setChecked": True,
            },
            "check_texture_file_size": {
                # A megabyte budget is a bounded number, so it gets a spin box:
                # steppable, no free text to typo, and 0 reads back as "OFF"
                # (the check treats a falsy limit as disabled).
                "widget_type": "SpinBox",
                "group": "Materials & Paths",
                "set_row_label": "Max Size (MB)",
                "set_limits": [0, 4096, 1, 0],
                "setValue": 16,
                "setCustomDisplayValues": {0: "OFF"},
                "setToolTip": TooltipFormat.fmt(
                    title="Max Texture File Size (MB)",
                    body="Fails the export when any texture feeding the export "
                    "materials is larger than this on disk.",
                    notes=[
                        "Catches un-downsized authoring maps — an 8K master left "
                        "wired up — that would bloat the shipped asset.",
                        "Set to 0 (OFF) to disable.",
                    ],
                ),
                "value_method": "value",
            },
            "check_framerate": {
                "widget_type": "ComboBox",
                "group": "Animation",
                "set_row_label": "Framerate",
                "setToolTip": "",
                "add": ExportProfile.frame_rate_options(),
            },
        }

# !/usr/bin/python
# coding=utf-8
"""The Scene Exporter panels' shared contract, written once.

Both DCC Scene Exporters (mayatk / blendertk) describe their tasks and checks
as declarative *definitions* -- ``{name: {"widget_type", "object_name",
"setChecked", ...}}`` -- from which the panel builds its widgets, and the
export button turns what those widgets hold, ``{objectName: value}``, into the
``tasks`` dict ``perform_export`` takes. The panel reads its widgets (tentacle's
Slots, through uitk: no Qt here); turning the values into the run, and the
coupled entries it derives (a texture template arms its compatibility check,
an optimize choice sets the size cap and its check), is the same rule in both
hosts, and this module is the one copy of it (:class:`ExportProfile`).

The same goes for what the two pipelines run and in what order -- the task
order, which tasks each check reads, the combo tables the panels offer
(:class:`ExportProfile`'s run tables) -- and for the per-run modes the export
button's dict carries beside the tasks, which :class:`ExportRun` parses out
of it and holds, frozen, for the length of the run. And for the frame around a
write of Export Scene, which runs no task (:meth:`ExportProfile.write_scene`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import os
import re
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    ClassVar,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Tuple,
)

from pythontk.file_utils.lod_chain import LodChain
from pythontk.str_utils._str_utils import StrUtils


class ExportProfile:
    """Pure helpers over Scene Exporter task / check definitions."""

    # ------------------------------------------------------------------ naming
    @staticmethod
    def legal_name(name: str) -> str:
        """The switchboard's objectName rule, from its owner.

        Thin pass-through to :meth:`StrUtils.to_legal_name`, which is where a
        generic string rule belongs: this class is the export button's
        contract, not the home of the naming convention the whole switchboard
        derives objectNames with. Kept as a name because :meth:`widget_key`
        and the panels read it here.
        """
        return StrUtils.to_legal_name(name)

    @classmethod
    def widget_key(cls, name: str, spec: Mapping[str, Any]) -> str:
        """The objectName the panel gives *name*'s widget (and the preset stores)."""
        return spec.get("object_name") or cls.legal_name(name)

    # ------------------------------------------------------------- run config
    @classmethod
    def run_config(
        cls,
        values: Mapping[str, Any],
        task_definitions: Mapping[str, Mapping[str, Any]],
        check_definitions: Mapping[str, Mapping[str, Any]],
        override_checks: bool = False,
        ignore_groups_case_sensitive: bool = False,
        default_export_mode: str = "visible",
    ) -> Dict[str, Any]:
        """The export button's contract: widget values -> ``perform_export`` inputs.

        Exactly what both panels' ``b000`` did inline: take each task / check by
        its widget key from *values* -- ``{objectName: value}``, as the panel
        read its rows -- derive the coupled entries (an optimize choice sets the
        size cap; each task in :attr:`VERIFYING_CHECKS` arms the check that
        verifies it), drop what is off -- but the data node row, whose off is a
        choice of its own (:attr:`ExportRun.plain`) -- add :attr:`ALWAYS_CHECKS`, which
        Override Checks keeps -- wrap ``ignore_groups`` with its match mode,
        and lift the scope out of the tasks.

        Returns:
            ``{"tasks": {...}, "export_mode": str, "export_visible": bool}`` --
            ``tasks`` is the dict ``perform_export`` takes (without
            ``output_format``, which is a settings row the caller adds).
        """
        task_params: Dict[str, Any] = {}
        for name, spec in task_definitions.items():
            key = cls.widget_key(name, spec)
            if key in values:
                task_params[name] = values[key]
        check_params: Dict[str, Any] = {}
        for name, spec in check_definitions.items():
            key = cls.widget_key(name, spec)
            if key in values:
                check_params[name] = values[key]

        optimize_choice = task_params.get("optimize_textures")
        if optimize_choice:
            task_params.update(
                cls.optimize_textures_tasks(
                    optimize_choice, task_params.get("convert_textures")
                )
            )
        for task, check in cls.VERIFYING_CHECKS.items():
            # setdefault: a panel that still offers the check as a row of its
            # own (an older DCC package) keeps the row's say.
            if task_params.get(task):
                check_params.setdefault(check, task_params[task])

        task_params = {
            k: v for k, v in task_params.items() if v or k == "export_data_node"
        }
        check_params = (
            {} if override_checks else {k: v for k, v in check_params.items() if v}
        )
        check_params.update(dict.fromkeys(cls.ALWAYS_CHECKS, True))

        if "ignore_groups" in task_params:
            task_params["ignore_groups"] = {
                "names": task_params["ignore_groups"],
                "case_sensitive": bool(ignore_groups_case_sensitive),
            }

        export_mode = task_params.pop("export_visible_objects", default_export_mode)
        return {
            "tasks": {**task_params, **check_params},
            "export_mode": export_mode,
            "export_visible": export_mode != "selected",
        }

    @staticmethod
    def optimize_textures_tasks(
        choice: Any, template: Optional[str] = None
    ) -> Dict[str, Any]:
        """The Optimize Textures combo's ONE value as the tasks it stands for.

        The combo folds the pass switch and its size dial into one choice
        (:meth:`optimize_textures_options`); the pipeline takes them apart:
        ``optimize_textures`` -- the pass, ``True`` or the *template* it
        converts to -- and ``texture_max_size``, the pixel ceiling or the
        template-budget sentinel, absent for a plain "Optimize". The export
        button (:meth:`run_config`) and a GLB-only producer
        (:meth:`ExportRun.for_glb`) both read the combo through this,
        so neither can take it apart differently.

        Parameters:
            choice: The combo's value; falsy is OFF.
            template: The Texture Template row's value, when one is selected.

        Returns:
            ``{}`` for OFF, else ``{"optimize_textures": ..., ["texture_max_size": ...]}``.
        """
        if not choice:
            return {}
        tasks: Dict[str, Any] = {"optimize_textures": template or True}
        if choice is not True:
            tasks["texture_max_size"] = choice
        return tasks

    @classmethod
    def retired_row_notes(
        cls,
        stored: Mapping[str, Any],
        task_definitions: Mapping[str, Mapping[str, Any]],
        check_definitions: Mapping[str, Mapping[str, Any]],
    ) -> List[Tuple[str, str]]:
        """What a saved preset asks of the rows retired 2026-10-19, said.

        A preset load skips a key no widget takes, so a preset an earlier panel
        saved would stop doing what it asked with nothing said: a check row
        on beside its fix row off (the released default for two pairs) loses
        the check (:attr:`VERIFYING_CHECKS`), a check row off beside its fix
        on gains it, a Baked Reflections level other than the recipe's own
        stops shipping, an Animation Clips mode (retired 2026-11-05) is one
        take per shot whatever it says, a working unit chosen on a panel
        without the Units row (:attr:`RETIRED_UNITS_ROW`) is the scene's own,
        and a writability check turned off runs anyway (:attr:`ALWAYS_CHECKS`).
        A row this panel still offers, or a fix it never had, is not retired
        here and says nothing.

        Parameters:
            stored: The preset's ``{objectName: value}`` -- or the panel's own
                saved state, read the same way (``SceneExporterBase.
                note_retired_panel_state``).
            task_definitions: The panel's task rows.
            check_definitions: The panel's check rows.

        Returns:
            ``[(level, message)]`` -- empty when nothing the preset asks for
            changed.
        """
        lost: List[str] = []
        gained: List[str] = []
        for task, check in cls.VERIFYING_CHECKS.items():
            spec = task_definitions.get(task)
            if spec is None or check in check_definitions or check not in stored:
                continue
            key = cls.widget_key(task, spec)
            if key not in stored or bool(stored[check]) == bool(stored[key]):
                continue
            label = check[len("check_") :].replace("_", " ").title()
            fix = spec.get("setText") or spec.get("set_row_label") or task
            (lost if stored[check] else gained).append(f"{label} ({fix})")
        notes: List[Tuple[str, str]] = []
        if lost:
            notes.append(
                (
                    "warning",
                    "it asks for checks that now run only after their fix, which "
                    f"it leaves off, so an export skips them: {', '.join(lost)}. "
                    "Turn the fix on to keep its check.",
                )
            )
        if gained:
            notes.append(
                (
                    "info",
                    "each fix it runs is now checked after it, so what the fix "
                    f"cannot repair stops the export: {', '.join(gained)}.",
                )
            )
        reflections = stored.get("baked_reflections")
        offered = "baked_reflections" in task_definitions
        if reflections not in (None, "") and not offered:
            from pythontk.core_utils.engines.scene_export.handoff_record import (
                HandoffRecord,
            )

            policy = HandoffRecord.RENDERING_POLICY["lightmappedMaterials"]
            level = cls._RETIRED_REFLECTION_LEVELS.get(str(reflections).strip().lower())
            if level != policy["envMapIntensity"]:
                notes.append(
                    (
                        "info",
                        f"it sets Baked Reflections to {reflections}: the row is "
                        "retired, and the deliverable reflects at the lighting "
                        "recipe's own level (its own reflection probe whole, "
                        "where it carries one).",
                    )
                )
        clips = stored.get(cls.RETIRED_CLIPS_ROW)
        if clips not in (None, "") and "apply_declared_takes" not in task_definitions:
            notes.append(
                (
                    "info",
                    f"it sets Animation Clips to {clips}: the row is retired, and "
                    "every export ships the takes the shots hold (one "
                    "whole-timeline take when the scene has no shots).",
                )
            )
        lod_row = cls.RETIRED_LOD_ROW
        if lod_row in stored and not stored[lod_row] and lod_row not in check_definitions:
            notes.append(
                (
                    "info",
                    "it turns Check Geometry LOD Suffix off: the row is retired, "
                    "every export reads the LOD groups and lists what it finds, "
                    "and the LODs row decides what ships.",
                )
            )
        units = stored.get(cls.RETIRED_UNITS_ROW)
        if (
            units not in (None, "", 0, False, "OFF")
            and cls.RETIRED_UNITS_ROW not in task_definitions
        ):
            notes.append(
                (
                    "info",
                    "it sets Units: the row is retired here, and the export runs "
                    "in the scene's own working unit. The delivery is the same "
                    "size in any; a check in scene units (Max Depth Below Floor) "
                    "reads the scene's.",
                )
            )
        for check in cls.ALWAYS_CHECKS:
            if check in stored and not stored[check] and check not in check_definitions:
                label = check[len("check_") :].replace("_", " ").title()
                notes.append(
                    (
                        "info",
                        f"it turns the {label} check off: it runs on every export.",
                    )
                )
        return notes

    @classmethod
    def retired_row_keys(
        cls,
        task_definitions: Mapping[str, Mapping[str, Any]],
        check_definitions: Mapping[str, Mapping[str, Any]],
    ) -> Tuple[str, ...]:
        """The objectNames of the rows retired 2026-10-19 that this panel no
        longer builds -- the keys :meth:`retired_row_notes` reads beside the
        live fix rows', and the ones a panel's saved state can drop once said.

        Parameters:
            task_definitions: The panel's task rows.
            check_definitions: The panel's check rows.

        Returns:
            The retired keys, in :attr:`VERIFYING_CHECKS` order, then Baked
            Reflections, then Animation Clips (:attr:`RETIRED_CLIPS_ROW`),
            then the LOD suffix check (:attr:`RETIRED_LOD_ROW`), then Units
            (:attr:`RETIRED_UNITS_ROW`), then :attr:`ALWAYS_CHECKS`.
        """
        keys = [
            check
            for task, check in cls.VERIFYING_CHECKS.items()
            if task in task_definitions and check not in check_definitions
        ]
        if "baked_reflections" not in task_definitions:
            keys.append("baked_reflections")
        if "apply_declared_takes" not in task_definitions:
            keys.append(cls.RETIRED_CLIPS_ROW)
        if cls.RETIRED_LOD_ROW not in check_definitions:
            keys.append(cls.RETIRED_LOD_ROW)
        if cls.RETIRED_UNITS_ROW not in task_definitions:
            keys.append(cls.RETIRED_UNITS_ROW)
        keys += [c for c in cls.ALWAYS_CHECKS if c not in check_definitions]
        return tuple(keys)

    # -------------------------------------------------------------- check rows
    @staticmethod
    def texture_size_limit_bytes(max_size_mb: Any) -> Optional[int]:
        """The Max Texture Size row's value as bytes; None when it is OFF.

        ``None``, ``0`` (the spin box's "OFF" position), ``""``, ``"OFF"``, a
        negative number and non-numeric text are all OFF; a number or numeric
        text (``"16"``, from a hand-edited template) is megabytes. One reading
        for a pre-write size check and for the post-write ``glb_image_bytes``
        gate given the same limit.

        Parameters:
            max_size_mb: The row's value.

        Returns:
            The limit in bytes, or None when the check is off.
        """
        if not max_size_mb or str(max_size_mb).strip().upper() == "OFF":
            return None
        try:
            limit = int(float(max_size_mb) * 1024 * 1024)
        except (TypeError, ValueError, OverflowError):
            return None
        return limit if limit > 0 else None

    # ------------------------------------------------------------ output name
    #: The bare token the Output Filename accepts as sugar for ``{name}``. The
    #: ONLY wildcard: a name resolves to ONE value, so a match-anything glob has
    #: nothing left to mean, and every other filename metacharacter is illegal
    #: on Windows anyway.
    NAME_WILDCARD = "*"

    #: The token the wildcard (and a blank field) stands for -- the ONE spelling
    #: of the exported name. It is the scene's own name, so it is called that:
    #: a second token meaning "the scene name, with the RegEx already applied"
    #: existed only while the RegEx lived in its own field, and an inline
    #: ``{scene:PATTERN->REPLACEMENT}`` says that explicitly.
    NAME_KEY = "scene"

    #: Retired spellings of :attr:`NAME_KEY`, still honored (no removal
    #: release is set yet). A consumer keeps them resolvable in its context; they are listed here so a
    #: folded modifier reaches a pattern that still uses one -- a saved
    #: ``{name}_x`` must keep getting the RegEx it has always had.
    NAME_KEY_ALIASES = ("name",)

    #: The Output Filename's version counter: ``{n}`` is the next version the
    #: name has in the output folder, so ``*_v{n:03d}`` versions every export.
    VERSION_TOKEN = "n"

    #: A version series' trailing ``_v<N>`` -- the tail a ``*_v{n:03d}`` name
    #: ends in, which each exporter strips to key the scene-data manifest every
    #: version of a series shares. The one copy: both DCC ``SceneDataSidecar``
    #: classes and ``ExportVerifier`` read it.
    VERSION_SUFFIX_RE = re.compile(r"_v\d+$", re.IGNORECASE)

    #: The files each output format ships, by ``output_format`` token: what a
    #: version counter must find taken (a GLB-only export leaves no ``.fbx``
    #: behind, so counting those numbered every export v001) and what the
    #: Output Filename preview names.
    OUTPUT_EXTENSIONS: Dict[str, Tuple[str, ...]] = {
        "fbx": (".fbx",),
        "glb": (".glb",),
        "fbx_glb": (".fbx", ".glb"),
        # One package, its records and its media inside (``ptk.UsdDelivery``).
        "usd": (".usdz",),
    }

    #: The forms a format's delivery had before, which its version counter
    #: still finds taken: a USD delivery was a bare layer before it was a
    #: package, and a folder's series goes on from the layers it holds.
    _EARLIER_EXTENSIONS: Dict[str, Tuple[str, ...]] = {"usd": (".usd", ".usda", ".usdc")}

    @staticmethod
    def strip_deliverable_extension(name: Optional[str]) -> str:
        """*name* trimmed, without a trailing deliverable extension -- a whitelist
        strip (the carrier vocabulary), so a dotted version token survives and
        "asset.fbx" typed into a USD export lands as "asset.usdz"."""
        from pythontk.core_utils.handoff.app_handoff import CARRIER_BY_EXTENSION

        return StrUtils.strip_suffix((name or "").strip(), tuple(CARRIER_BY_EXTENSION))

    @classmethod
    def fold_legacy_regex(cls, name_regex: Optional[str]) -> Optional[str]:
        """The retired free-standing RegEx field's text as an inline modifier spec.

        DEPRECATED input, honored so a saved field keeps shaping the name it
        always did. The field grew its own three-delimiter grammar; the token
        system's modifier (:meth:`StrUtils.split_regex_modifier`) takes ``->`` /
        ``=>`` only, because ``|`` is regex ALTERNATION -- splitting on it makes
        ``(foo|bar)->baz`` unwritable. This folds the two legacy spellings the
        modifier does not accept into ones it does, so ONE regex implementation
        serves both:

        - ``A|B``      -> ``A->B``  (the old "replace A with B" shorthand)
        - ``PATTERN``  -> ``PATTERN->``  (a bare pattern deletes its match)

        Returns:
            (str | None) A spec :meth:`StrUtils.apply_regex_modifier` accepts;
            ``None`` when *name_regex* is blank.
        """
        spec = (name_regex or "").strip()
        if not spec:
            return None
        if StrUtils.split_regex_modifier(spec) is not None:
            return spec
        if "|" in spec:
            pattern, replacement = spec.split("|", 1)
            return f"{pattern.strip()}->{replacement.strip()}"
        return f"{spec}->"

    @classmethod
    def fold_legacy_naming(
        cls,
        pattern: Optional[str],
        *,
        name_regex: Optional[str] = None,
    ) -> Optional[str]:
        """Fold the retired RegEx field into a name pattern.

        Each panel migrates a saved RegEx field through it, once
        (:meth:`SceneExporterBase.migrate_legacy_regex`). *name_regex* is the
        retired free-standing field, which shaped the name token wherever the
        pattern used it; it folds to an inline modifier on that token
        (:meth:`StrUtils.attach_modifier`), so the rule survives the field and
        becomes visible in the field that states the name. *pattern* comes back
        untouched when *name_regex* is blank. Keyword-only: the retired Version
        pattern and Timestamp flag it once took went in pythontk 0.19.0, so a
        positional caller still passing one is refused rather than read as a
        regex.
        """
        spec = cls.fold_legacy_regex(name_regex)
        if not spec:
            return pattern
        folded = StrUtils.expand_wildcard(
            cls.strip_deliverable_extension(pattern),
            key=cls.NAME_KEY,
            wildcard=cls.NAME_WILDCARD,
        )
        # Into the pattern, not onto the value: retiring the field must not
        # drop the rule, and the user can now SEE what it does. Every
        # spelling of the name token gets it, retired ones included --
        # the field shaped the NAME, not one way of writing it.
        for token in (cls.NAME_KEY, *cls.NAME_KEY_ALIASES):
            folded = StrUtils.attach_modifier(folded, token, spec)
        return folded

    @classmethod
    def resolve_output_path(
        cls,
        pattern: Optional[str],
        context: Mapping[str, Any],
        export_dir: str = "",
        output_format: str = "fbx",
    ) -> Dict[str, Any]:
        """Resolve the Output Filename field into the file(s) an export writes.

        The pattern resolves through :meth:`StrUtils.resolve_name_pattern`
        (blank or ``*`` is ``context[NAME_KEY]``, ``{tokens}`` fill from
        *context*) with the counter kept; the counter then takes the next
        version the name has among the files *output_format* ships in
        *export_dir* (:meth:`FileUtils.next_version_number`). A counter spec an
        int cannot take (``{n:s}``) numbers plainly. Diagnostics are returned,
        not logged -- :meth:`naming_report` words them.

        Parameters:
            pattern: The Output Filename text.
            context: token -> value (the DCC's scene tokens + the universal ones).
            export_dir: The folder written to; the counter scans it. Blank
                scans nothing and numbers from 1.
            output_format: An :attr:`OUTPUT_EXTENSIONS` key.

        Returns:
            ``resolve_name_pattern``'s dict plus ``"stem"`` (the final name),
            ``"path"`` (``.usdz`` for USD, else ``.fbx`` -- a GLB-only run names
            its temp FBX after it), ``"paths"`` (every file *output_format*
            ships), ``"n"`` (the counter's value; None without one) and
            ``"counter_error"`` (why a counter spec was dropped, else None).
        """
        from pythontk.file_utils._file_utils import FileUtils

        result = StrUtils.resolve_name_pattern(
            cls.strip_deliverable_extension(pattern),
            context,
            wildcard=cls.NAME_WILDCARD,
            key=cls.NAME_KEY,
            keep=(cls.VERSION_TOKEN,),
        )
        template, counter_error = result["template"], None
        stem, n = result["name"], None
        if result["kept"]:
            try:
                template.format(**{cls.VERSION_TOKEN: 1})
            except (ValueError, KeyError, IndexError) as e:
                counter_error, template = str(e), cls._plain_counter(template)
            suffixes = cls.series_extensions(output_format)
            n = (
                FileUtils.next_version_number(
                    export_dir,
                    template + "{ext}",
                    ext=suffixes[0],
                    extensions=suffixes[1:],
                )
                if export_dir
                else 1
            )
            stem = template.format(**{cls.VERSION_TOKEN: n})
        folder = export_dir or ""
        primary = cls.OUTPUT_EXTENSIONS["usd"][0] if output_format == "usd" else ".fbx"
        return {
            **result,
            "template": template,
            "stem": stem,
            "n": n,
            "path": os.path.join(folder, stem + primary),
            "paths": [
                os.path.join(folder, stem + suffix)
                for suffix in cls._output_extensions(output_format)
            ],
            "counter_error": counter_error,
        }

    @classmethod
    def naming_report(
        cls,
        resolved: Mapping[str, Any],
        tokens: Mapping[str, str],
    ) -> List[Tuple[str, str]]:
        """``[(level, message), ...]`` for what :meth:`resolve_output_path` hit.

        *level* is a logger method name (``"error"`` / ``"warning"``), so a panel
        reports through its own logger at the severity given. *tokens* is the
        vocabulary named when a token had no value.
        """
        report = []
        if resolved["error"]:
            report.append(
                (
                    "error",
                    f"Output filename {resolved['expanded']!r} is not a valid "
                    f"pattern: {resolved['error']}. Using it as literal text.",
                )
            )
        if resolved.get("counter_error"):
            report.append(
                (
                    "error",
                    "Output filename's version counter has an invalid format "
                    f"({resolved['counter_error']}); numbering it plainly.",
                )
            )
        if resolved["unresolved"]:
            report.append(
                (
                    "warning",
                    "Output filename has no value for "
                    + ", ".join("{" + n + "}" for n in resolved["unresolved"])
                    + " — left in the name as typed. Supported: "
                    + ", ".join("{" + n + "}" for n in tokens),
                )
            )
        if resolved["dropped"]:
            report.append(
                (
                    "warning",
                    f"Output filename dropped {' '.join(resolved['dropped'])} — "
                    "not valid in a filename.",
                )
            )
        return report

    @classmethod
    def _output_extensions(cls, output_format: str) -> Tuple[str, ...]:
        """The files *output_format* ships; an unknown token is FBX."""
        return cls.OUTPUT_EXTENSIONS.get(output_format) or cls.OUTPUT_EXTENSIONS["fbx"]

    @classmethod
    def series_extensions(cls, output_format: Optional[str] = None) -> Tuple[str, ...]:
        """Every extension a version series of *output_format* holds: the files
        it ships, the first its primary, then the forms its delivery had before.
        What its counter finds taken, and what a file picker naming an export
        after an existing file lists.

        Parameters:
            output_format: An :attr:`OUTPUT_EXTENSIONS` key (an unknown one is
                FBX); ``None``: every format's.
        """
        formats = tuple(cls.OUTPUT_EXTENSIONS) if output_format is None else (output_format,)
        found = []
        for token in formats:
            found += cls._output_extensions(token)
            found += cls._EARLIER_EXTENSIONS.get(token, ())
        return tuple(dict.fromkeys(found))

    @classmethod
    def _plain_counter(cls, template: str) -> str:
        """*template* with every counter field reduced to a bare ``{n}``."""
        import string

        out = []
        for literal, field, _spec, _conv in string.Formatter().parse(template):
            out.append(literal.replace("{", "{{").replace("}", "}}"))
            if field is not None:
                out.append("{" + cls.VERSION_TOKEN + "}")
        return "".join(out)

    # ------------------------------------------------------------ Export Scene
    #: The formats that carry animation: a file of one is written as the scene
    #: rests, as the Scene Exporter's is.
    ANIMATED_FORMATS: Tuple[str, ...] = ("fbx", "glb", "usd")

    @classmethod
    def write_scene(
        cls,
        host: Any,
        file_path: str,
        file_format: str,
        options: Mapping[str, Any],
        progress: Optional[Callable[..., Any]] = None,
        *,
        at_rest: Callable[[], Any],
    ) -> str:
        """The write behind each host's Export Scene (``EnvUtils.export_scene``):
        *file_path*'s folder made, then the file written by the method that *host*'s
        ``SCENE_WRITERS`` names for *file_format*.

        Parameters:
            host: What holds ``SCENE_WRITERS`` (format -> method name) and the methods,
                each called with *file_path*, *options* and *progress*.
            options: What the write includes. With ``include_animation`` a file of
                :attr:`ANIMATED_FORMATS` is written inside *at_rest*.
            progress: ``progress(text=...)``; ``None``: none is shown.
            at_rest: The host's context that poses the scene at its first frame.

        Returns:
            *file_path*.

        Raises:
            ValueError: *host* writes no *file_format*; the writer's own errors otherwise.
        """
        writer = host.SCENE_WRITERS.get(file_format)
        if writer is None:
            raise ValueError(
                f"Unknown export format {file_format!r}: expected one of {sorted(host.SCENE_WRITERS)}."
            )
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        moves = options.get("include_animation") and file_format in cls.ANIMATED_FORMATS
        with at_rest() if moves else contextlib.nullcontext():
            getattr(host, writer)(file_path, options, progress or (lambda *args, **kwargs: None))
        return file_path

    # ------------------------------------------------------------ run tables
    # The Scene Exporter's declarative tables, written ONCE for both DCC
    # managers. Each ``TaskManager`` is decorated with :meth:`scoped_tables`,
    # which hands it these lists scoped to the tasks and checks it actually
    # implements -- so the two pipelines cannot disagree on order or on what a
    # check reads, and a task one DCC has not ported is a visible, declared
    # gap (:meth:`unimplemented`) rather than a silently different table.

    #: Execution order for the export tasks -- the phases and the reasons a
    #: task sits where it does. A task not listed here runs after the listed
    #: ones, alphabetically (``TaskFactory._order_tasks``).
    TASK_ORDER: List[str] = [
        # Phase 1 -- Environment setup. The working unit only where a host's
        # writers follow it (RETIRED_UNITS_ROW): scoped away elsewhere.
        "set_workspace",
        "set_linear_unit",
        # Phase 2 -- Object filtering
        "ignore_groups",
        "exclude_hdr",
        # Phase 2.5 -- Name hygiene (before checks/sidecar record the names)
        "conform_shape_names",
        # Orig shapes behind their meshes, before anything reads the meshes.
        "repair_orig_shapes",
        # Reads the LOD groups of what the filters left, on every export
        # (armed by ExportRun.from_tasks with the LODs row's mode), after the
        # name hygiene: its plan holds paths a rename would leave stale. Most
        # Detailed Only takes the lower levels out of the set here.
        "prepare_lods",
        # Generate Missing: a LOD group for each eligible mesh, after the name
        # hygiene (its levels are named from the conformed names) and before
        # the material and animation phases, which then see the new levels.
        "generate_lods",
        # Phase 3 -- Material cleanup (reassign THEN resolve THEN relativize;
        # the texture-processing pair runs LAST: convert then optimize what
        # will actually ship, and their staged absolute paths must never be
        # seen by convert_to_relative_paths, which would copy them into the
        # project's texture folder).
        "reassign_duplicate_materials",
        "resolve_invalid_texture_paths",
        "convert_to_relative_paths",
        "convert_textures",
        "optimize_textures",
        # A name of its own for each map, on every export (armed by
        # ExportRun.from_tasks): last, so it reads the files that will ship.
        "name_textures_apart",
        # Phase 4 -- Animation (flatten THEN bake THEN optimize THEN snap/tie
        # THEN split THEN set range). Flatten first: smart_bake and the FBX
        # write must see the export-representable hierarchy.
        # set_bake_animation_range is LAST -- it owns the bake range, and it
        # can only honor its "never clip a declared take" rule once
        # apply_declared_takes has realized the takes it must cover.
        "flatten_sheared_chains",
        "smart_bake",
        "optimize_keys",
        "snap_keys_to_frame",
        "tie_all_keyframes",
        "export_data_node",
        "apply_declared_takes",
        "set_bake_animation_range",
    ]

    #: Tasks that change the export set -- the filters REMOVE nodes, the LOD
    #: generation ADDS levels -- so every check reading the export set is
    #: downstream of them.
    OBJECT_SET_TASKS: Tuple[str, ...] = (
        "ignore_groups",
        "exclude_hdr",
        "prepare_lods",
        "generate_lods",
    )
    #: Tasks that rewrite what a texture node points at -- which materials own
    #: it (reassign), where the path resolves (resolve/relativize) and what
    #: file is actually there (convert/optimize).
    TEXTURE_PATH_TASKS: Tuple[str, ...] = (
        "reassign_duplicate_materials",
        "resolve_invalid_texture_paths",
        "convert_to_relative_paths",
        "convert_textures",
        "optimize_textures",
        "name_textures_apart",
    )
    #: Tasks that edit anim curves. ``flatten_sheared_chains`` belongs here as
    #: well as in the hierarchy set: it re-wraps a chain's local matrices, and
    #: a sampled flatten writes keys.
    KEY_EDIT_TASKS: Tuple[str, ...] = (
        "flatten_sheared_chains",
        "smart_bake",
        "optimize_keys",
        "snap_keys_to_frame",
        "tie_all_keyframes",
    )

    #: For each check, the tasks whose execution can change its verdict --
    #: ``TaskFactory._schedule`` reads this to hoist each check above the
    #: tasks it does not read, so a gate that was always going to fail fails
    #: BEFORE the texture and animation phases have burned minutes on a
    #: deliverable that will not be written (and, for a check that depends on
    #: nothing enabled, before the scene is touched at all). ``TASK_ORDER``
    #: itself is never reordered: only the checks move.
    #:
    #: Adding a task means auditing this map. Over-declaring only costs an
    #: early abort; UNDER-declaring makes a check judge a scene the pipeline
    #: has not finished preparing, so when in doubt, declare the dependency.
    CHECK_DEPENDENCIES: Dict[str, Tuple[str, ...]] = {
        # --- General -----------------------------------------------------
        # Scans the scene's references; no task creates, imports or removes
        # one, so this is decidable before the first mutation.
        "check_referenced_objects": (),
        # Reads the destination files, which no task writes or touches -- and
        # the whole point is to fail before the pipeline spends anything.
        "check_output_writable": (),
        # Reads the scene time unit, but only once the export set is known to
        # carry keys at all -- which the filters can empty, and smart_bake can
        # fill (a constraint-driven node has no curves until it is baked).
        "check_framerate": OBJECT_SET_TASKS + ("smart_bake",),
        # --- Hierarchy & Naming ------------------------------------------
        # Its widest scope ("Connected & Animated") selects by INCOMING
        # transform connections -- which flatten cuts and smart_bake creates --
        # and a reparent silently number-suffixes a name that collides under
        # its new parent, so both hierarchy tasks move this verdict.
        "check_duplicate_names": OBJECT_SET_TASKS
        + ("conform_shape_names", "flatten_sheared_chains", "smart_bake"),
        "check_mangled_names": OBJECT_SET_TASKS
        + ("conform_shape_names", "flatten_sheared_chains"),
        # set_linear_unit (where a host has it) rescales every translate the
        # check reads against identity; flatten can bake a root's local
        # matrix away.
        "check_root_default_transforms": ("set_linear_unit",)
        + OBJECT_SET_TASKS
        + ("flatten_sheared_chains",),
        # flatten_sheared_chains exists to clear this one; smart_bake writes
        # the matrices it then samples.
        "check_sheared_local_transforms": OBJECT_SET_TASKS
        + ("flatten_sheared_chains", "smart_bake"),
        # Diffs the FULL export hierarchy against the sidecar baseline, so
        # every task that renames a node, re-parents one, or appends the
        # data_export carrier moves it.
        "check_hierarchy_vs_existing_fbx": OBJECT_SET_TASKS
        + (
            "conform_shape_names",
            "flatten_sheared_chains",
            "export_data_node",
            "apply_declared_takes",
        ),
        # --- Geometry ----------------------------------------------------
        # smart_bake bakes visibility, which is half of what this reads.
        "check_hidden_geometry": OBJECT_SET_TASKS + ("smart_bake",),
        "check_overlapping_duplicate_mesh": OBJECT_SET_TASKS,
        # The floor tolerance is in SCENE UNITS and the bbox is world-space:
        # set_linear_unit (where a host has it) rescales both sides,
        # smart_bake can move the object.
        "check_objects_below_floor": ("set_linear_unit",)
        + OBJECT_SET_TASKS
        + ("smart_bake",),
        # --- Materials & Paths -------------------------------------------
        # repair_orig_shapes clears the orig-shape half of what it reads.
        "check_default_materials": OBJECT_SET_TASKS
        + ("repair_orig_shapes", "reassign_duplicate_materials"),
        "check_duplicate_materials": OBJECT_SET_TASKS
        + ("reassign_duplicate_materials",),
        "check_material_compatibility": OBJECT_SET_TASKS + TEXTURE_PATH_TASKS,
        "check_texture_optimization": OBJECT_SET_TASKS + TEXTURE_PATH_TASKS,
        # set_workspace is what a relative texture path resolves AGAINST, so
        # both path gates read its result.
        "check_path_length": ("set_workspace",) + OBJECT_SET_TASKS + TEXTURE_PATH_TASKS,
        "check_valid_paths": ("set_workspace",) + OBJECT_SET_TASKS + TEXTURE_PATH_TASKS,
        "check_texture_file_size": OBJECT_SET_TASKS + TEXTURE_PATH_TASKS,
        # --- Animation ---------------------------------------------------
        "check_untied_keyframes": OBJECT_SET_TASKS + KEY_EDIT_TASKS,
        "check_floating_point_keys": OBJECT_SET_TASKS + KEY_EDIT_TASKS,
    }

    #: For each task, the check that verifies its work. The panels offer the
    #: task alone and :meth:`run_config` arms the check, with the task's value,
    #: whenever the task runs. That way, anything the fix could not repair (a
    #: locked node, a sheared chain with no clean ancestor) still stops the
    #: export, and a fix turned off takes its concern with it. The scheduler
    #: places each check after its task (:attr:`CHECK_DEPENDENCIES`).
    VERIFYING_CHECKS: Dict[str, str] = {
        "conform_shape_names": "check_mangled_names",
        "reassign_duplicate_materials": "check_duplicate_materials",
        "convert_textures": "check_material_compatibility",
        "optimize_textures": "check_texture_optimization",
        "flatten_sheared_chains": "check_sheared_local_transforms",
        "snap_keys_to_frame": "check_floating_point_keys",
        "tie_all_keyframes": "check_untied_keyframes",
    }
    #: Checks every panel run makes, with no row. These are preconditions with
    #: only one sensible answer, and Override Checks keeps them: a destination
    #: held open fails the write whatever else is overridden, and finding that
    #: out first costs milliseconds instead of the whole pipeline.
    ALWAYS_CHECKS: Tuple[str, ...] = ("check_output_writable",)
    #: The objectName the Animation Clips row saved its mode under (full /
    #: shots / both), retired 2026-11-05: every export ships the shots' takes
    #: (:meth:`ExportRun.from_tasks`), so a preset or a panel state still
    #: carrying it loads with the key ignored, said once
    #: (:meth:`retired_row_notes`, :meth:`retired_row_keys`).
    RETIRED_CLIPS_ROW = "animation_clips"
    #: The Check Geometry LOD Suffix row, retired 2026-11-10: every export reads
    #: the LOD groups (``prepare_lods``, armed by :meth:`ExportRun.from_tasks`)
    #: and lists what it finds, and the LODs row decides what ships, so a
    #: preset that turned the listing off is told so once.
    RETIRED_LOD_ROW = "check_geometry_lod_suffix"
    #: The Units row, retired 2026-12-09 on a host whose delivery is the same
    #: size in any working unit (its writers convert every length): a named
    #: setting that changes nothing delivered is not shown. A host whose
    #: writers follow the unit keeps the row and the task; a preset that chose
    #: a unit on a panel without it is told once (:meth:`retired_row_notes`).
    RETIRED_UNITS_ROW = "set_linear_unit"
    #: LODs -- what an export ships of the scene's LOD groups (``<base>`` with
    #: children ``<base>_LOD0..n``, :class:`pythontk.LodChain`). The value is the
    #: :attr:`ExportRun.lods` mode. APPEND-ONLY: the combo persists by index.
    LOD_OPTIONS: Dict[str, str] = {
        "As Authored": "authored",
        "Most Detailed Only": "lod0",
        "Generate Missing": "generate",
    }
    #: LOD Output -- whether the LOD groups Generate Missing makes stay in the
    #: scene, or are made for the write and removed after. The value is the
    #: :attr:`ExportRun.lod_write_back` mode; the Texture / Animation Output
    #: pattern.
    LOD_OUTPUT_OPTIONS: Dict[str, bool] = {
        "Export Copies (Scene Untouched)": False,
        "Scene (In Place)": True,
    }

    @classmethod
    def scoped_tables(cls, manager: type) -> type:
        """Class decorator: give *manager* the shared tables, scoped to it.

        ``manager.TASK_ORDER`` becomes :attr:`TASK_ORDER` without the tasks
        the class does not implement, and ``manager.CHECK_DEPENDENCIES``
        becomes :attr:`CHECK_DEPENDENCIES` for the checks it implements, each
        dependency list likewise scoped (a task that does not exist can never
        run, so it is not a barrier). What was dropped is what
        :meth:`unimplemented` reports.
        """
        manager.TASK_ORDER = cls.task_order(manager)
        implemented = set(manager.TASK_ORDER)
        manager.CHECK_DEPENDENCIES = {
            check: tuple(task for task in tasks if task in implemented)
            for check, tasks in cls.CHECK_DEPENDENCIES.items()
            if callable(getattr(manager, check, None))
        }
        return manager

    @classmethod
    def task_order(cls, manager: Any) -> List[str]:
        """:attr:`TASK_ORDER` scoped to the tasks *manager* implements."""
        return [t for t in cls.TASK_ORDER if callable(getattr(manager, t, None))]

    @classmethod
    def unimplemented(cls, manager: Any) -> Dict[str, List[str]]:
        """The shared tables' names *manager* has no method for.

        Returns:
            ``{"tasks": [...], "checks": [...]}`` in table order -- the parity
            gap a mirror declares (and its tests pin) rather than hides.
        """
        return {
            "tasks": [
                t for t in cls.TASK_ORDER if not callable(getattr(manager, t, None))
            ],
            "checks": [
                c
                for c in cls.CHECK_DEPENDENCIES
                if not callable(getattr(manager, c, None))
            ],
        }

    # --------------------------------------------------------- combo tables
    # ``{label: value}`` for the panels' combo rows -- presentation shared by
    # both DCCs, so a label edit lands in each. Every combo persists by INDEX,
    # so a sentinel stays where it is and a new choice APPENDS.

    #: Output Format -- what the run writes. Values are the ``output_format``
    #: tokens :class:`ExportRun` reads.
    OUTPUT_FORMATS: Dict[str, str] = {
        "FBX": "fbx",
        "GLB": "glb",
        "FBX + GLB": "fbx_glb",
        "USD": "usd",
    }
    #: Export Scope -- which objects the run starts from.
    EXPORT_MODE_OPTIONS: Dict[str, str] = {
        "All Scene Objects": "all",
        "All Visible Objects": "visible",
        "Selected Objects Only": "selected",
    }
    #: Texture Output -- do the texture-processing tasks modify the scene's
    #: textures, or stage copies for the export and restore the scene after?
    #: The value is the ``texture_write_back`` mode.
    TEXTURE_OUTPUT_OPTIONS: Dict[str, bool] = {
        "Export Copies (Scene Untouched)": False,
        "Scene Files (In Place)": True,
    }
    #: Animation Output -- the same question for the tasks that edit KEYS
    #: (the ``animation_write_back`` mode). Export Copies by default: an
    #: export is an act of publishing, and until this gate existed it silently
    #: rewrote the artist's curves.
    ANIMATION_OUTPUT_OPTIONS: Dict[str, bool] = {
        "Export Copies (Scene Untouched)": False,
        "Scene Keys (In Place)": True,
    }
    #: Longest-edge ceilings Optimize Textures offers -- the Map Converter's
    #: clamp choices, minus 256 (a scene export never wants that small).
    TEXTURE_MAX_SIZES: Tuple[int, ...] = (512, 1024, 2048, 4096, 8192)
    #: Bake Range -- ONE dial owning the FBX bake range. OFF is index 0 and
    #: the falsy sentinel (the run config drops the task).
    BAKE_RANGE_OPTIONS: Dict[str, Optional[str]] = {
        "OFF": None,
        "Auto (Shots → Keyframes)": "auto",
        "Keyframe Extent": "keys",
        "Scene Animation Range": "scene",
    }
    #: Check Hierarchy vs Existing FBX -- how much of a change since the last
    #: export the check lets through (``HierarchyBaseline.LEVELS``). Strict is
    #: position 1, where a preset keeps the old checkbox's ``true``.
    HIERARCHY_CHECK_OPTIONS: Dict[str, Optional[str]] = {
        "OFF": None,
        "Strict": "strict",
        "New Nodes Pass": "additions",
    }
    #: Duplicate Names -- how wide the check looks for two nodes of one name,
    #: narrowest first, each tier a superset of the one above it. The tiers
    #: answer "whose name is load-bearing downstream?": the file keeps the
    #: hierarchy, so a collision bites only where a consumer finds a node by its
    #: FLAT name (sockets, skeleton bones, the animation and metadata bound by
    #: node name). Plain groups collide harmlessly all the time, so they arrive
    #: only under the strictest choice.
    DUPLICATE_NAME_OPTIONS: Dict[str, Optional[str]] = {
        "OFF": None,
        "Locators": "locators",
        "Locators & Joints": "joints",
        "Connected & Animated": "connected",
        "All Export Objects": "all",
    }
    #: Rows whose widget changed type, by objectName: ``(old signal, new
    #: signal, {old value: new value})``. A panel's saved state keys each value
    #: ``<objectName>/<signal>`` (uitk's ``StateManager``), so the new widget
    #: would find nothing under its own signal and open at its default;
    #: ``SceneExporterBase.note_retired_panel_state`` moves the value once. A
    #: preset, keyed by objectName alone, loads as it stands. Check Hierarchy vs
    #: Existing FBX was a checkbox until 2026-11-25: its ``True`` is Strict's
    #: position, its ``False`` OFF's.
    RETYPED_ROWS: Dict[str, Tuple[str, str, Dict[Any, Any]]] = {
        "check_hierarchy_vs_existing_fbx": (
            "toggled",
            "currentIndexChanged",
            {
                False: list(HIERARCHY_CHECK_OPTIONS.values()).index(None),
                True: list(HIERARCHY_CHECK_OPTIONS.values()).index("strict"),
            },
        ),
    }
    #: Optimize Keys -- the pass switch and its aggressiveness in ONE combo.
    #: The SEMANTICS live in each DCC's ``AnimUtils.OPTIMIZE_LEVELS`` (one
    #: table, shared with SmartBake); these are the labels for them.
    OPTIMIZE_KEYS_OPTIONS: Dict[str, Optional[str]] = {
        "OFF": None,
        "Static Curves Only": "static",
        "Static + Flat Keys": "flat",
        "+ Simplify (lossy)": "simplify",
        "Reduce To Extremes": "extremes",
    }
    #: Secondary Map Size -- a LOWER longest-edge ceiling for the packed data
    #: maps (metallic-roughness / occlusion) of a GLB deliverable, under the
    #: primary ceiling Optimize Textures sets. Color keeps the primary (the
    #: perceptual detail), and so do normals (surface detail a resample
    #: visibly softens). 0 = the same ceiling as everything else. The value is
    #: the ``secondary_max_size`` mode.
    SECONDARY_MAX_SIZE_OPTIONS: Dict[str, int] = {
        "Same As Other Maps": 0,
        "Max 512": 512,
        "Max 1024": 1024,
        "Max 2048": 2048,
    }
    #: KTX2 UASTC RDO -- rate-distortion optimization for the GLB's UASTC
    #: (normal / data) encodes: the blocks are steered toward what Zstandard
    #: compresses at a controlled quality cost. Measured on a 4K production
    #: set: ORM packs -30% at lambda 1 (PSNR 50/44/48 dB), a noisy normal map
    #: -3.5%, encode 3-4x slower; normals are capped at 0.75 whatever the dial
    #: says (toktx's own guidance). The value is the ``uastc_rdo`` mode.
    UASTC_RDO_OPTIONS: Dict[str, float] = {
        "OFF": 0,
        "Light (lambda 0.5)": 0.5,
        "Standard (lambda 1)": 1.0,
        "Strong (lambda 2)": 2.0,
    }
    #: GLB Key Tolerance -- the GLB half of Optimize Keys. FBX2glTF bakes a
    #: key on every frame, so the DCC-side optimization never reaches the
    #: deliverable; its clips are reduced to this bound instead (the motion
    #: needs ~7% of the keys). The value is the ``glb_key_tolerance`` mode:
    #: the deviation any original sample may show, in scene units (meters)
    #: for translation / scale and quaternion components for rotation --
    #: 1e-4 is 0.1 mm / 0.006 degrees. Inert while Optimize Keys is OFF.
    GLB_KEY_REDUCTION_OPTIONS: Dict[str, float] = {
        "Keep Every Key": 0,
        "Within 1e-6 (near-exact)": 1e-6,
        "Within 1e-4 (0.1 mm)": 1e-4,
        "Within 1e-3 (1 mm)": 1e-3,
    }
    #: The Baked Reflections row, retired 2026-10-19: each value a saved preset
    #: may still hold for it -- the label the row persisted (``restore_by``
    #: text) or the token a hand-edited template carries, lower-cased -- and the
    #: level it published. Read by :meth:`retired_row_notes` alone, to say what
    #: an older preset's choice becomes: the deliverable reflects at the
    #: lighting recipe's own level (its own reflection probe whole).
    _RETIRED_REFLECTION_LEVELS: Dict[str, float] = {
        "off (pure bake)": 0.0,
        "off": 0.0,
        "quarter": 0.25,
        "half": 0.5,
        "full": 1.0,
    }

    @classmethod
    def optimize_textures_options(cls) -> Dict[str, Any]:
        """Optimize Textures -- the pass switch and its size dial in ONE combo.

        Falsy 0 = OFF (the run config drops the task), True = optimize without
        resampling, an int = optimize + hard pixel ceiling, and the
        ``MapOptimizer.SIZE_CLAMP_TEMPLATE`` sentinel = optimize + enforce the
        selected template's own budget. OFF is index 0 and the sentinel LAST.
        """
        from pythontk.core_utils.engines.textures.map_optimizer import MapOptimizer

        return {
            "OFF": 0,
            "Optimize": True,
            **{f"Optimize + Max {s}": s for s in cls.TEXTURE_MAX_SIZES},
            "Optimize + Template Budget": MapOptimizer.SIZE_CLAMP_TEMPLATE,
        }

    @classmethod
    def texture_file_type_options(cls) -> Dict[str, Any]:
        """Texture File Type -- the container dial for EVERY texture the export
        ships (scene/FBX maps and a GLB's embedded copies alike).

        Built from the shared registry so a container added to ``ImgUtils``
        appears here and in the Map Converter's own Format menu without an
        edit, plus the two delivery-only entries a GLB deliverable can carry:
        KTX2 alone, and KTX2 + a core-readable twin of each map
        (:attr:`ExportRun.KTX2_WITH_FALLBACK`). "Original" is index 0 and the
        falsy sentinel: a TEMPLATE contract, so never insert above it.
        """
        from pythontk.core_utils.engines.textures.output_template import (
            OutputTemplates,
        )

        return {
            **dict(
                OutputTemplates.format_choices(sentinel="Original", sentinel_first=True)
            ),
            "KTX2": "ktx2",
            "KTX2 + PNG/JPEG": ExportRun.KTX2_WITH_FALLBACK,
        }

    #: The Scene Exporter rows that decide a GLB deliverable's images, in panel
    #: order: each row's key in the export button's dict -> its label.
    GLB_TEXTURE_ROWS: Dict[str, str] = {
        "texture_file_type": "Texture File Type",
        "optimize_textures": "Optimize Textures",
        "secondary_max_size": "Secondary Map Size",
        "uastc_rdo": "KTX2 RDO",
    }
    #: The rows that decide the lighting recipe it publishes: none since
    #: 2026-10-19, when the one row (Baked Reflections) retired. The deliverable
    #: publishes the recipe's own lighting. Kept, empty, for a published extapps
    #: that still builds a Lighting section from it (an empty table builds none).
    GLB_LIGHTING_ROWS: Dict[str, str] = {}
    #: Every row that decides a GLB deliverable. A producer that makes the GLB
    #: and nothing else -- the WebXR preview -- offers exactly these
    #: (:meth:`glb_options`) and resolves them through :meth:`ExportRun.for_glb`,
    #: so a setting there is the same setting here and the two build the same
    #: texture pass from it.
    GLB_ROWS: Dict[str, str] = {**GLB_TEXTURE_ROWS, **GLB_LIGHTING_ROWS}

    @classmethod
    def glb_options(cls) -> Dict[str, Dict[str, Any]]:
        """``{row key: {label: value}}`` for :attr:`GLB_ROWS`, as a producer
        that makes the GLB alone offers them.

        The Scene Exporter's own tables -- same labels, same values, same
        order, so a choice in one panel is found under the same name in the
        other -- minus the entries such a producer cannot honor, because a
        row offering what the push will not do is a row that lies:

        - **Texture File Type** keeps Original and the containers a GLB can
          carry (:attr:`MeshConvert.GLB_IMAGE_FORMATS`, plus KTX2 with its
          twin). A scene-side type (TGA, EXR ...) only ever means Original
          inside a GLB.
        - **Optimize Textures** drops Template Budget. The budget is the
          export's Texture Template row's, and that row re-authors the
          materials -- export work a GLB-only producer does not do. Pick the
          template's ceiling instead.

        Every other row is offered whole.
        """
        from pythontk.core_utils.engines.textures.map_optimizer import MapOptimizer
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        carried = set(MeshConvert.GLB_IMAGE_FORMATS) | {ExportRun.KTX2_WITH_FALLBACK}
        return {
            "texture_file_type": {
                label: value
                for label, value in cls.texture_file_type_options().items()
                if not value or value in carried
            },
            "optimize_textures": {
                label: value
                for label, value in cls.optimize_textures_options().items()
                if value != MapOptimizer.SIZE_CLAMP_TEMPLATE
            },
            "secondary_max_size": dict(cls.SECONDARY_MAX_SIZE_OPTIONS),
            "uastc_rdo": dict(cls.UASTC_RDO_OPTIONS),
        }

    @classmethod
    def glb_defaults(cls) -> Dict[str, Any]:
        """``{row key: value}`` -- where each :attr:`GLB_ROWS` row starts for a
        producer that makes the GLB alone, and what a row it leaves out is
        (:meth:`ExportRun.for_glb`).

        Index 0 of its table, the Scene Exporter's off state, but the
        container: a GLB made alone is a push to a browser, so it starts in the
        web's (:attr:`MeshConvert.WEB_DELIVERY_FORMAT`, small on the wire),
        where an export starts at Original, a file any importer reads. The
        row says which, in both panels."""
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        return {
            **{row: next(iter(table.values())) for row, table in cls.glb_options().items()},
            "texture_file_type": MeshConvert.WEB_DELIVERY_FORMAT.lower(),
        }

    @classmethod
    def frame_rate_options(cls) -> Dict[str, Optional[str]]:
        """Frame Rate check -- every ``VidUtils.FRAME_RATES`` entry labeled
        with its fps, behind an OFF sentinel."""
        from pythontk.iter_utils._iter_utils import IterUtils
        from pythontk.vid_utils._vid_utils import VidUtils

        rates = IterUtils.insert_into_dict(VidUtils.FRAME_RATES, "OFF", None)
        return {
            (
                f"{k}"
                if v is None
                else (
                    f"{v:g} fps" if any(c.isdigit() for c in k) else f"{k} ({v:g} fps)"
                )
            ): (k if v is not None else None)
            for k, v in rates.items()
        }


@dataclass(frozen=True)
class ExportRun:
    """The modes of ONE Scene Exporter run, decided before its pipeline runs.

    Both DCC exporters pop every UI-only setting out of the ``tasks`` dict
    their export button hands them (:meth:`from_tasks`), resolve the output
    path, and hand the result to their task manager (``TaskManager.begin_run``)
    -- the one per-run reset. Tasks and checks then read ``self.run.<mode>``;
    nothing writes a mode mid-run (the object is frozen), and a reader never
    needs a ``getattr`` default because every mode is declared here with the
    value a run that never named it has.

    The three modes derived from dispatched tasks (:meth:`with_tasks`) are
    re-read by ``TaskManager.run_tasks`` off the FULL task dict, so a caller
    that drives the manager directly gets them too -- and an override that
    resumes a subset of tasks never re-derives them from that subset.
    """

    #: The file the run writes (``.fbx``, or ``.usdz``); a GLB-only run names
    #: its temp FBX after it. Empty until an exporter resolves one, which is
    #: what a manager driven directly reads.
    export_path: str = ""
    #: An :attr:`OUTPUT_FORMATS` token.
    output_format: str = "fbx"
    #: The Texture File Type dial -- the container every texture the export
    #: ships is written in (each destination clamps what it cannot carry).
    #: None is "Original".
    texture_file_type: Optional[str] = None
    #: KTX2 + a core-readable PNG/JPEG twin of every map in the GLB.
    ktx2_fallback: bool = False
    #: Texture Output: True writes the texture passes back over the scene's
    #: own files; False stages copies for the write and restores the scene.
    texture_write_back: bool = False
    #: Animation Output: True leaves the key edits in the scene; False captures
    #: the curves and restores them after the write.
    animation_write_back: bool = False
    #: The Optimize Textures size dial: None/0 = never resample, an int pixel
    #: ceiling, or ``MapOptimizer.SIZE_CLAMP_TEMPLATE``.
    texture_max_size: Any = None
    #: The texture template the passes convert to (the Texture Template combo,
    #: or the optimize row's own template), None for "as authored".
    texture_template: Optional[str] = None
    #: Whether the optimize_textures task runs this pass -- read by the GLB
    #: half after the pipeline, so it is a mode as well as a task.
    optimize_textures: bool = False
    #: The Optimize Keys level the run asked for, handed to smart_bake so it
    #: optimizes its own output at the same level (derived: :meth:`with_tasks`).
    optimize_keys_level: Any = False
    #: Whether convert_to_relative_paths runs, so a write-back texture
    #: conversion relativizes what it rewired (derived: :meth:`with_tasks`).
    relative_paths: bool = False
    #: The write splits the scene's declared takes, one per shot: the
    #: ``apply_declared_takes`` task runs, which :meth:`from_tasks` arms on
    #: every FBX write (derived: :meth:`with_tasks`). Whether the scene
    #: declares any takes is the DCC's read, off its shot store.
    splits_takes: bool = False
    #: The Bake Range row's own value (``auto`` / ``keys`` / ``scene``, the
    #: ``True`` a pre-combo preset stored, or ``None`` for OFF), unresolved:
    #: the range is set last, and a DCC that must plan the write before
    #: then -- the range it bakes, which the bracket's producers read (a
    #: shotless file's audio cues count from where its one take starts) --
    #: reads the row
    #: from here (derived: :meth:`with_tasks`).
    bake_range_mode: Any = None
    #: The Output Filename carried a version counter, so the sidecar routes
    #: through the base stem and a series shares one manifest.
    versioned: bool = False
    #: The Verify The Written File row: re-open the deliverables after the
    #: write and run the file-level gates.
    verify_deliverables: bool = False
    #: The Exclude Rig Helpers row: the written file -- an FBX, and so the GLB
    #: built from it, or a USD layer -- drops the apparatus of the rig it baked
    #: (the DCC's census, removed by ``FbxMedia.drop_apparatus`` or
    #: ``UsdDelivery.drop_apparatus``; or the writer's own deform-only mode).
    drop_rig_apparatus: bool = False
    #: The Exclude Audio row: no deliverable carries the scene's audio -- its
    #: ``audio`` record (:attr:`excluded_records`), so none of the sounds the
    #: FBX's dependency pass embeds from the record's cues, nor any audio a
    #: host's writer adds of its own (each host turns that off). The scene
    #: keeps its tracks and its record.
    exclude_audio: bool = False
    #: The Export Scene Data Node row, off: no deliverable holds the scene's
    #: records. They are published all the same, since what they state reaches
    #: the file's own terms (its materials, takes, sounds and presence), and
    #: each finished file then lets go of them: an FBX and a GLB as it is
    #: placed (``MeshConvert.drop_records``), a USD as it is packaged
    #: (``UsdDelivery.package``'s *plain*). Every importer builds the format's
    #: scene alone.
    plain: bool = False
    #: The LODs row (:attr:`ExportProfile.LOD_OPTIONS`): ``"authored"`` ships
    #: each LOD group as one, ``"lod0"`` its most detailed level alone,
    #: ``"generate"`` authored groups as authored and a generated group for
    #: each eligible mesh. Handed to ``prepare_lods``, which :meth:`from_tasks`
    #: arms on every export (and ``generate_lods`` for ``"generate"``).
    lods: str = "authored"
    #: LOD Output (:attr:`ExportProfile.LOD_OUTPUT_OPTIONS`): True leaves the
    #: groups Generate Missing made in the scene; False removes them after the
    #: write.
    lod_write_back: bool = False
    #: Secondary Map Size: a lower pixel ceiling for a GLB's packed data maps
    #: (:attr:`ExportProfile.SECONDARY_MAX_SIZE_OPTIONS`); None is "the same
    #: as Optimize Textures".
    secondary_max_size: Optional[int] = None
    #: KTX2 UASTC RDO lambda for the GLB's UASTC encodes
    #: (:attr:`ExportProfile.UASTC_RDO_OPTIONS`); None is off.
    uastc_rdo: Optional[float] = None
    #: GLB Key Tolerance: the deviation bound for the deliverable's key reduction
    #: (:attr:`ExportProfile.GLB_KEY_REDUCTION_OPTIONS`); None is off.
    glb_key_tolerance: Optional[float] = None

    #: The ``output_format`` tokens a run accepts.
    OUTPUT_FORMATS: ClassVar[Tuple[str, ...]] = ("fbx", "glb", "fbx_glb", "usd")
    #: The :attr:`lods` modes a run accepts: the convention's own
    #: (:attr:`LodChain.MODES`), which :attr:`ExportProfile.LOD_OPTIONS` labels.
    LOD_MODES: ClassVar[Tuple[str, ...]] = LodChain.MODES
    #: Texture File Type token for KTX2 PLUS a core-readable PNG/JPEG twin of
    #: every map. :meth:`from_tasks` parses it into the ``ktx2`` container and
    #: the :attr:`ktx2_fallback` flag, so no other consumer ever compares it.
    KTX2_WITH_FALLBACK: ClassVar[str] = "ktx2+fallback"
    #: The FBX-side key hygiene a GLB-only run drops: the FBX is then a temp
    #: intermediate FBX2glTF resamples on every frame, so nothing these do
    #: reaches the deliverable (Optimize Keys reaches it as the GLB key
    #: reduction instead), and Optimize Keys alone costs minutes of a
    #: production run.
    FBX_KEY_HYGIENE: ClassVar[Tuple[str, ...]] = (
        "optimize_keys",
        "snap_keys_to_frame",
        "tie_all_keyframes",
        "check_floating_point_keys",
        "check_untied_keyframes",
    )
    #: The ``tasks`` keys that are modes, not tasks -- what :meth:`from_tasks`
    #: pops (legacy spellings included) so none reaches the dispatcher as an
    #: unknown task. ``version`` is the removed Version pattern, popped to be
    #: refused by name (:meth:`from_tasks`).
    MODE_KEYS: ClassVar[Tuple[str, ...]] = (
        "version",
        "output_format",
        "create_glb",
        "texture_file_type",
        "glb_texture_format",
        "glb_optimize_textures",
        "texture_write_back",
        "optimize_textures_write_back",
        "animation_write_back",
        "verify_deliverables",
        "drop_rig_apparatus",
        "exclude_audio",
        "lods",
        "lod_write_back",
        "texture_max_size",
        "secondary_max_size",
        "uastc_rdo",
        "glb_key_tolerance",
        "baked_reflections",
    )

    @staticmethod
    def _dial(value: Any, cast: type) -> Any:
        """A numeric dial's value, or None when it is off (falsy / unreadable)."""
        try:
            number = cast(value) if value else None
        except (TypeError, ValueError):
            return None
        return number or None

    @property
    def glb_only(self) -> bool:
        """The GLB is the deliverable; the FBX is a temp intermediate."""
        return self.output_format == "glb"

    @property
    def create_glb(self) -> bool:
        """A ``.glb`` is written this run (alone, or beside the FBX)."""
        return self.output_format in ("glb", "fbx_glb")

    @property
    def usd(self) -> bool:
        """The deliverable is a USD package (``.usdz``)."""
        return self.output_format == "usd"

    @property
    def excluded_records(self) -> FrozenSet[str]:
        """The scene records this run's deliverables carry none of, by key:
        what each host's publish hands ``ExportContext.excluded`` -- the
        ``audio`` record under :attr:`exclude_audio`, and under :attr:`plain`
        the ``lightmaps``: no format has a term for a bake, and a material
        keeps the occlusion map its bake would stand for."""
        if not (self.exclude_audio or self.plain):
            return frozenset()
        from pythontk.core_utils.engines.scene_export.scene_records import (
            SceneRecords,
        )

        left = ((self.exclude_audio, SceneRecords.AUDIO), (self.plain, SceneRecords.LIGHTMAPS))
        return frozenset(spec.key for out, spec in left if out)

    @property
    def rendering(self) -> Dict[str, Dict[str, Any]]:
        """This run's choices over the lighting recipe its deliverables publish.

        ``{section: {field: value}}`` for ``HandoffRecord.rendering_policy`` --
        what every deliverable's handoff publishes: an ``ExportContext``
        stamps it on the FBX's, and the GLB's is read off that FBX. Empty --
        the policy's own values -- since the one lighting row (Baked
        Reflections) retired.
        """
        return {}

    def replace(self, **changes: Any) -> "ExportRun":
        """A copy with *changes* applied (``dataclasses.replace``)."""
        return dataclasses.replace(self, **changes)

    def with_tasks(self, tasks: Mapping[str, Any]) -> "ExportRun":
        """A copy carrying the modes derived from the dispatched *tasks*.

        ``optimize_keys_level`` is the Optimize Keys row's own value, passed
        through unresolved (each DCC's SmartBake resolves the token against
        its ``AnimUtils.OPTIMIZE_LEVELS``, so there is one table); a
        write-back texture conversion relativizes its rewired paths only when
        ``convert_to_relative_paths`` is on; ``splits_takes`` is whether the
        take split (``apply_declared_takes``) runs.
        """
        return self.replace(
            optimize_keys_level=tasks.get("optimize_keys", False),
            relative_paths=bool(tasks.get("convert_to_relative_paths", False)),
            splits_takes=bool(tasks.get("apply_declared_takes")),
            bake_range_mode=tasks.get("set_bake_animation_range"),
        )

    # ------------------------------------------------------------ GLB half
    def glb_max_size(self, logger: Any = None) -> int:
        """The Optimize Textures ceiling as pixels, ``0`` for none.

        The size dial speaks the optimizer's richer rule -- a ceiling, or the
        template's budget (:meth:`MapOptimizer.resolve_size_clamp`) -- while a
        GLB's texture pass takes pixels, so the budget sentinel is resolved to
        the template's own ``max_size`` here. ``0`` is "never resample", which
        is also what the sentinel yields with no (or an unbudgeted) template:
        the same no-op the scene maps' pass reports. Independent of whether
        the pass runs -- :meth:`glb_texture_params` applies that gate -- so the
        size check can still name the ceiling a run used.

        Parameters:
            logger: Warned when the dial holds something unreadable.
        """
        from pythontk.core_utils.engines.textures.map_optimizer import MapOptimizer
        from pythontk.core_utils.engines.textures.output_template import (
            OutputTemplates,
        )

        clamp = MapOptimizer.resolve_size_clamp(
            self.texture_max_size, self.texture_template, logger=logger
        )
        if clamp.get("enforce_budget"):
            return int(OutputTemplates.budget(self.texture_template).max_size or 0)
        return int(clamp.get("max_size") or 0)

    def glb_texture_params(self, logger: Any = None) -> Dict[str, Any]:
        """``optimize_glb_textures`` kwargs for this run's GLB.

        The GLB half of the texture rows, resolved against
        :meth:`MeshConvert.web_delivery_texture_params`, the one definition of
        what a web deliverable's textures are. Every producer of a GLB calls
        this -- both Scene Exporters and the WebXR preview -- so the same rows
        make the same texture pass; before 2026-09-21 each exporter carried its own
        copy and the preview none, and the preview downsized every push to the
        web ceiling whatever the export was set to. Each row *overrides* the
        policy; none restates it:

        - **Container** -- Texture File Type, when it names something a GLB can
          carry (:attr:`MeshConvert.GLB_IMAGE_FORMATS`). Original names none:
          each image keeps the container it has
          (:attr:`MeshConvert.ORIGINAL_IMAGE_FORMAT`), glTF's own PNG and JPEG
          from a scene, so the untouched row delivers a file any importer
          reads. A scene-side type (TGA, EXR) is the scene's maps', never a
          GLB's, and means Original here. ``KTX2 + PNG/JPEG`` is the KTX2
          container plus :attr:`ktx2_fallback`.
        - **Ceiling** -- Optimize Textures (:meth:`glb_max_size`), the same size
          rule every scene map goes through. OFF sets no ceiling: the row says
          no optimization, so nothing is resampled to fit one, whatever size
          the dial last held (until 2026-09-21 OFF took the web ceiling, a
          resize under a row reading "no resize"). With the pass on, a row
          naming no ceiling -- a plain Optimize, a template with no budget --
          takes the policy's.
        - **Secondary Map Size / KTX2 RDO** -- the two GLB-only rows, as given,
          whatever Optimize Textures says: a data-map cap is a choice of its
          own, so under OFF it is the one thing that still resamples (besides
          the power-of-two edges a KTX2 container needs).

        Every part passes ``None`` for an unset row, which the policy answers,
        rather than a falsy value it would read as a decision -- except OFF's
        ceiling, which IS the decision ``0`` spells: "keep every pixel".

        Parameters:
            logger: Told when a container is not one a GLB can carry.
        """
        from pythontk.file_utils.mesh_convert._mesh_convert import MeshConvert

        file_type = (self.texture_file_type or "").lower().lstrip(".")
        carrier = file_type if file_type in MeshConvert.GLB_IMAGE_FORMATS else ""
        if file_type and not carrier and logger is not None:
            logger.info(
                f"GLB textures: {file_type.upper()} is not a container a GLB can "
                "carry, so each of its images keeps the one it has."
            )
        # OFF keeps every pixel (0); with the pass on, no ceiling named is None.
        ceiling = (self.glb_max_size(logger) or None) if self.optimize_textures else 0
        return MeshConvert.web_delivery_texture_params(
            image_format=carrier or MeshConvert.ORIGINAL_IMAGE_FORMAT,
            max_size=ceiling,
            ktx2_fallback=self.ktx2_fallback or None,
            secondary_max_size=self.secondary_max_size or None,
            uastc_rdo=self.uastc_rdo or None,
        )

    @classmethod
    def from_tasks(
        cls,
        tasks: Optional[Mapping[str, Any]],
        texture_file_types: Iterable[Any] = (),
    ) -> Tuple["ExportRun", Dict[str, Any], List[Tuple[str, str]]]:
        """Pop the per-run modes out of a ``perform_export`` *tasks* dict.

        The one copy of the rule both DCC exporters applied inline: the
        output format (a legacy ``create_glb`` flag maps to ``fbx_glb``; the
        format wins when both are present), the Texture File Type (a legacy
        ``glb_texture_format`` is read when the new key is absent; the
        redundant ``glb_optimize_textures`` flag is dropped; the KTX2 +
        fallback token becomes ``ktx2`` plus :attr:`ktx2_fallback`; KTX2
        without a GLB to carry it is inert), the two write-back flags (a
        preset saved before the rename carries
        ``optimize_textures_write_back``), the verification row, the rig-helper
        row (inert on a USD run, with a note), the audio row, the data node
        row turned off (:attr:`plain`; its task stays armed), the size
        dial and the three GLB optimization dials (secondary map size, UASTC
        RDO, key reduction -- each None when off; the key reduction rides
        Optimize Keys and is inert without it). The retired Baked Reflections
        row, which a saved preset or template may still carry, is dropped with
        a note: the deliverable publishes the recipe's own level. A ``version`` key (the
        Version pattern, removed in 0.19.0) is an ``"error"`` note naming the
        counter that replaces it. A GLB-only format drops
        :attr:`FBX_KEY_HYGIENE` with a note: the FBX is then a temp
        intermediate the converter resamples per frame. ``optimize_textures``
        and ``convert_textures`` are READ, not
        popped -- they are real tasks -- for the template and the pass flag
        the GLB half resolves after the pipeline.

        Parameters:
            tasks: The export button's dict. Not modified.
            texture_file_types: The tokens the Texture File Type dial offers
                (:meth:`ExportProfile.texture_file_type_options` values); a
                value outside them is a config error. Empty skips the gate.

        Returns:
            ``(run, tasks, notes)`` -- the run (``export_path`` and
            ``versioned`` still unset: the exporter resolves the path), the
            tasks dict with every mode key removed, and ``[(level, message)]``
            for the exporter's logger (``"error"`` means the run must not
            proceed; the exporter reports and aborts).
        """
        tasks = dict(tasks or {})
        notes: List[Tuple[str, str]] = []

        if tasks.pop("version", ""):
            # Removed in 0.19.0 (retired 2026-09-23). A caller still sending
            # it asked for a versioned name; writing the unversioned one
            # instead would land a file nobody asked for, so the run stops
            # and says what replaces it.
            notes.append(
                (
                    "error",
                    "Export aborted: tasks['version'] was removed in pythontk "
                    "0.19.0 -- write a {n} counter into the Output Filename "
                    "instead, e.g. '*_v{n:03d}'.",
                )
            )
        output_format = str(tasks.pop("output_format", "") or "").lower()
        if not output_format:
            output_format = "fbx_glb" if tasks.pop("create_glb", False) else "fbx"
        else:
            tasks.pop("create_glb", None)  # the format wins over a legacy flag
        if output_format not in cls.OUTPUT_FORMATS:
            notes.append(
                (
                    "warning",
                    f"Unknown output_format {output_format!r} (expected one of "
                    f"{', '.join(cls.OUTPUT_FORMATS)}); exporting FBX.",
                )
            )
            output_format = "fbx"
        create_glb = output_format in ("glb", "fbx_glb")

        texture_file_type = str(tasks.pop("texture_file_type", "") or "").lower()
        legacy_glb_format = str(tasks.pop("glb_texture_format", "") or "").lower()
        tasks.pop("glb_optimize_textures", None)  # redundant: Optimize Textures
        if not texture_file_type and legacy_glb_format:
            texture_file_type = legacy_glb_format
            notes.append(
                (
                    "debug",
                    f"Legacy 'glb_texture_format' {legacy_glb_format!r} read as "
                    "'texture_file_type'.",
                )
            )
        texture_file_type = texture_file_type.lstrip(".") or None
        known = {str(t).lower().lstrip(".") for t in texture_file_types if t}
        if texture_file_type and known and texture_file_type not in known:
            # A hand-edited template / headless caller can send anything; an
            # unknown value is a config error and aborts loudly -- discovered
            # at encode time it would fail per-image and ship an effectively
            # unencoded texture set behind warning noise.
            notes.append(
                (
                    "error",
                    f"Export aborted: unknown texture_file_type "
                    f"{texture_file_type!r} (expected one of "
                    f"{', '.join(sorted(known))}, or empty for Original).",
                )
            )
        ktx2_fallback = texture_file_type == cls.KTX2_WITH_FALLBACK
        if ktx2_fallback:
            texture_file_type = "ktx2"
        if texture_file_type == "ktx2" and not create_glb:
            # KTX2 is a delivery-only container: no scene texture node or FBX
            # importer reads it, so with no GLB to carry it the choice has
            # nowhere to land. Inert, not an error.
            notes.append(
                (
                    "info",
                    "Texture File Type 'KTX2' ignored: it can only ship inside "
                    "a GLB, and the output format produces none.",
                )
            )
            texture_file_type, ktx2_fallback = None, False

        write_back = tasks.pop("texture_write_back", None)
        if write_back is None:
            write_back = tasks.pop("optimize_textures_write_back", False)
        else:
            tasks.pop("optimize_textures_write_back", None)  # new key wins

        optimize = tasks.get("optimize_textures")
        template = tasks.get("convert_textures")
        # GLB Key Tolerance rides Optimize Keys: the converter resamples every
        # frame, so the DCC-side optimization never reaches the GLB and the
        # tolerance is the GLB half of ONE choice. Read BEFORE the GLB-only
        # gate below pops the task.
        key_tolerance = cls._dial(tasks.pop("glb_key_tolerance", None), float)
        if key_tolerance and not tasks.get("optimize_keys"):
            notes.append(
                (
                    "info",
                    "GLB Key Tolerance ignored: it rides Optimize Keys, which is "
                    "OFF -- the deliverable keeps the converter's per-frame keys.",
                )
            )
            key_tolerance = None
        if tasks.pop("baked_reflections", None) not in (None, ""):
            notes.append(
                (
                    "info",
                    "Baked Reflections ignored: the row is retired, and the "
                    "deliverable reflects at the lighting recipe's own level "
                    "(its own reflection probe whole, where it carries one).",
                )
            )
        # One form: every FBX write splits the scene's shots into one take
        # each (a scene with none ships one whole-timeline take). The Animation
        # Clips row (full / shots / both) retired 2026-11-05; a preset or a
        # headless caller still naming a mode has it ignored, said once.
        clips = tasks.get("apply_declared_takes", True)
        if clips is not True:
            notes.append(
                (
                    "info",
                    f"Animation Clips {clips!r} ignored: the row is retired, and "
                    "every export ships the takes the shots hold (one "
                    "whole-timeline take when the scene has no shots).",
                )
            )
        if output_format == "usd":
            tasks.pop("apply_declared_takes", None)  # a USD layer has no takes
        else:
            tasks["apply_declared_takes"] = True
        # Read, not popped: a real task, which a plain run needs too. Absent is
        # no choice: a headless caller's run is as it was.
        plain = not tasks.get("export_data_node", True)
        if plain:
            tasks["export_data_node"] = True
        drop_rig_apparatus = bool(tasks.pop("drop_rig_apparatus", False))
        # Every export reads its LOD groups -- the listing the retired Check
        # Geometry LOD Suffix row gave, and what Most Detailed Only drops --
        # so the task is armed with the mode, as the take split is above.
        lods = tasks.pop("lods", None) or "authored"
        if lods not in cls.LOD_MODES:
            notes.append(
                (
                    "warning",
                    f"LODs {lods!r} unknown (one of {', '.join(cls.LOD_MODES)}): "
                    "shipping each LOD group as authored.",
                )
            )
            lods = "authored"
        tasks["prepare_lods"] = lods
        # Every deliverable knows its maps by file name, so every export gives
        # two different maps of one name a name each.
        tasks["name_textures_apart"] = True
        if lods == "generate":
            tasks["generate_lods"] = True
        else:
            tasks.pop("generate_lods", None)
        if output_format == "glb":
            skipped = [key for key in cls.FBX_KEY_HYGIENE if tasks.pop(key, None)]
            if skipped:
                notes.append(
                    (
                        "info",
                        f"GLB only: {', '.join(skipped)} skipped -- the FBX is a "
                        "temp intermediate the converter resamples on every "
                        "frame, so its key hygiene never reaches the "
                        "deliverable; Optimize Keys reaches it as the GLB key "
                        "reduction instead.",
                    )
                )
        run = cls(
            output_format=output_format,
            texture_file_type=texture_file_type,
            ktx2_fallback=ktx2_fallback,
            texture_write_back=bool(write_back),
            animation_write_back=bool(tasks.pop("animation_write_back", False)),
            texture_max_size=tasks.pop("texture_max_size", None),
            secondary_max_size=cls._dial(tasks.pop("secondary_max_size", None), int),
            uastc_rdo=cls._dial(tasks.pop("uastc_rdo", None), float),
            glb_key_tolerance=key_tolerance,
            texture_template=(
                template
                if isinstance(template, str)
                else (optimize if isinstance(optimize, str) else None)
            ),
            optimize_textures=bool(optimize),
            verify_deliverables=bool(tasks.pop("verify_deliverables", False)),
            drop_rig_apparatus=drop_rig_apparatus,
            exclude_audio=bool(tasks.pop("exclude_audio", False)),
            plain=plain,
            lods=lods,
            lod_write_back=bool(tasks.pop("lod_write_back", False)),
        )
        return run.with_tasks(tasks), tasks, notes

    @classmethod
    def for_glb(
        cls, values: Mapping[str, Any]
    ) -> Tuple["ExportRun", List[Tuple[str, str]]]:
        """A GLB-only run carrying the Scene Exporter's GLB rows and no other.

        For a producer that makes the GLB without the rest of an export -- the
        WebXR preview. *values* is keyed like :attr:`ExportProfile.GLB_ROWS`,
        each row's value exactly as its combo holds it (Optimize Textures'
        folded value included, taken apart by
        :meth:`ExportProfile.optimize_textures_tasks` as the export button does),
        and read through :meth:`from_tasks` -- the parse both exporters use --
        so :meth:`glb_texture_params` and :attr:`rendering` answer the preview
        and the export alike. An absent row, or one given as ``None``, is the
        row where such a producer starts it (:meth:`ExportProfile.glb_defaults`);
        Original is the Texture File Type row's own value, ``""``.

        This is a one-way street on purpose: the preview reads the exporter's
        rules, and nothing an export needs is ever read back from a preview.

        Parameters:
            values: ``{row key: combo value}``.

        Returns:
            ``(run, notes)`` -- notes as :meth:`from_tasks` gives them, plus a
            warning naming any key that is not a GLB row (a misspelt one would
            otherwise leave its setting at the default with nothing saying
            why). An ``"error"`` note means the values cannot be honored.
        """
        values = {
            **ExportProfile.glb_defaults(),
            **{row: v for row, v in (values or {}).items() if v is not None},
        }
        unknown = sorted(set(values) - set(ExportProfile.GLB_ROWS))
        notes: List[Tuple[str, str]] = []
        if unknown:
            notes.append(
                (
                    "warning",
                    f"Unknown GLB row(s) {', '.join(unknown)} ignored (expected "
                    f"{', '.join(ExportProfile.GLB_ROWS)}).",
                )
            )
        tasks: Dict[str, Any] = {"output_format": "glb"}
        for key in ExportProfile.GLB_ROWS:
            if key == "optimize_textures":
                # The one row whose combo folds two tasks into one value.
                tasks.update(ExportProfile.optimize_textures_tasks(values.get(key)))
            elif values.get(key) is not None:
                tasks[key] = values[key]
        run, _tasks, parsed = cls.from_tasks(
            tasks, ExportProfile.texture_file_type_options().values()
        )
        return run, notes + parsed

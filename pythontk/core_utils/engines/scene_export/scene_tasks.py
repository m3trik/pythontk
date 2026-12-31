# !/usr/bin/python
# coding=utf-8
"""The Scene Exporter's tasks and checks that name no host, written once.

Each host's ``TaskManager`` is a :class:`SceneTasksBase` with its own tasks
beside it: the texture passes, the destinations' check, the GLB build and the
report lines here decide, and the host only reads its scene and points a node
at a file. It overrides none of this (``check_dcc_twins.py``, host bindings);
it adds what this module asks for:

=================================  ==========================================
``_reset_run()``                   the host's own per-run markers, reset
``_export_texture_sources(``       the textures the export set reads:
``include_tiled, say)``            ``{key: {"path", "users", "tiled"}}``, each
                                   file once with every node (or image) that
                                   reads it; tiled sets only where asked,
                                   each by one file that stands for it; with
                                   *say*, a note of what the optimizer skips
``_point_texture(user, path,``     point *user* at *path* until *scope*
``scope)``                         closes, for good when ``None``; whether it
                                   took
``_texture_user_names(users)``     *users* as a report line names them
``_name_materials_apart()``        a shipping material that shares its name with
                                   a different one gets a name of its own, for
                                   the write (nothing where none can share one)
``_material_entries()``            the export's materials record entries
``_glb_options()``                 what the host hands the GLB build beside
                                   the run's own dials
``_publish_records(**stated)``     the records' publish, over the export set:
                                   its context states *stated* of this run
``lod_omitted()``                  the levels the write leaves out
``_bake_range_from_shots()``,      the frames each source spans, ``None``
``_bake_range_from_keys()``,       where it has none (the scene always has)
``_bake_range_from_scene()``
``task_definitions``,              its panel rows, by task and by check
``check_definitions``
=================================  ==========================================
"""

import contextlib
import logging
import math
import os
import shutil
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import pythontk as ptk
from pythontk.core_utils.task_factory import TaskFactory


class SceneTasksBase(TaskFactory):
    """The host-free half of a Scene Exporter's task manager.

    Subclass per host to add its tasks, checks and the reads this class asks
    for (see the module docstring), never to override it.
    """

    #: The modes of the run in flight -- adopted by :meth:`begin_run` from
    #: what ``perform_export`` parsed (``ptk.ExportRun.from_tasks``). A
    #: manager driven directly reads the defaults: no deliverable path, an
    #: FBX run, every pass at its off / staged setting.
    run: ptk.ExportRun = ptk.ExportRun()

    # Markers one task leaves for a later one (or for the post-write API),
    # declared with the value a fresh run has and reset by begin_run -- never
    # as a side effect of assigning ``objects``, which tasks do mid-run.
    #: The scene records ``export_data_node`` published this run (a
    #: ``ptk.ExportSnapshot``; ``None`` until a task publishes).
    _scene_snapshot: Optional[Any] = None
    #: Whether a task of this run put the data node in its file: its own, or the
    #: takes, which the node's record names (:attr:`shipped_records`).
    _data_node_ships: bool = False
    #: The lightmap manifest this run's GLB build corrected to what the GLB
    #: ships (``GlbPipeline.build``'s report), for the scene's record.
    _glb_lightmap_manifest: Optional[Dict[str, Any]] = None
    #: The frame spans claimed through :meth:`_require_range_coverage`.
    _required_range_coverage: Optional[Tuple[float, float]] = None
    #: The notes this run has said (:meth:`_info_once`).
    _said: frozenset = frozenset()

    #: The Bake Range row's tokens.
    BAKE_RANGE_MODES: Tuple[str, ...] = ("auto", "keys", "scene")
    #: The panel that acts on a record's notes: ``{record: (label, panel)}``,
    #: declared by the product that shows the log (its panels are its own);
    #: none here, so a note is said without a link.
    NOTE_PANELS: Dict[str, Tuple[str, str]] = {}
    #: How many entries a failed check lists before it says how many more.
    _MAX_LISTED_OBJECTS = 25

    # The host's additions (the module docstring's table), declared and never
    # bound: the host's phase mixins stand behind this class in its method
    # order, so a default here would shadow them.
    _reset_run: Callable[[], None]
    _export_texture_sources: Callable[..., Dict[str, Dict[str, Any]]]
    _point_texture: Callable[[Any, str, Any], bool]
    _texture_user_names: Callable[[Any], str]
    _name_materials_apart: Callable[[], None]
    _material_entries: Callable[[], List[Dict[str, Any]]]
    _glb_options: Callable[[], Dict[str, Any]]
    _publish_records: Callable[..., Optional[ptk.ExportSnapshot]]
    lod_omitted: Callable[[], Iterable[str]]
    _bake_range_from_shots: Callable[[], Optional[Tuple[float, float]]]
    _bake_range_from_keys: Callable[[], Optional[Tuple[float, float]]]
    _bake_range_from_scene: Callable[[], Tuple[float, float]]
    task_definitions: Dict[str, Dict[str, Any]]
    check_definitions: Dict[str, Dict[str, Any]]

    # ------------------------------------------------------------------
    # The run
    # ------------------------------------------------------------------

    def begin_run(self, run: ptk.ExportRun) -> None:
        """Adopt *run*'s modes and reset every per-run marker -- the ONE reset.

        ``perform_export`` calls this after resolving the output path and
        before seeding the export set, so a run with no task checked still
        starts clean: left standing, a previous run's claimed frame spans
        would widen this run's bake range.
        """
        self.run = run
        self._scene_snapshot = None
        self._data_node_ships = False
        self._glb_lightmap_manifest = None
        self._required_range_coverage = None
        self._said = frozenset()
        self.__dict__.pop("_assessed", None)
        self._reset_run()

    def run_tasks(self, tasks: Dict[str, Any]) -> bool:
        """Run *tasks*, first adopting the two modes derived from them.

        Read off the FULL dict here rather than in
        ``_execute_tasks_and_checks``, which a caller may hand a subset: from
        one without it, ``optimize_keys_level`` would come back False and a
        bake would stop optimizing its own output (see
        ``ptk.ExportRun.with_tasks``).
        """
        self.run = self.run.with_tasks(tasks)
        return super().run_tasks(tasks)

    @property
    def export_path(self) -> str:
        """The deliverable this run writes (``run.export_path``).

        Empty for a manager driven directly, which every reader treats as
        "nothing durable to stage beside".
        """
        return self.run.export_path

    @property
    def definitions(self) -> Dict[str, Dict[str, Any]]:
        """Every panel row: the host's tasks, then its checks."""
        return {**self.task_definitions, **self.check_definitions}

    def _sidecar_kwargs(self) -> Dict[str, bool]:
        """The sidecar's path rule: a versioned Output Filename (a ``{n}``
        counter) routes through the base stem, so every version of a series
        shares one manifest."""
        return {"base_stem": bool(self.run.versioned)}

    # -- report lines a plain logger can carry ------------------------------
    # A manager driven directly takes any logger, and the toolkit's report
    # extras (links, grouped listings) exist only on a LoggerExt-patched one:
    # called unguarded, they raised AttributeError the moment a task or check
    # had something to report. Each falls back to plain text instead.

    def _log_link(self, text: str, action: str, **params: str) -> str:
        """``logger.log_link`` where the logger builds links, else plain text:
        *text*, with the file a link would open."""
        build = getattr(self.logger, "log_link", None)
        if build is not None:
            return build(text, action, **params)
        return f"{text}: {params['filepath']}" if "filepath" in params else text

    def _log_group(self, title: str, items: List[str]) -> None:
        """``logger.log_group`` where the logger has it, else ONE plain INFO
        record: *title*, then each item on its own indented line."""
        group = getattr(self.logger, "log_group", None)
        if group is not None:
            group(title, items)
        else:
            self.logger.info("\n".join([title, *(f"  {item}" for item in items)]))

    def _info_once(self, message: str) -> None:
        """Log *message* the first time this run says it: a task and its check
        ask the same question of the same scene."""
        if message not in self._said:
            self._said |= {message}
            self.logger.info(message)

    def _truncate_obj_entries(
        self, entries: List[str], limit: Optional[int] = None
    ) -> List[str]:
        """Cap per-object log entries with a summary tail when the list is long.

        Returns the entries unchanged when ``len(entries) <= limit``; otherwise
        the first ``limit`` entries followed by ``"... and N more (omitted)"``.
        """
        cap = self._MAX_LISTED_OBJECTS if limit is None else limit
        if len(entries) <= cap:
            return entries
        return entries[:cap] + [f"... and {len(entries) - cap} more (omitted)"]

    # ------------------------------------------------------------------
    # The destinations
    # ------------------------------------------------------------------

    def _deliverable_paths(self) -> List[str]:
        """The files this run will write, in the order it writes them.

        A GLB-only run writes its FBX to a throwaway temp dir, so only the
        ``.glb`` is a destination there; every other mode writes the export
        path itself, plus a sibling ``.glb`` when one is produced.
        """
        export_path = self.export_path or ""
        if not export_path:
            return []
        glb_only = bool(self.run.glb_only)
        paths = [] if glb_only else [export_path]
        if glb_only or self.run.create_glb:
            paths.append(os.path.splitext(export_path)[0] + ".glb")
        return paths

    def check_output_writable(self) -> tuple:
        """Check that every file this run will write can actually be replaced.

        Windows refuses to delete a file, or rename onto it, while another
        process holds it open -- so a deliverable someone is previewing fails
        the write with ``[WinError 32]``. The cost is not the failure but its
        TIMING: the write is the last thing an export does, so a file handle
        that was there all along discards the entire pipeline's work, and
        (for GLB-only) a finished conversion with it.

        Which is why this check declares no task dependencies: it is decidable
        before the first mutation, the scheduler hoists it ahead of everything,
        and a locked destination stops the run in milliseconds with the name of
        the process to close rather than in minutes with an errno.

        A path that does not exist yet cannot be held, but its folder must take
        a new file: ``FileUtils.describe_unwritable`` proves it with a probe
        file, since ``os.access`` passes a folder whose ACL denies this user.

        Returns:
            tuple: (status: bool, messages: list)
        """
        blocked = [
            (path, ptk.FileUtils.describe_unwritable(path))
            for path in self._deliverable_paths()
        ]
        blocked = [(path, why) for path, why in blocked if why]
        if not blocked:
            return True, []
        return False, [
            f"{len(blocked)} destination file(s) cannot be written:",
            *(
                f"  - {os.path.basename(path)}: {why} -> {path}"
                for path, why in blocked
            ),
            "Close whatever holds the file (a viewer, the WebXR preview, an "
            "engine import), make a read-only one writable (check it out), or "
            "export to a folder you can write to -- and re-run.",
        ]

    # ------------------------------------------------------------------
    # Textures: what a pass writes
    # ------------------------------------------------------------------

    @staticmethod
    def _is_tiled_path(path: str) -> bool:
        """Does *path* name a tile/frame SET (``ptk.TiledPath.has_token``)?"""
        return ptk.TiledPath.has_token(os.path.basename(path or ""))

    @staticmethod
    def _tiled_representative(resolved: str) -> Optional[str]:
        """One concrete file standing in for a tiled/sequence texture
        *resolved* path (``ptk.TiledPath.representative``).

        Returns:
            The representative path (for the fixed tokens it may not exist --
            the caller's own ``os.path.isfile`` check is what gates that), or
            ``None`` when a frame token's glob finds no file (distinct from
            the fixed-token miss).
        """
        return ptk.TiledPath.representative(resolved)

    @staticmethod
    def _source_container(path: str) -> Optional[str]:
        """*path*'s own container -- what "keep what the scene can already read"
        resolves to, for both the template and the Texture File Type dial."""
        return os.path.splitext(path)[1].lower().lstrip(".") or None

    def _scene_safe_output_type(self, path: str, template: str) -> Optional[str]:
        """The container the optimization pass may write for *path* under
        *template*, clamped to what a scene's texture node can read.

        A template's per-map-type :class:`~pythontk.OutputSpec` can name a
        delivery-only container (:attr:`~pythontk.ImgUtils.DELIVERY_ONLY_FORMATS`:
        KTX2, WebP) that no FBX importer reads -- those stay with the GLB
        texture pass (:meth:`pythontk.ExportRun.glb_texture_params`). Returns
        the source's own extension to pin the container in that case, None
        otherwise (an explicit ``output_type`` outranks the profile's, so None
        lets the profile drive).
        """
        map_type = ptk.MapFactory.resolve_map_type(path, key=True)
        spec = (ptk.OutputTemplates.resolve(map_type, template).ext or "").lower()
        if spec.lstrip(".") in ptk.ImgUtils.DELIVERY_ONLY_FORMATS:
            return self._source_container(path)
        return None

    def _resolved_output_type(
        self, path: str, template: Optional[str]
    ) -> Optional[str]:
        """The container the optimization pass writes for *path*.

        Binds the per-run ``run.texture_file_type`` mode (the Texture File Type
        combo, never a dispatched task) to the shared rule:
        :meth:`pythontk.OutputTemplates.resolve_selection` owns "a concrete
        container outranks the profile's template", so naming a file type here
        writes every map as that, while the template still supplies the budget
        and bit depth. Falsy (Original) defers to
        :meth:`_scene_safe_output_type`.

        Distinct from :meth:`pythontk.ExportRun.glb_texture_params`, which reads
        the same dial for the converted ``.glb``'s embedded copies.
        """
        _, chosen = ptk.OutputTemplates.resolve_selection(
            template, self.run.texture_file_type
        )
        if chosen in ptk.ImgUtils.DELIVERY_ONLY_FORMATS:
            # The constraint is the FBX's readers, not the authoring app: a
            # shipped hand-off embedded WebP maps in its FBX and they bound in
            # no consumer, with nothing in the log to say so (2026-08-25).
            in_glb = chosen in ptk.MeshConvert.GLB_IMAGE_FORMATS
            self._info_once(
                f"{chosen.upper()} is a delivery-only container: no DCC "
                "texture node or FBX importer reads it, so the scene's "
                "own maps keep their container"
                + (" (the GLB still carries it)." if in_glb else ".")
            )
            return self._source_container(path)
        if chosen:
            return chosen
        return self._scene_safe_output_type(path, template) if template else None

    def _texture_size_clamp(self, template: Optional[str]) -> Dict[str, Any]:
        """The resize rule the optimization pass applies under *template*:
        :meth:`pythontk.MapOptimizer.resolve_size_clamp` of the Optimize
        Textures combo's size half (``run.texture_max_size``).

        Returns:
            dict of keyword arguments for ``MapOptimizer.assess`` /
            ``optimize_map``. Empty when no clamp applies.
        """
        return ptk.MapOptimizer.resolve_size_clamp(
            self.run.texture_max_size, template, logger=self.logger
        )

    def _texture_size_clamp_desc(self, template: Optional[str]) -> str:
        """Human-readable form of :meth:`_texture_size_clamp` for log lines."""
        return ptk.MapOptimizer.describe_size_clamp(
            self.run.texture_max_size, template, logger=self.logger
        )

    def _assess_optimization(
        self, path: str, template: Optional[str]
    ) -> Optional[Dict[str, Any]]:
        """What the optimization pass would do to *path*, judged once.

        The one criterion the task (skip already-optimal sources) and the
        check (name residuals) share, via ``ptk.MapOptimizer.assess``: the
        per-map-type pass (mode / bit depth), plus the *template*'s
        per-map-type container when one is active, plus the size ceiling when
        one is set (:meth:`_texture_size_clamp`). Without a clamp the
        template's :class:`~pythontk.DeliveryBudget` stays ADVISORY: assess
        reports it in ``warnings`` and nothing here plans a resample.

        Kept per run on the file's identity (path, mtime, size) and the pass
        it is judged against: ``assess`` decodes the image every time, and one
        export asks the same question of the same file more than once. A
        rewritten file changes its stat and misses.

        Returns:
            None when the file cannot be read (missing / unreadable is
            ``check_valid_paths``' domain); else a dict with ``needed``
            (bool), ``reasons`` (list[str], including a container change the
            plan itself does not model), ``warnings`` (list[str]: advisory
            budget notes, declined-lossy notes, channel loss), ``output_type``
            and ``predicted_name`` (the basename ``optimize_map`` would write,
            so a collision can be decided before any file is written).
        """
        output_type = self._resolved_output_type(path, template)
        clamp = self._texture_size_clamp(template)
        judged = self.__dict__.setdefault("_assessed", {})
        try:
            stat = os.stat(path)
            key = (
                os.path.normcase(os.path.normpath(path)),
                stat.st_mtime_ns,
                stat.st_size,
                template,
                output_type,
                tuple(sorted(clamp.items())),
            )
        except OSError:
            key = None
        if key in judged:
            return judged[key]
        result = ptk.MapOptimizer.assess(
            path,
            output_profile=template,
            output_type=output_type,
            optimize_bit_depth=True,
            **clamp,
        )
        if result.get("error"):
            return None
        predicted = result["predicted"]
        reasons = list(result["reasons"])
        held = self._source_container(path) or ""
        written = (predicted.get("ext") or held).lower().lstrip(".")
        if written != held:
            reasons.append(f"Container: {held} -> {written} (template)")
        verdict = {
            "needed": bool(reasons),
            "reasons": reasons,
            "warnings": list(result["warnings"]),
            "output_type": output_type,
            "predicted_name": os.path.basename(predicted.get("path") or path),
        }
        if key is not None:
            judged[key] = verdict
        return verdict

    # ------------------------------------------------------------------
    # Textures: the passes
    # ------------------------------------------------------------------

    def _texture_staging_dir(self, tag: str) -> str:
        """Where staged (non-write-back) texture processing lands for this run:
        a scratch folder of its own.

        Every deliverable carries its own copies of the staged files -- an FBX
        and a GLB embed their media, a USD package holds its maps -- so a
        ``textures/`` folder never lands beside one.
        """
        return ptk.TempArtifacts(f"scene_exporter_{tag}").dir_path()

    def _stage_for_write(
        self,
        scope: contextlib.ExitStack,
        key: str,
        files: Iterable[Tuple[Iterable[Any], str, str]],
    ) -> List[str]:
        """Point the users of each ``(users, path, source)`` in *files* at the
        staged file *path*, for the write alone. While they read it, it stands in
        for *source* (``ptk.FileDependencies.standing_in``).

        *scope* holds the staged folder's removal. Each repoint joins it, and
        the whole of it passes to the run's deferred restores (*key*), so the
        FBX write and a GLB conversion both read the staged files before the
        scene gets its own paths back. With no repoint that took, *scope*
        stays the caller's to close.

        Returns:
            The files at least one user now reads, in order.
        """
        landed, files = [], list(files)
        scope.enter_context(ptk.FileDependencies.standing_in({path: source for _, path, source in files}))
        for users, path, _source in files:
            spelled = path.replace("\\", "/")
            took = [self._point_texture(user, spelled, scope) for user in users]
            if any(took):
                landed.append(path)
        if landed:
            self.stage_deferred_context(key, scope.pop_all())
        return landed

    def name_textures_apart(self, enabled: bool = True) -> None:
        """Give a map that shares its file name with a different one a name of
        its own, for the write.

        A delivered file knows a map by its file name -- an FBX's media, a
        USD's textures folder, the materials record -- so two folders' maps of
        one name were one map in it, and a material wore the other's. Armed on
        every export (``ExportRun.from_tasks``). The second map ships as a copy
        named after its folder (``worn_rock_Normal.png``), or numbered where no
        folder tells them apart (``ptk.FileDependencies.stage_apart``). The
        scene's files are only read, and every node gets its own path back
        after the write. Tiled sets are left as they are: their tiles' names
        hold the tile. A copy that cannot be written stops the export, which
        would otherwise ship the wrong map.
        """
        if not enabled:
            return
        self._name_materials_apart()
        sources = {
            entry["path"]: entry["users"]
            for entry in self._export_texture_sources(include_tiled=True, say=False).values()
            if not entry["tiled"]
        }
        with contextlib.ExitStack() as scope:

            def folder() -> str:
                path = self._texture_staging_dir("texname")
                scope.callback(shutil.rmtree, path, ignore_errors=True)
                return path

            staged = ptk.FileDependencies.stage_apart(sources, folder)
            if not staged:
                return
            # A key of its own per call: the optimization asks first, and what
            # it stages may share a name again.
            landed = self._stage_for_write(
                scope,
                f"name_textures_apart:{os.path.dirname(next(iter(staged.values())))}",
                ((sources[path], copy, path) for path, copy in staged.items()),
            )
        if landed:
            named = ", ".join(sorted(os.path.basename(copy) for copy in landed))
            self.logger.info(
                f"{len(landed)} texture(s) share a file name with a different one; "
                f"each ships under its own: {named}."
            )

    def optimize_textures(self, template: Union[bool, str, None] = True) -> None:
        """Optimize every shipping texture for its map type (and *template*).

        The task half of the Optimize Textures setting. *template* is the
        Texture Template's workflow name when one is selected, its per-map-type
        container, quality and bit depth driving the pass; ``True`` runs the
        generic per-map-type pass. Neither resamples unless a ceiling is set
        (:meth:`_texture_size_clamp`). The paired check judges through the same
        :meth:`_assess_optimization`, so the two cannot drift.

        Already-optimal maps ship as they are -- except, where the scene's own
        maps ship (staged, not GLB-only), a map in a container a plain
        re-encode can shrink (``ptk.MapOptimizer.RECOMPRESSIBLE_FORMATS``):
        "optimal" never judges how well a file is compressed (a production
        normal map of 57.34 MB re-encoded to 24.10 MB). The copy ships only
        when it saves ``ptk.MapOptimizer.RECOMPRESS_MIN_SAVING``.

        The file half -- judge, claim every output name, encode in parallel,
        verify each write, reuse an encode whose source and settings have not
        changed -- is ``ptk.MapOptimizer.stage_maps``.

        **Non-destructive by default** (``run.texture_write_back`` unset: the
        Texture Output combo at "Export Copies"): sources are never touched.
        Optimized copies are staged, the scene is pointed at them for the write
        (:meth:`_stage_for_write`) and gets every path back after it.

        **Write-back mode** (Texture Output at "Scene Files (In Place)"): the
        optimization is written over the scene's own texture files (originals
        archived beside them in ``original_textures/``) and persists.

        Runs after ``convert_textures`` (optimize what will actually ship) and
        after ``convert_to_relative_paths`` (a staged absolute path must not be
        copied into the project). A texture that fails ships as its original
        with a warning; the paired check then names it.
        """
        if not template:
            return
        tpl = template if isinstance(template, str) else None

        write_back = self.run.texture_write_back
        if not write_back:
            # First here, so the copies are staged under the names that ship.
            # In place, the pass must reach the scene's own files.
            self.name_textures_apart()
        sources = self._export_texture_sources()
        if not sources:
            self.logger.debug("No export textures -- nothing to optimize.")
            return

        pass_desc = f"the {tpl!r} template" if tpl else "map type (generic)"
        clamp = self._texture_size_clamp(tpl)
        clamp_desc = self._texture_size_clamp_desc(tpl)
        if clamp_desc:
            pass_desc += f", {clamp_desc}"
        if clamp.get("enforce_budget") and not ptk.OutputTemplates.budget(tpl).max_size:
            self.logger.warning(
                f"Optimize Textures is at 'Optimize + Template Budget' but "
                f"the {tpl!r} template is unbudgeted (an authoring target) — "
                "no size clamp applied. Choose an explicit 'Optimize + Max …' "
                "ceiling to resize."
            )

        with contextlib.ExitStack() as scope:

            def staging() -> Tuple[str, bool]:  # asked once something is pending
                path = self._texture_staging_dir("texopt")
                scope.callback(shutil.rmtree, path, ignore_errors=True)
                return path, True

            # Re-encode candidates only where the scene's own maps ship: a
            # GLB-only run's GLB pass re-encodes every map itself, and in
            # write-back a re-run would archive the re-encode over the true
            # original.
            report = ptk.MapOptimizer.stage_maps(
                sources,
                lambda path: self._assess_optimization(path, tpl),
                output_profile=tpl,
                clamp=clamp,
                staging_dir=staging,
                write_back=write_back,
                recompress=not (write_back or self.run.glb_only),
                pass_desc=pass_desc,
                logger=self.logger,
            )
            # What moved: always when staging, on a normalized file name when
            # writing back. Else the source ships (kept, failed, a name taken).
            moved = [
                (record["entry"]["users"], record["written"], record["path"])
                for record in report["results"]
                if record["status"] == "optimized"
                and os.path.normcase(os.path.normpath(record["written"]))
                != os.path.normcase(os.path.normpath(record["path"]))
            ]
            if write_back:
                for users, path, _source in moved:
                    for user in users:
                        self._point_texture(user, path.replace("\\", "/"), None)
            else:
                self._stage_for_write(scope, "optimize_textures", moved)

        if report["optimized"]:
            if write_back:
                self.record_kept_edit("texture files optimized in place")
            sizes = ptk.FileUtils.format_bytes_delta(
                report["bytes_before"], report["bytes_after"]
            )
            destination = (
                "written back to the scene's texture files (originals archived "
                "in 'original_textures')"
                if write_back
                else "staged for the write only — scene paths restored after export"
            )
            self.logger.info(
                f"Optimized {report['optimized']} texture(s): {sizes}; {destination}."
            )

    # ------------------------------------------------------------------
    # Textures: the checks
    # ------------------------------------------------------------------

    def check_texture_optimization(self, template: Union[bool, str, None]) -> tuple:
        """Every shipping texture is optimized for its map type (post-task).

        The check half of the Optimize Textures setting: armed alongside
        :meth:`optimize_textures`, judged through the same
        :meth:`_assess_optimization`, and -- because checks run after tasks --
        validating the **staged/written** state the export will actually read.
        It FAILS only for a texture the task should have optimized but could
        not, naming the residuals rather than blocking the fix.

        Everything the pass deliberately does not touch is reported without
        failing: tiled sets (measured by the file that stands for each), and
        the active template's ``DeliveryBudget`` advisories. With a size
        ceiling set the resize IS part of the pass, so an over-size residual
        fails like any other unoptimized map. Those notes are logged directly
        (the runner only surfaces messages from failing checks). Unreadable or
        missing files are ``check_valid_paths``' domain.

        Returns:
            tuple: (status: bool, messages: list)
        """
        if not template:
            return True, []
        tpl = template if isinstance(template, str) else None

        offenders: List[str] = []
        notes: List[str] = []
        advisories: Dict[str, List[str]] = {}  # warning text -> texture names
        for _key, entry in sorted(
            self._export_texture_sources(include_tiled=True).items()
        ):
            verdict = self._assess_optimization(entry["path"], tpl)
            if verdict is None:
                continue
            name = os.path.basename(entry["path"])
            if verdict["needed"]:
                users = self._texture_user_names(entry["users"])
                line = f"  - {users} -> {name}: {'; '.join(verdict['reasons'])}"
                if entry["tiled"]:
                    notes.append(line + " (tiled set — not auto-optimized)")
                else:
                    offenders.append(line)
            for warning in verdict["warnings"]:
                advisories.setdefault(warning, []).append(name)

        # One line per advisory, not one per texture: a 4K set over a 2K budget
        # printed the same sentence 49 times (measured 2026-09-13), burying the
        # tiled-set notes it shared the group with.
        limit = 8
        for warning, names in advisories.items():
            more = len(names) - limit
            notes.append(
                f"  - {warning} -- {len(names)} texture(s): {', '.join(names[:limit])}"
                + (f" (+{more} more)" if more > 0 else "")
            )
        if notes and self.logger.isEnabledFor(logging.INFO):
            self._log_group(f"Texture optimization notes ({len(notes)})", notes)

        if not offenders:
            return True, []
        pass_desc = f"the {tpl!r} template" if tpl else "their map type"
        return False, [
            f"{len(offenders)} texture(s) are not optimized for "
            f"{pass_desc} after the optimization task:",
            *self._truncate_obj_entries(offenders),
        ]

    def _texture_size_limit_remedy(self) -> str:
        """What would bring an over-limit map under ``check_texture_file_size``.

        Keyed on the Optimize Textures dial this run used: it is the export's
        only fix for an oversized map, and a failure right after an "Optimize"
        run otherwise reads as if the pass never ran -- without a ceiling it
        never resamples, by design, so it cannot bring a map under a byte
        limit.
        """
        if not self.run.optimize_textures:
            return (
                "Optimize Textures is OFF: an 'Optimize + Max …' ceiling "
                "downsamples the maps this export ships. Or raise this limit."
            )
        # The ceiling in pixels, 0 for none: the resolution the GLB pass takes,
        # which also reads the budget sentinel under an unbudgeted template as
        # no ceiling at all.
        ceiling = self.run.glb_max_size(logger=self.logger)
        if not ceiling:
            return (
                "Optimize Textures ran with no size ceiling, and without one the "
                "pass never resamples. Choose an 'Optimize + Max …' ceiling (or "
                "'Optimize + Template Budget' with a budgeted Textures template), "
                "or raise this limit."
            )
        return (
            f"Still over the limit with Optimize Textures clamped to {ceiling} px. "
            "Lower the ceiling, or raise this limit."
        )

    def check_material_compatibility(self, template: Optional[str]) -> tuple:
        """Every mask map matches the chosen texture template (post-conversion).

        The check half of the Texture Template combobox: armed only when a
        template is selected, alongside ``convert_textures``. Checks run after
        the task phase, so this validates the **converted** state -- it fails
        only for a mask map the conversion could not bring to the template
        (unreadable source, missing inputs, an unsupported material type),
        naming the residuals rather than blocking the fix.

        The judgment is ``MapFactory.foreign_packings``, asked of the maps the
        export's materials record names and keyed by the registry workflow the
        combobox named, so no engine name or channel layout is spelled out
        here.

        Returns:
            tuple: (status: bool, messages: list)
        """
        if not template:
            return True, []
        try:
            entries = self._material_entries()
        except Exception:  # noqa: BLE001 — a read failure must not block an export
            self.logger.warning("Material compatibility check skipped.", exc_info=True)
            return True, []
        foreign = ptk.MapFactory.foreign_packings(
            # the authored maps, not the record's packed ORM
            ptk.MaterialFamilies.source_files(entries),
            workflow=template,
        )
        if not foreign:
            return True, []
        return False, [
            f"{len(foreign)} mask map(s) do not match the {template!r} template "
            "after conversion:",
            *(
                f"  - {map_type}: {os.path.basename(path)}"
                for path, map_type in sorted(foreign.items())
            ),
            "See the Material Converter log above for why these did not convert, or "
            "set Textures back to 'As Authored' to ship them as they are.",
        ]

    # ------------------------------------------------------------------
    # The bake range
    # ------------------------------------------------------------------

    def _bake_range_token(self, mode: Union[bool, str, None]) -> Optional[str]:
        """The Bake Range row's *mode* as a :attr:`BAKE_RANGE_MODES` token, or
        ``None`` for OFF; a legacy ``True`` reads as ``"keys"``.

        Raises:
            ValueError: An unknown mode.
        """
        if not mode:
            return None
        mode = "keys" if mode is True else str(mode).strip().lower()
        if mode not in self.BAKE_RANGE_MODES:
            raise ValueError(
                f"Unknown bake range mode {mode!r}; expected one of "
                f"{', '.join(self.BAKE_RANGE_MODES)}."
            )
        return mode

    def _bake_range_for_mode(self, mode: str) -> Tuple[Optional[Tuple[float, float]], str]:
        """What Bake Range *mode* (a token) measures, and what it measured."""
        if mode == "auto":
            resolved = self._bake_range_from_shots()
            if resolved is not None:
                return resolved, "shot union"
            return self._bake_range_from_keys(), "keyframe extent (no shots declared)"
        if mode == "keys":
            return self._bake_range_from_keys(), "keyframe extent"
        return self._bake_range_from_scene(), "scene range"

    def _bake_range_to_set(self, mode: str) -> Optional[Tuple[int, int, str]]:
        """``(start, end, source)``: the whole frames Bake Range *mode* (a token)
        bakes, never clipping a span a task claimed (:meth:`_covering_range`),
        whatever its source measured; ``None`` where nothing is measured or
        claimed."""
        resolved, source = self._covering_range(*self._bake_range_for_mode(mode))
        if resolved is None:
            self.logger.debug(f"Nothing to measure for bake range mode {mode!r}. Skipping.")
            return None
        return int(math.floor(resolved[0])), int(math.ceil(resolved[1])), source

    def _require_range_coverage(self, start: float, end: float) -> None:
        """Claim a frame span the export's bake range MUST cover.

        The seam every claimant uses instead of writing the range itself.
        ``set_bake_animation_range`` runs last and widens to the union of every
        claim (:meth:`_covering_range`), so a task that stages animation the
        write has to carry cannot have its span silently clipped by whichever
        range source the user picked: the declared takes (a shot can outrun the
        last keyframe, and shipping metadata for a clip the file truncates is
        wrong in every deliverable at once), or keys a task staged outside the
        exported objects' own extent.
        """
        held = self._required_range_coverage or (start, end)
        self._required_range_coverage = (min(held[0], start), max(held[1], end))

    def _covering_range(
        self, resolved: Optional[Tuple[float, float]], source: str
    ) -> Tuple[Optional[Tuple[float, float]], str]:
        """*resolved* (what *source* measured) widened to every claimed span
        (:meth:`_require_range_coverage`), and where it now comes from."""
        required = self._required_range_coverage
        if not required:
            return resolved, source
        if resolved is None:
            return required, "required coverage"
        widened = (min(resolved[0], required[0]), max(resolved[1], required[1]))
        if widened == tuple(resolved):
            return resolved, source
        return widened, f"{source}, widened to cover the required span"

    # ------------------------------------------------------------------
    # The scene records
    # ------------------------------------------------------------------

    def _publish_scene_records(self) -> Optional[ptk.ExportSnapshot]:
        """State the scene's records with THIS run's context (:meth:`_publish_records`),
        for the files this run writes. The scene's own are only read.

        A publish that fails stops the run before its write, as it stops a
        hand-off (``HandoffBridge.unpublished``): the file states what the
        scene says now, or none is written. With the data node off
        (``ExportRun.plain``) the file holds none of the records, so that run
        goes on with a warning, ``None`` returned. One record that cannot be
        produced or written ships none (:attr:`lost_records`); the rest are
        published.

        The host's context carries the export set as its ``scope``: an
        export-scoped record (the lightmaps, the shadow planes) names only the
        nodes the write ships, so the post-write embed never ships the maps of
        a node left out -- a hidden group of stale copies shipped five outdated
        lightmaps and failed the verifier on two it could not find
        (2026-10-09).

        Raises:
            RuntimeError: The records could not be published.
        """
        try:
            return self._publish_records(
                # The FBX's ``rendering`` record states the lighting recipe with
                # this run's choices, as the GLB's does.
                rendering=self.run.rendering,
                # Most Detailed Only: the levels the write leaves out ship no record.
                omit=self.lod_omitted(),
                # Exclude Audio: the deliverable carries no audio record.
                excluded=self.run.excluded_records,
                # Its notes are this run's report (:meth:`_log_snapshot_notes`):
                # the assembly logs none of them too.
                reported=True,
            )
        except Exception as error:
            if not self.run.plain:
                raise ptk.HandoffBridge.unpublished(error, "written") from error
            self.logger.warning(
                "Scene records not published. The file holds none of them, the "
                "data node being off.",
                exc_info=True,
            )
            return None

    @property
    def lost_records(self) -> List[str]:
        """The records this run's file ships none of because they could not be
        produced or written (``ExportSnapshot.lost``), which its result names.
        None with the data node off: that file states no record by choice."""
        snapshot = self._scene_snapshot
        return [] if snapshot is None or self.run.plain else list(snapshot.lost)

    @property
    def shipped_records(self) -> Dict[str, str]:
        """What the ``data_export`` node of this run's file states, each key with
        its text (``ExportSnapshot.written``): nothing for a run whose tasks put
        none in it, unless the export set holds the node, or a module's."""
        snapshot = self._scene_snapshot
        if snapshot is None:
            return {}
        held = snapshot.ctx.nodes and snapshot.ctx.ships_carrier  # no set named: no node of it
        return dict(snapshot.written) if self._data_node_ships or held else {}

    def _data_export_snapshot(self, shipped: bool = True) -> Dict[str, Any]:
        """:attr:`shipped_records` decoded, for the run's sidecar: empty for a run
        that leaves the node out of the file (``ExportRun.plain``), unless
        *shipped* is off (what the run stated, in the file or not)."""
        if shipped and self.run.plain:
            return {}
        records = ptk.SceneStoreBase._dumped(self.shipped_records, True)
        specs = {spec.key: spec for spec in ptk.SceneRecords.deliverable()}
        return {key: specs[key].without_ids(held) if key in specs else held for key, held in records.items()}

    def ensure_scene_records_published(self) -> None:
        """Publish once if no task did: the write's fallback for a run with the
        carrier tasks off, so an export never ships a carrier whose records
        predate the artist's last edit.  What its producers noted is logged as
        the carrier task's publish logs it (:meth:`_log_snapshot_notes`): with
        that task off, this is the run's only publish, and the only place a
        stale shot is named."""
        if self._scene_snapshot is None:
            self._scene_snapshot = self._publish_scene_records()
            self._log_snapshot_notes()

    def _log_data_node_summary(self) -> None:
        """Log what this run published on ``data_export`` -- the snapshot's
        own summary, so a silently-empty export is distinguishable from a
        populated one -- and what a producer left out of it
        (:meth:`_log_snapshot_notes`).  Best-effort: never aborts the export."""
        snapshot = self._scene_snapshot
        if snapshot is None:
            return
        try:
            summary = "" if self.run.plain else snapshot.summary()
            if summary:
                self.logger.info(f"Embedded on data_export: {summary}.")
        except Exception:  # a summary must never break the export it describes
            self.logger.debug("data_export summary skipped.", exc_info=True)
        self._log_snapshot_notes()

    def _log_snapshot_notes(self) -> None:
        """Log, as warnings, what a producer noted of this run's publish
        (``ExportSnapshot.noted``: the stale shots a copied scene still holds,
        shipped or left out), each with a link to the panel that acts on it
        (:attr:`NOTE_PANELS`).  Every publish path calls it, and it is the
        one place a note is said: the host's publish states its context
        ``reported`` (``ptk.ExportContext.reported``), so the assembly logs
        none of them as well.  Best-effort: never aborts the export."""
        snapshot = self._scene_snapshot
        if snapshot is None:
            return
        try:
            for key, notes in snapshot.noted.items():
                link = self._note_link(key)
                for note in notes:
                    self.logger.warning(f"{note} {link}" if link else note)
        except Exception:  # a note must never break the export it describes
            self.logger.debug("data_export notes skipped.", exc_info=True)

    def _note_link(self, key: str) -> str:
        """The link to the panel that acts on *key*'s notes, ``""`` when none
        is declared -- the panel's name as plain text through a logger that
        builds no links (:meth:`_log_link`)."""
        entry = self.NOTE_PANELS.get(key)
        if entry is None:
            return ""
        label, panel = entry
        return self._log_link(label, "show", ui=panel)

    def _log_healed_lightmaps(self, report: Dict[str, Any]) -> None:
        """Say what a lightmap path repair (*report*: ``healed``, ``missing``)
        did: a hint moved by name is a guess the user should be able to audit,
        so it is a warning, and what stays missing is named."""
        if report["healed"]:
            self.record_kept_edit("re-pointed lightmap folders")
        for basename, old_dir, new_dir in report["healed"]:
            self.logger.warning(
                f"Rebound lightmap by unique name match: {basename}: "
                f"{old_dir or '<no folder recorded>'} -> {new_dir}"
            )
        for dep in report["missing"]:
            note = f" ({dep['note']})" if dep.get("note") else ""
            self.logger.warning(
                f"Lightmap could not be resolved: {dep['map']} "
                f"(recorded in {dep['dir'] or '<no folder recorded>'}){note}"
            )

    # ------------------------------------------------------------------
    # The GLB
    # ------------------------------------------------------------------

    def create_glb(
        self, fbx_path: Optional[str] = None, announce: bool = True
    ) -> Optional[str]:
        """Convert an exported FBX to a GLB through the shared build.

        Runs after the FBX has been written; ``perform_export`` invokes this
        explicitly rather than as part of the pre-export task pipeline.

        The build is :class:`pythontk.GlbPipeline` -- the SAME chain the WebXR
        preview publishes through -- handed this run's dials (the GLB's half of
        the panel's texture rows: :meth:`pythontk.ExportRun.glb_texture_params`)
        and what the host adds (``_glb_options``: where the lightmaps are NOW,
        the sounds' files, a codec). Everything else the GLB states -- every
        material, the handoff, the lighting choices -- it reads off the FBX's
        own records, so it says what its FBX says. A failed conversion or
        texture pass fails it (the deliverable must not lie).

        Parameters:
            fbx_path: FBX to convert. Defaults to :attr:`export_path`.
                ``perform_export`` passes its STAGED FBX, so the ``.glb`` lands
                beside it in the local stage and is delivered after.
            announce: When True, log the resulting path. ``perform_export``
                sets this False and logs the delivered path itself.

        Returns:
            The created ``.glb`` path, or ``None`` if the build failed.
        """
        src = fbx_path or self.export_path
        self._glb_lightmap_manifest = None
        try:
            built = ptk.GlbPipeline.build(
                src,
                # The DELIVERABLE's folders: the FBX converted here is a local
                # staged copy, and "beside the FBX" is the stage.
                shadow_dirs=ptk.MeshConvert.fbx_media_dirs(self.export_path),
                texture_params=self.run.glb_texture_params(logger=self.logger),
                # GLB Key Tolerance: the deviation bound, or None for the
                # converter's per-frame keys.
                key_tolerance=self.run.glb_key_tolerance,
                progress=lambda message: self._report_progress(None, None, message),
                logger=self.logger,
                **self._glb_options(),
            )
        except (OSError, RuntimeError, ValueError) as e:
            # The destination being HELD OPEN is the likeliest failure here
            # (PermissionError): the build REPLACES the .glb, and Windows
            # refuses while a viewer has a handle out -- so say which process,
            # and keep a locked file from reading as a broken conversion.
            reason = ptk.FileUtils.describe_lock(os.path.splitext(src)[0] + ".glb")
            if reason:
                self.logger.error(f"GLB build could not write its output: {reason}")
            else:
                self.logger.error(f"GLB build failed: {e}")
            return None
        self._glb_lightmap_manifest = built.get("lightmap_manifest")
        if announce:  # SUCCESS is a toolkit level; a plain logger says INFO
            getattr(self.logger, "success", self.logger.info)(
                f"GLB created: {built['glb']}"
            )
        return built["glb"]

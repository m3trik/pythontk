# !/usr/bin/python
# coding=utf-8
"""Import another application's scene: the half every host shares.

A scene only the application that made it can open is opened there, with no window, and
written as the one text both sides read, a ``.ma``. This base holds what that takes beside
the host's own reading: finding the scenes, the conversion and its cache, the bake a host
references and the project folder it is kept in, and landing the sections whose order and
rules are the same everywhere.

A host subclasses :class:`ForeignSceneImport`, states its names as class
attributes, binds what answers for its open scene (:attr:`ForeignSceneImport.SCENE_HOST`,
a :class:`ForeignSceneHost`) and fills the conversion's hooks (the methods under
"what a host fills").
"""

from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable

import pythontk as ptk
from pythontk.core_utils.logging_mixin import LoggingMixin


@runtime_checkable
class ForeignSceneHost(Protocol):
    """What a foreign scene's import asks of the application it lands in.

    A short, fixed interface each application's importer binds
    (:attr:`ForeignSceneImport.SCENE_HOST`) and :class:`PureForeignSceneHost`
    holds with no scene behind it; a fake stands in for either in a plain-Python
    test.
    """

    def normalize_optimize_level(self, level: Any) -> Any:
        """*level* as the host's key reduction names it, None for one that keeps
        every key; ``ValueError`` for one it does not have."""

    def scene_has_content(self) -> bool:
        """Whether the open scene holds anything a person made."""

    def apply_scene_settings(self, settings: Mapping[str, Any]) -> Iterable[str]:
        """Give the open scene *settings*, a source scene's time setup; the names applied."""

    def scene_project_root(self) -> Optional[str]:
        """The open scene's project folder, or None where it has none."""

    def land_channels(self, section: Mapping[str, Any], resolve: Callable[[str], Optional[str]]) -> int:
        """Key the custom attributes a ``shots`` section states on the nodes
        *resolve* names; the nodes keyed."""

    def receive_sections(
        self,
        manifest: Any,
        *,
        resolve: Callable[[str], Optional[str]],
        source: str,
        converted: Callable[[str], bool],
        stand_in: Optional[Callable[[str], Optional[str]]],
    ) -> Any:
        """Land a manifest's records in the open scene (``RecordTransfer.receive``);
        the crossing's context (``ptk.TransferContext``)."""

    def resolver(self, imported: List[Any]) -> Callable[[str], Optional[str]]:
        """A name the manifest gives -> the imported node it landed as, or None;
        a node that was here before is never claimed."""

    def is_root(self, imported: List[Any]) -> Callable[[str], bool]:
        """Whether a resolved name stands under nothing: the importers convert
        the up axis on root objects alone (``ptk.ShotTransfer.UP_AXIS_SWAP``)."""

    def stand_in(self, imported: List[Any]) -> Optional[Callable[[str], Optional[str]]]:
        """``stand_in(name)``: the imported node that holds what *name* arrived as, where
        this application keeps it inside one (``ptk.ShotTransfer.decode``'s); None: it never does."""

    def open_files(self) -> Iterable[str]:
        """The files the open scene reads, which a purge keeps."""


class PureForeignSceneHost:
    """The :class:`ForeignSceneHost` with no scene: nothing is open, a level is
    kept as given, a name lands as itself and stands under nothing, and no
    record lands anywhere."""

    @staticmethod
    def normalize_optimize_level(level: Any) -> Any:
        """*level* as given, None for a falsy one: with no reduction of its own it
        has no level to refuse."""
        return level or None

    @staticmethod
    def scene_has_content() -> bool:
        return False

    @staticmethod
    def apply_scene_settings(settings: Mapping[str, Any]) -> Iterable[str]:
        return []

    @staticmethod
    def scene_project_root() -> Optional[str]:
        return None

    @staticmethod
    def land_channels(section: Mapping[str, Any], resolve: Callable[[str], Optional[str]]) -> int:
        return 0

    @staticmethod
    def receive_sections(
        manifest: Any,
        *,
        resolve: Callable[[str], Optional[str]],
        source: str,
        converted: Callable[[str], bool],
        stand_in: Optional[Callable[[str], Optional[str]]],
    ) -> Any:
        return ptk.TransferContext(rename=resolve, source=source, adapters={"converted": converted, "stand_in": stand_in})

    @staticmethod
    def resolver(imported: List[Any]) -> Callable[[str], Optional[str]]:
        names = {str(node) for node in imported}
        return lambda name: name if name in names else None

    @staticmethod
    def is_root(imported: List[Any]) -> Callable[[str], bool]:
        return lambda name: True

    @staticmethod
    def stand_in(imported: List[Any]) -> Optional[Callable[[str], Optional[str]]]:
        return None

    @staticmethod
    def open_files() -> Iterable[str]:
        return ()


class _ForeignSceneImportInternal:
    """What a host fills, and the steps that keep one wording."""

    # ---------------------------------------------------- what a host fills
    def _app_executable(self) -> str:
        """The other application's binary that runs the conversion; raises
        ``FileNotFoundError`` naming what is missing."""
        raise NotImplementedError

    def _host_executable(self) -> str:
        """This application's own binary that runs the bake; raises
        ``FileNotFoundError`` naming what is missing."""
        raise NotImplementedError

    def _app_env(self) -> Optional[Dict[str, str]]:
        """The conversion's environment (None: this process's)."""
        return None

    def _host_env(self) -> Optional[Dict[str, str]]:
        """The bake's environment (None: this process's)."""
        return None

    @staticmethod
    def _child_path(path: Any) -> str:
        """*path* as the conversion's script spells it."""
        return ptk.ScriptTemplate.child_path(str(path))

    def _bake_options(self, src: str, project: str) -> Dict[str, Any]:
        """What ``render_bake_script`` takes beyond the shared arguments."""
        return {}

    def _bake_path(self, slot: str) -> str:
        """The bake at *slot* as this application opens it."""
        return slot

    # ------------------------------------------------------- shared steps
    @staticmethod
    def _absolute(path: Any) -> str:
        return os.path.abspath(os.path.expanduser(os.path.expandvars(str(path))))

    @staticmethod
    def _rig_mode_opts(script_opts: Dict[str, Any], rig_mode: str) -> None:
        """Put *rig_mode* among the options a conversion is made with and cached by."""
        if rig_mode not in ptk.RIG_MODES:
            raise ValueError(f"rig_mode must be one of {ptk.RIG_MODES}, not {rig_mode!r}")
        script_opts["rig_mode"] = rig_mode

    @staticmethod
    def _stage_progress(
        relay: "ptk.ProgressRelay", stage: int, label: str
    ) -> Callable[[int, int, str], bool]:
        """An ``import_payload`` *progress* reporting into *stage* of *relay*."""
        return lambda done, total, text: relay.report(stage, done, total, f"{label}: {text}")

    # Seams for tests: the child runs, stubbed without patching the runner.
    @classmethod
    def _run_script(cls, app_exe, script_text, *, artifact, timeout, env=None, on_output=None):
        return cls._run(cls.APP_ARGS, app_exe, script_text, artifact, timeout, env, on_output)

    @classmethod
    def _run_read_script(cls, python, script_text, *, artifact, timeout, env=None, on_output=None):
        return cls._run(("-I",), python, script_text, artifact, timeout, env, on_output)

    @classmethod
    def _run_bake_script(cls, app_exe, script_text, *, artifact, timeout, env=None, on_output=None):
        return cls._run(cls.HOST_ARGS, app_exe, script_text, artifact, timeout, env, on_output)

    @staticmethod
    def _run(args, app_exe, script_text, artifact, timeout, env, on_output):
        options = {"launch_args": lambda path: [*args, path]} if args else {}
        return ptk.ScriptRunner.run_script_to_artifact(
            app_exe,
            script_text,
            artifact=artifact,
            timeout=timeout,
            env=env,
            on_output=on_output,
            **options,
        )


class ForeignSceneImport(LoggingMixin, _ForeignSceneImportInternal):
    """Bring another application's scene in.

    Scriptable and synchronous; async affordances belong to the calling UI layer.
    Every child runs in a fresh headless process, so the code on disk is the code
    that runs and a session a person opened is never touched.
    """

    #: This application and the one the scenes come from, as a person reads them.
    HOST: str = ""
    APP: str = ""
    #: This application's toolkit, and the other's (an import name is its pip name).
    HOST_PACKAGE: str = ""
    APP_PACKAGE: str = ""
    #: Child-process arguments before the script, per application.
    APP_ARGS: Tuple[str, ...] = ()
    HOST_ARGS: Tuple[str, ...] = ()
    #: The scene files a conversion takes: what an import browser offers.
    SCENE_EXTENSIONS: Tuple[str, ...] = ()
    #: Sources that are a bake's own input, which skip the conversion.
    DIRECT_EXTENSIONS: Tuple[str, ...] = ()
    #: The scripts the two children run.
    IMPORT_TEMPLATE: Optional[Path] = None
    BAKE_TEMPLATE: Optional[Path] = None
    #: The extension of what a conversion writes.
    PAYLOAD: str = ".ma"
    #: Whether a conversion is the whole scene in the other application's own words, and
    #: the options that shape it are its reader's; else the conversion takes them.
    READER_SHAPES: bool = False
    #: The conversion cache's name under the temp root, and how long one is kept.
    CONVERSION_STORE: str = ""
    CONVERSION_MAX_AGE_DAYS: int = 7
    #: The bake's format; its store's name in a project's cache; the record fields
    #: that hold the source it was made from and that source's content key.
    BAKE_EXTENSION: str = ""
    BAKE_STORE: str = ""
    BAKE_INFO_SOURCE: str = ""
    BAKE_INFO_KEY: str = ""
    #: The project cache kind bakes live in (``Workspace.cache_dir``: a
    #: ``bridgeCache`` rule, else ``cache/bridge``), one folder for every host.
    BAKE_CACHE_KIND: str = "bridge"
    #: The sidecar a bake made before 2026-10-13 carried, naming its source.
    BAKE_SOURCE_SUFFIX: str = ".source.json"
    #: The scene files a purge scans for the bakes they name.
    BAKE_USER_EXTENSIONS: Tuple[str, ...] = ()

    #: How a conversion's baked keys are reduced unless told otherwise: a level its
    #: host's key reduction names (:meth:`ForeignSceneHost.normalize_optimize_level`).
    #: A baked channel arrives with a key per frame; ``"extremes"`` keeps the keys
    #: that define each curve's shape.
    REDUCE_KEYS_DEFAULT: str = "extremes"
    #: The largest deviation that reduction may leave on any curve, in the curve's
    #: own units. Absolute: measured on a production conversion, a bound relative
    #: to each curve's amplitude left one translation 0.125 off, while this kept
    #: every curve within it at about 240 times fewer keys than the bake.
    KEY_REDUCTION_MAX_ERROR: float = 1e-4

    SCENE_SECTION = ptk.HandoffManifest.SCENE
    #: The host adapter (:class:`ForeignSceneHost`) every question about the open
    #: scene goes through.
    SCENE_HOST: ForeignSceneHost = PureForeignSceneHost()

    def __init__(self, log_level: str = "INFO", toolkit_path: Optional[str] = None):
        """
        Parameters:
            log_level: The engine's log level.
            toolkit_path: The folder that holds the other application's toolkit, in
                place of one found or fetched (:attr:`toolkit`).
        """
        super().__init__()
        self.logger.setLevel(log_level)
        self._toolkit_path = toolkit_path

    @property
    def toolkit(self) -> "ptk.ChildPackages":
        """The other application's toolkit, which opens and writes its scenes there:
        where it is, whether a fetch would bring it, and the fetch."""
        return ptk.ChildPackages(self.APP_PACKAGE, at=self._toolkit_path)

    @property
    def lacks(self) -> Tuple[Optional["ptk.ChildPackages"], Optional["ptk.ChildModule"]]:
        """The :attr:`toolkit` and the :attr:`module`, each ``None`` unless a conversion needs
        it, this computer has none and a fetch would bring it: what a person is asked about.
        Where this side's reader shapes the scene (:attr:`READER_SHAPES`) the toolkit is used
        where it is, and never asked for."""
        needed = (None if self.READER_SHAPES else self.toolkit, self.module)
        toolkit, module = (part if part is not None and part.fetchable else None for part in needed)
        return toolkit, module

    @property
    def module(self) -> Optional["ptk.ChildModule"]:
        """The other application as a Python package, which this one's own Python opens a
        scene with where the application is not installed; ``None`` where nothing needs it."""
        return None

    # ------------------------------------------------------------ discovery
    @classmethod
    def find_scenes(
        cls,
        root_dir: str,
        recursive: bool = False,
        extensions: Optional[Sequence[str]] = None,
    ) -> List[str]:
        """Every scene of the other application under *root_dir*: sorted absolute paths.

        Pairs with ``import_scene``: a browser lists what can be converted by the
        same extensions the importer takes (:attr:`SCENE_EXTENSIONS`).

        Parameters:
            root_dir: The folder to look in.
            recursive: Look in its subfolders too.
            extensions: The extensions to list instead, e.g. the bakeable ones.
        """
        if not (root_dir and os.path.isdir(root_dir)):
            return []
        found = ptk.FileUtils.get_dir_contents(
            root_dir,
            content="filepath",
            recursive=recursive,
            inc_files=[f"*{ext}" for ext in (extensions or cls.SCENE_EXTENSIONS)],
        )
        return sorted(os.path.normpath(p) for p in found)

    # ----------------------------------------------------------- conversion
    @classmethod
    def conversion_code(cls, app: bool = True, at: Optional[str] = None) -> str:
        """The code a conversion and its bake run, as one part of their keys
        (``ptk.CachedArtifact.code_key``): pythontk and this host's toolkit, and
        with *app* the packages the conversion's child imports (its toolkit the one in the
        folder *at*, where one is named).

        Read from the code, never a number bumped by hand: a number a fix forgets
        to bump keeps every stale bake. Any change to these packages re-bakes a
        scene's foreign references the next time each is baked.
        """
        roots = list(ptk.HandoffBridge.package_roots("pythontk", cls.HOST_PACKAGE).items())
        if app:
            roots += ptk.ChildPackages(cls.APP_PACKAGE, at=at).roots().items()
        folders = [os.path.join(root, name) for name, root in roots]
        return ptk.CachedArtifact.code_key(*dict.fromkeys(folders))

    def render_script(
        self,
        src_path: str,
        out_path: str,
        *,
        include_animation: bool = True,
        rig_mode: str = "auto",
        up_axis: str = "y",
        placeholders: Optional[Mapping[str, str]] = None,
    ) -> str:
        """The conversion's script (exposed for tests and preview).

        Parameters:
            src_path: The scene to convert.
            out_path: The file to write.
            include_animation: Carry the animation.
            rig_mode: How the rig logic travels (:data:`pythontk.RIG_MODES`), as a
                send's does: the same writer runs.
            up_axis: Which axis is up in the session the file is for, where the format
                keeps none of its own.
            placeholders: What this host's template takes beyond these.
        """
        self._rig_mode_opts({}, rig_mode)
        return ptk.ScriptTemplate.render_template(
            self.IMPORT_TEMPLATE,
            {
                "SRC_PATH": self._child_path(src_path),
                "OUT_PATH": self._child_path(out_path),
                # Not part of the conversion's cache identity (the code they hold is).
                "TOOLKITS": ptk.ScriptTemplate.import_text(
                    {**(self.module.roots() if self._reads() else {}), **self.toolkit.roots()}
                ),
                "PARAMS": repr(
                    {
                        "RIG_MODE": rig_mode,
                        "INCLUDE_ANIMATION": bool(include_animation),
                        "UP_AXIS": up_axis,
                    }
                ),
                **(placeholders or {}),
            },
        )

    def convert(
        self,
        src_path: str,
        out_path: str,
        *,
        timeout: Optional[float] = None,
        on_output: Optional[Callable[[Optional[str]], Optional[bool]]] = None,
        **script_opts: Any,
    ) -> "ptk.ScriptRunResult":
        """Have *src_path* written to *out_path* in a fresh headless process
        (blocking): the other application's, or this one's own Python with the other as
        a package (:attr:`module`).

        Parameters:
            src_path: One of its scenes (:attr:`SCENE_EXTENSIONS`).
            out_path: The file to write.
            timeout: Seconds it may take; unset by default, since a production
                scene converts for minutes and a fixed budget killed one that was
                still working. A caller with a UI stops it through *on_output*.
            on_output: Streams the child's output while it runs
                (:meth:`pythontk.ScriptRunner.run_script_to_artifact`): the script
                prints :class:`pythontk.ProgressRelay` markers into it, and
                returning ``False`` stops the run.
            **script_opts: :meth:`render_script`'s.
        """
        src = self._absolute(src_path)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"{self.APP} scene not found: {src}")
        if not src.lower().endswith(self.SCENE_EXTENSIONS):
            raise ValueError(
                f"Unsupported scene format: {src} (expected {self.SCENE_EXTENSIONS})"
            )
        name = os.path.basename(src)
        read = self._reads()
        exe = ptk.AppLauncher.companion_python() if read else self._app_executable()
        self.logger.info(
            f"Reading {name} in the background ({self.APP}{' as a package' if read else ''}, with no window)..."
        )
        with ptk.ScriptRunner.readable_failure(f"{name} could not be read by {self.APP}", self.logger):
            result = (self._run_read_script if read else self._run_script)(
                exe,
                self.render_script(src, out_path, **script_opts),
                artifact=out_path,
                timeout=timeout,
                env=self._app_env(),
                on_output=on_output,
            )
        self.logger.info(
            f"Converted in {result.duration:.1f}s "
            f"({os.path.getsize(result.artifact) // 1024} KB)."
        )
        for warning in result.warnings:  # what only the child saw
            self.logger.warning(f"{name}: {warning}")
        return result

    def _reads(self) -> bool:
        """Whether this application's own Python opens the scenes (:attr:`module`)."""
        module = self.module
        return (
            module is not None
            and bool(module.roots())
            and self.APP_PACKAGE in self.toolkit.roots()
            and ptk.AppLauncher.companion_python() is not None
        )

    def _by(self) -> str:
        """The application that converts, as its progress names it."""
        return self.HOST if self._reads() else self.APP

    @classmethod
    def _cache_key(cls, src: str, script_opts: Dict[str, Any]) -> str:
        """The conversion's identity: the scene (path, mtime, size), the options
        that shape the artifact and the code that runs (:meth:`conversion_code`),
        so a fix is never answered by a payload made before it."""
        return ptk.CachedArtifact.key(
            sorted(script_opts.items()),
            cls.conversion_code(at=script_opts.get("toolkit")),
            ptk.HandoffManifest.VERSION,
            ptk.HandoffManifest.SPEC.stamp(),  # each section's version: one moved is another payload
            files=[src],
        )

    def _cached(
        self, src: str, key: str, convert: Callable[[str], Any], use_cache: bool, extension: str
    ) -> "ptk.CachedArtifact.Result":
        """*convert*'s file of *src* under *key*, made on a miss."""
        return ptk.CachedArtifact(
            self.CONVERSION_STORE, extension=extension, max_age_days=self.CONVERSION_MAX_AGE_DAYS
        ).get(
            key,
            convert,
            sidecars=(ptk.HandoffManifest.SUFFIX,),
            use_cache=use_cache and os.path.isfile(src),
        )

    def _cached_conversion(
        self,
        src: str,
        *,
        use_cache: bool,
        timeout: Optional[float],
        script_opts: Dict[str, Any],
        on_output: Optional[Callable[[Optional[str]], Optional[bool]]] = None,
    ) -> "ptk.CachedArtifact.Result":
        """The cached conversion of *src*, shared by ``import_scene`` and
        :meth:`bake_scene`: a scene already imported bakes without a second launch
        of the other application. *on_output* only ever sees a miss."""
        named = {"toolkit": self._toolkit_path} if self._toolkit_path else {}
        script_opts = {} if self.READER_SHAPES else script_opts
        return self._cached(
            src,
            self._cache_key(src, {**script_opts, **named}),
            lambda out: self.convert(
                src, out, timeout=timeout, on_output=on_output, **script_opts
            ),
            use_cache,
            self.PAYLOAD,
        )

    def _import_converted(
        self,
        got: "ptk.CachedArtifact.Result",
        relay: "ptk.ProgressRelay",
        *,
        by: str,
        cleanup: bool,
        **payload: Any,
    ) -> List[Any]:
        """Import the conversion *got*, made *by* an application, as the second of
        *relay*'s two stages; *payload* is ``import_payload``'s. Its scratch goes
        with *cleanup* and stays where the import failed."""
        relay.report(
            0, 1, 1, f"{by}: " + ("reused the cached conversion" if got.hit else "converted")
        )
        try:
            imported = self.import_payload(
                got.path, progress=self._stage_progress(relay, 1, self.HOST), **payload
            )
        except Exception:
            if got.scratch is not None and os.path.isfile(got.path):
                self.logger.warning(f"Keeping the intermediate file for debugging: {got.path}")
            raise
        if cleanup and got.scratch is not None:
            got.scratch.cleanup()
        return imported

    # --------------------------------------------------- landing the sections
    def _read_manifest(self, payload_path: str) -> "ptk.Sidecar":
        """The manifest of *payload_path*.

        Raises:
            RuntimeError: It is of a version this reader does not read: a setup to
                fix, never a scene landed without what its manifest held.
        """
        manifest = ptk.HandoffManifest.read(payload_path)
        if manifest.refused:
            raise RuntimeError(manifest.refused)
        if manifest.unreadable:
            # Not fatal: the payload's geometry still lands.
            self.logger.warning(f"Unreadable manifest {manifest.path}; its sections are skipped.")
        return manifest

    @classmethod
    def _adopts(cls, scene_settings: Union[bool, str]) -> bool:
        """Whether the open scene takes the source's clock (``ptk.SceneLanding.adopts``)."""
        return ptk.SceneLanding.adopts(scene_settings, cls.SCENE_HOST.scene_has_content)

    def _apply_scene_manifest(self, manifest: Any = None) -> Dict[str, Any]:
        """Adopt the source scene's time setup, the manifest's ``scene`` section.

        Applied through :meth:`ForeignSceneHost.apply_scene_settings`; returns the record
        applied (``{}`` when it carries none). A bad record never costs the import.
        A plain file's own clock is its host's neutral importer's to adopt.
        """
        section = ptk.HandoffManifest.of(manifest).get(self.SCENE_SECTION)
        settings: Dict[str, Any] = dict(section) if isinstance(section, Mapping) else {}
        if not settings:
            return {}
        try:
            applied = self.SCENE_HOST.apply_scene_settings(settings)
        except Exception as e:  # noqa: BLE001
            self.logger.warning(f"Scene settings not applied ({e}); skipped.")
            return {}
        self.logger.info(
            "Adopted scene settings: "
            + ", ".join(f"{k}={settings[k]}" for k in applied if k in settings)
        )
        return settings

    def _key_custom_attributes(
        self, manifest: Any, imported: List[Any], resolve: Optional[Callable[[str], Optional[str]]] = None
    ) -> int:
        """Key the imported nodes' custom attributes from the ``shots`` section's
        channels (the shot store's ``land_channels``), before the rig, which may
        read one; returns the nodes keyed. :meth:`_apply_scene_data` then lands the
        section's shots without them.

        Parameters:
            manifest: The ``ptk.HandoffManifest``, or its payload's path.
            imported: What the import created.
            resolve: ``resolve(name)``: the imported node a name of the document landed
                as, from an importer that made each node itself and so knows; by default
                the host's reading of the names it finds (:meth:`ForeignSceneHost.resolver`).
        """
        section = ptk.HandoffManifest.of(manifest).get(ptk.HandoffManifest.SHOTS)
        keyed = self.SCENE_HOST.land_channels(section or {}, resolve=resolve or self.SCENE_HOST.resolver(imported))
        self.logger.info(f"Keyed the custom attributes of {keyed} node(s).")
        return keyed

    def _apply_scene_data(
        self,
        manifest: Any,
        imported: List[Any],
        resolve: Optional[Callable[[str], Optional[str]]] = None,
        stand_in: Optional[Callable[[str], Optional[str]]] = None,
    ) -> "ptk.TransferContext":
        """Land the source scene's records -- the ``shots`` section and the generic
        ``records`` one -- in this scene (:meth:`ForeignSceneHost.receive_sections` over
        ``pythontk.RecordTransfer``); return the crossing's context, whose notes
        name what arrived renamed, re-slotted or not at all.

        The payload has no place for a shot or an emissive group's membership, so
        they cross as data. Names resolve against the imported nodes alone
        (:meth:`ForeignSceneHost.resolver`). Ledger claims land on the curves that now drive them,
        and only where a key sits. A scene that already has shots or groups keeps
        them and gains these beside them.

        Parameters:
            manifest: The ``ptk.HandoffManifest``, or its payload's path.
            imported: What the import created.
            resolve, stand_in: Which imported node a name of the document landed as, and
                which holds it inside itself, from an importer that made each node itself
                and so knows; by default the host's reading of the names it finds
                (:meth:`ForeignSceneHost.resolver`, :meth:`ForeignSceneHost.stand_in`).
        """
        manifest = ptk.HandoffManifest.of(manifest)
        ctx = self.SCENE_HOST.receive_sections(
            manifest,
            resolve=resolve or self.SCENE_HOST.resolver(imported),
            source=os.path.basename(manifest.payload_path or ""),
            converted=self.SCENE_HOST.is_root(imported),
            stand_in=stand_in or self.SCENE_HOST.stand_in(imported),
        )
        self.logger.info(
            "Landed the source scene's data"
            + (f" ({len(ctx.notes)} note(s) above)." if ctx.notes else ".")
        )
        return ctx

    # ------------------------------------------------------------------ bake
    def bake(
        self,
        src_path: str,
        out_path: str,
        *,
        timeout: Optional[float] = None,
        on_output: Optional[Callable[[Optional[str]], Optional[bool]]] = None,
        info: Optional[Mapping[str, str]] = None,
        reduce_keys: Union[bool, str, None] = None,
        name: Optional[str] = None,
        **options: Any,
    ) -> "ptk.ScriptRunResult":
        """Bake the file *src_path* into this application's own scene at
        *out_path*, in a fresh headless process of it (blocking; *timeout* and
        *on_output* as :meth:`convert`, *name* what the log calls it where it is not the
        file's own, the rest as ``render_bake_script``)."""
        src = self._absolute(src_path)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Scene not found: {src}")
        exe = self._host_executable()
        name = name or os.path.basename(src)
        self.logger.info(f"Converting {name} to {self.BAKE_EXTENSION} in the background ({self.HOST}, with no window)...")
        with ptk.ScriptRunner.readable_failure(
            f"{self.HOST} could not convert {name}", self.logger
        ):
            result = self._run_bake_script(
                exe,
                self.render_bake_script(
                    src, out_path, info=info, reduce_keys=reduce_keys, **options
                ),
                artifact=out_path,
                timeout=timeout,
                env=self._host_env(),
                on_output=on_output,
            )
        self.logger.info(
            f"Converted to {self.BAKE_EXTENSION} in {result.duration:.1f}s "
            f"({os.path.getsize(result.artifact) // 1024} KB)."
        )
        return result

    def bake_scene(
        self,
        src_path: str,
        *,
        use_cache: bool = True,
        timeout: Optional[float] = None,
        progress: Optional[Callable[..., Optional[bool]]] = None,
        rig_mode: str = "auto",
        project: Optional[str] = None,
        reduce_keys: Union[bool, str, None] = REDUCE_KEYS_DEFAULT,
        **script_opts: Any,
    ) -> str:
        """Bake *src_path* into this application's own format in the project's bake
        cache and return its path: the file to reference or link.

        A scene of the other application is converted first (the cached conversion
        ``import_scene`` uses), then baked; a source that is a bake's own input
        (:attr:`DIRECT_EXTENSIONS`) goes straight to the bake. Every row is then
        referenced as a native scene, whichever application it came from.

        The bake is a permanent project file, since a saved scene names it:
        :meth:`bake_dir`, never age-swept. One slot per source
        (:meth:`bake_slot`), so a re-bake replaces the old file; it records which
        source it holds and that source's content key (``bake_info``), which is
        how a current bake is told from a stale one without a conversion. The key
        is the source's size and mtime (and, beside a direct source, a sidecar
        manifest's), the options that shape the bake and the code that makes it
        (:meth:`conversion_code`), so a fix re-bakes an unchanged source. A source
        that composes others is known by its root file alone.

        Parameters:
            src_path: A scene (:attr:`SCENE_EXTENSIONS`) or a direct source.
            use_cache: Reuse the project's bake of the identical source version
                (and the conversion of it); ``False`` bakes again into the slot.
            timeout: Max seconds for each headless stage; unset by default (see
                :meth:`convert`).
            progress: ``progress(current, total, message) -> bool`` over both
                stages; ``False`` kills the running child and raises
                :class:`pythontk.OperationCancelled`.
            rig_mode: How the rig logic travels (:data:`pythontk.RIG_MODES`); a
                ``.fbx`` or a USD file has none.
            project: The project root whose bake cache holds it; default the open
                scene's (:meth:`ForeignSceneHost.scene_project_root`).
            reduce_keys: How the bake's per-frame keys are reduced before the save;
                falsy keeps them. An unknown level raises before anything runs.
            **script_opts: The conversion's options (``include_animation``).

        Raises:
            RuntimeError: No project resolves (nothing is written to temp instead).
        """
        src = self._bake_source(src_path)
        level = self.SCENE_HOST.normalize_optimize_level(reduce_keys)
        self._rig_mode_opts(script_opts, rig_mode)
        root = self._bake_project(project)
        bakes = self._bakes()
        key = self._bake_key(src, script_opts, level)
        last = 0 if self.is_direct(src) else 1
        relay = ptk.ProgressRelay(progress, stages=last + 1)
        if use_cache:
            current = bakes.current(src, root, key)
            if current is not None:
                relay.report(last, 1, 1, f"{self.HOST}: reused the project's converted file")
                self.logger.info(f"Reused the project's {self.BAKE_EXTENSION} of {src_path}: {current}")
                return self._bake_path(current)

        # Made in scratch under the temp root and only then moved into the slot (a
        # killed bake never leaves half of one), carrying the record of its source.
        with self._transfer_of(
            src, relay, use_cache=use_cache, timeout=timeout, script_opts=script_opts
        ) as path:
            slot = bakes.write(
                src,
                root,
                lambda out, info: self.bake(
                    path,
                    out,
                    timeout=timeout,
                    on_output=relay.reader(last, self.HOST),
                    info=info,
                    reduce_keys=level,
                    name=os.path.basename(src),
                    **self._bake_options(src, root),
                    **self._scene_options(src, script_opts),
                ),
                key=key,
            )
        relay.report(last, 1, 1, f"{self.HOST}: converted")
        self.logger.info(f"Converted {src_path} -> {slot}")
        return self._bake_path(slot)

    def convert_file(
        self,
        src_path: str,
        out_path: Optional[str] = None,
        *,
        use_cache: bool = True,
        timeout: Optional[float] = None,
        progress: Optional[Callable[..., Optional[bool]]] = None,
        rig_mode: str = "auto",
        reduce_keys: Union[bool, str, None] = REDUCE_KEYS_DEFAULT,
        **script_opts: Any,
    ) -> str:
        """A file in, a file out: the other application's scene at *src_path* written
        as this application's own, and its path returned.

        What :meth:`bake_scene` makes, put where it is asked for: no project is
        needed, no open scene is read or touched, and it runs from any Python this
        toolkit is in (:meth:`main` is its command line).

        Parameters:
            src_path: A scene (:attr:`SCENE_EXTENSIONS`) or a direct source.
            out_path: The file to write (:attr:`BAKE_EXTENSION`), replaced where it
                exists; default: beside the source, under its name.
            use_cache, timeout, progress, rig_mode, reduce_keys, **script_opts: As
                :meth:`bake_scene`.
        """
        src = self._bake_source(src_path)
        out = self._absolute(out_path or os.path.splitext(src)[0] + self.BAKE_EXTENSION)
        if os.path.splitext(out)[1].lower() != self.BAKE_EXTENSION:
            raise ValueError(f"{self.HOST} writes {self.BAKE_EXTENSION}, not {out}")
        level = self.SCENE_HOST.normalize_optimize_level(reduce_keys)
        self._rig_mode_opts(script_opts, rig_mode)
        last = 0 if self.is_direct(src) else 1
        relay = ptk.ProgressRelay(progress, stages=last + 1)
        home = os.path.dirname(out)
        os.makedirs(home, exist_ok=True)
        with self._transfer_of(
            src, relay, use_cache=use_cache, timeout=timeout, script_opts=script_opts
        ) as path, ptk.TempArtifacts(self.BAKE_STORE, policy="scoped") as scratch:
            made = scratch.path(extension=self.BAKE_EXTENSION)
            self.bake(
                path,
                made,
                timeout=timeout,
                on_output=relay.reader(last, self.HOST),
                reduce_keys=level,
                name=os.path.basename(src),
                **self._bake_options(src, home),
                **self._scene_options(src, script_opts),
            )
            # Whole, or not at all: a move onto a file that is there is a copy on Windows.
            ptk.FileUtils.move_file(made, os.path.dirname(out), new_name=os.path.basename(out))
        relay.report(last, 1, 1, f"{self.HOST}: written")
        self.logger.info(f"Converted {src_path} -> {out}")
        return self._bake_path(out)

    @classmethod
    def main(cls, argv: Optional[Sequence[str]] = None) -> int:
        """:meth:`convert_file` as a command: ``<scene> [<file to write>]``.

        What reading such a scene needs and this computer has not (:attr:`lacks`) is
        named, and downloaded with ``--fetch``.

        Returns:
            The exit code: 0 with the file's path printed, else 1 with the reason.
        """
        package = cls.__module__.partition(".")[0]
        parser = argparse.ArgumentParser(
            prog=f"python -m {package}",
            description=f"Write a scene of {cls.APP} ({', '.join(cls.SCENE_EXTENSIONS)}) as one of {cls.HOST} ({cls.BAKE_EXTENSION}).",
        )
        parser.add_argument("scene", help=f"the {cls.APP} scene")
        parser.add_argument("output", nargs="?", help=f"the {cls.BAKE_EXTENSION} to write (default: beside the scene)")
        parser.add_argument("--rig-mode", choices=ptk.RIG_MODES, default="auto", help="how its rigs travel (default: auto)")
        parser.add_argument("--fetch", action="store_true", help="download what reading the scene needs, where it is missing")
        args = parser.parse_args(argv)
        here = cls()
        try:
            for part in () if cls.is_direct(args.scene) else here.lacks:
                if part is not None:
                    if not (args.fetch or part.agreed):
                        raise RuntimeError(f"{part.package} is not on this computer: --fetch downloads it once.")
                    part.fetch()
            print(
                here.convert_file(
                    args.scene,
                    args.output,
                    rig_mode=args.rig_mode,
                    progress=lambda _done, _of, said="": print(said, flush=True) if said else None,
                )
            )
            return 0
        except (OSError, RuntimeError, ValueError) as error:
            print(f"Not converted: {error}")
            return 1

    @classmethod
    def is_direct(cls, src: str) -> bool:
        """Whether *src* is brought in as it is (:attr:`DIRECT_EXTENSIONS`): no conversion
        runs first, and reading it needs nothing of the other application's."""
        return os.path.splitext(src)[1].lower() in cls.DIRECT_EXTENSIONS

    @classmethod
    def _scene_options(cls, src: str, script_opts: Mapping) -> Dict[str, Any]:
        """The conversion's options a bake of *src* takes itself: all of them where its reader
        shapes the other application's scene (:attr:`READER_SHAPES`), else none."""
        own = cls.READER_SHAPES and src.lower().endswith(tuple(cls.SCENE_EXTENSIONS))
        return dict(script_opts) if own else {}

    def _bake_source(self, src_path: str) -> str:
        """*src_path* in full, once it is a file a bake reads."""
        src = self._absolute(src_path)
        takes = self.SCENE_EXTENSIONS + self.DIRECT_EXTENSIONS
        if os.path.splitext(src)[1].lower() not in takes:
            raise ValueError(f"Unsupported scene: {src} (expected {takes})")
        if not os.path.isfile(src):
            raise FileNotFoundError(f"Scene not found: {src}")
        return src

    @contextlib.contextmanager
    def _transfer_of(
        self,
        src: str,
        relay: "ptk.ProgressRelay",
        *,
        use_cache: bool,
        timeout: Optional[float],
        script_opts: Dict[str, Any],
    ) -> Iterator[str]:
        """The file a bake of *src* reads: *src* itself where it is a direct source,
        else its conversion, *relay*'s first stage, its scratch gone after."""
        if self.is_direct(src):
            yield src
            return
        by = self._by()
        conversion = self._cached_conversion(
            src,
            use_cache=use_cache,
            timeout=timeout,
            script_opts=script_opts,
            on_output=relay.reader(0, by),
        )
        relay.report(0, 1, 1, f"{by}: " + ("reused the cached conversion" if conversion.hit else "converted"))
        try:
            yield conversion.path
        finally:
            if conversion.scratch is not None:
                conversion.scratch.cleanup()

    # ----------------------------------------------------- the project's bakes
    @classmethod
    def _bake_project(cls, project: Optional[str] = None) -> str:
        """The project root a bake belongs to: *project*, else the open scene's.

        Raises:
            RuntimeError: Neither resolves: a bake a saved scene references must
                not be written to temp.
        """
        project = project or cls.SCENE_HOST.scene_project_root()
        if not project or not os.path.isdir(project):
            raise RuntimeError(
                "No project to keep the converted scene in: save the scene or set a "
                "project first (a file the scene links is never a temp one)."
            )
        return os.path.abspath(project)

    @classmethod
    def bake_dir(cls, project: Optional[str] = None, create: bool = False) -> Optional[str]:
        """Where the bakes of *project* (default: the open scene's) live: its
        ``bridgeCache`` rule, else ``<project>/cache/bridge``, one folder for every
        host. ``None`` when no project resolves.

        Parameters:
            project: The project root.
            create: Create the folder.
        """
        project = project or cls.SCENE_HOST.scene_project_root()
        return cls._bakes().cache_dir(project, create=create) if project else None

    @classmethod
    def _bakes(cls) -> "ptk.BakeCache":
        """The project bake store (``ptk.BakeCache``: one never-aged slot per
        source), its record read by the host's ``bake_info``."""
        return ptk.BakeCache(
            cls.BAKE_STORE,
            cls.BAKE_EXTENSION,
            read_info=cls.bake_info,
            source_field=cls.BAKE_INFO_SOURCE,
            key_field=cls.BAKE_INFO_KEY,
            kind=cls.BAKE_CACHE_KIND,
            legacy_suffix=cls.BAKE_SOURCE_SUFFIX,
        )

    @classmethod
    def _bake_key(
        cls, src: str, script_opts: Mapping = (), level: Any = REDUCE_KEYS_DEFAULT
    ) -> str:
        """The content key of a bake of *src* as it is now: the code that makes it
        (a direct source runs no conversion, so the other toolkit's is left out),
        the source's size and mtime (and, for a direct source, a sidecar
        manifest's: a payload can land before its sidecar on a synced drive), the
        key reduction and the options that shape a conversion. No path: a moved
        project keeps it (``ptk.BakeCache.source_key``)."""
        direct = cls.is_direct(src)
        return ptk.BakeCache.source_key(
            src,
            cls.conversion_code(app=not direct),
            sorted(dict(cls._scene_options(src, script_opts) if direct else script_opts).items()),
            ("reduce_keys", level, cls.KEY_REDUCTION_MAX_ERROR),
            companions=[ptk.HandoffManifest.path_for(src)] if direct else [],
        )

    @classmethod
    def bake_slot(cls, src_path: str, project: Optional[str] = None) -> Optional[str]:
        """Where *project*'s (default: the open scene's) bake of *src_path* lives,
        there or not; ``None`` without a project. One per source: every version of
        it is baked into this one file."""
        try:
            root = cls._bake_project(project)
        except RuntimeError:
            return None
        return cls._bakes().slot(cls._absolute(src_path), root)

    @classmethod
    def bake_source(cls, baked_path: str) -> Optional[str]:
        """The foreign scene *baked_path* was baked from, or None if it is no bake:
        a browser maps a referenced file back to the row a person sees. Read from
        the bake's own record (``bake_info``), and only for a file named as a
        bake: a refresh asks this of every reference."""
        return cls._bakes().source_of(baked_path)

    def purge_unused_bakes(
        self, project: Optional[str] = None, dry_run: bool = False
    ) -> List[str]:
        """Remove the bakes in *project*'s bake cache that no scene references.

        A bake is a project file a saved scene names, so nothing ages it out; a
        source dropped from every scene leaves its bake behind until this runs.
        Every scene of this application in the project is scanned for the bakes'
        file names (its bytes; none is opened), and so are the files the open
        scene reads; a bake any of them names stays, with anything named for it. A
        scene that cannot be scanned stops the purge (``ptk.BakeCache.purge``).
        Only the project's own scenes are scanned: one in an unmarked folder
        outside it is not seen.

        Parameters:
            project: The project root (default: the open scene's).
            dry_run: Report what would go without removing it.

        Returns:
            The paths removed (or that would be).
        """
        root = self._bake_project(project)
        return self._bakes().purge(
            root, self.BAKE_USER_EXTENSIONS, live=list(self.SCENE_HOST.open_files()), dry_run=dry_run
        )

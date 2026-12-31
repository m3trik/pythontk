# !/usr/bin/python
# coding=utf-8
"""The script-launch half of the hand-off kit: a rendered script, run in the target app.

A bridge whose delivery is "render a template and run it in the app" declares that
as data (:class:`ScriptLaunchSpec`) and delivers through one of two strategies:
:class:`ScriptLaunchDeliverer` launches a **fresh** app on the script and returns at
once; its blocking sibling :class:`ScriptRunDeliverer` runs the target headlessly and
keeps the artifact it wrote, which is what makes ``save_as`` a native file of the
*target* app possible. :class:`ScriptLaunchBridge` is the bridge over both: what its
scripts say of themselves (``ScriptTemplate.declared``), the tools they name
(``ScriptTools``), ``save_as`` and ``round_trip``.

The skeleton they extend (:class:`~pythontk.HandoffBridge`, its ``Deliverer`` seam,
the request and the payload) is :mod:`.app_handoff`'s, with the carrier vocabulary.
No host and no Qt is imported here, as there.
"""

from __future__ import annotations

import ast
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.class_property import ClassProperty
from pythontk.core_utils.handoff import script_template, script_tool
from pythontk.core_utils.handoff.app_handoff import (
    AppSpec,
    CARRIER_BY_EXTENSION,
    CARRIER_EXTENSIONS,
    CARRIER_PARAM,
    Deliverer,
    HandoffBridge,
    HandoffRequest,
    Payload,
    ROUND_TRIP,
    SAVE_AS,
    SEND_TO,
)
from pythontk.core_utils.handoff.remote_app import RemoteApp
from pythontk.file_utils.temp_artifacts import TempArtifacts
from pythontk.file_utils.workspace import Workspace


# ------------------------------------------------- script-launch deliverer + spec
@dataclass(frozen=True)
class ScriptLaunchSpec:
    """Declarative config for the render-a-script-then-launch-a-fresh-app deliverer.

    *launch_args* maps the rendered script's path to the argv that makes the target
    run it on startup (e.g. ``lambda s: ["--python", s]``). ``None`` = the target is
    a Python interpreter (a host's headless one), run as ``python script.py`` would with the path
    off its command line (:meth:`pythontk.AppLauncher.python_args_via_env`). The child
    env always carries the path in :attr:`pythontk.AppLauncher.PYTHON_ARGV_VAR` too,
    so a target that decodes its command line in the ANSI code page (a GUI executable)
    can read it from there instead: ``lambda s: ["-command", mel_reading_the_env]``.
    """

    app: AppSpec
    template_dir: Path
    launch_args: Optional[Callable[[str], Sequence[str]]] = None
    template_extension: str = ".py"
    modes: Tuple[str, ...] = (SEND_TO,)
    payload_prefix: str = "handoff"
    # Seconds a BLOCKING run (:class:`ScriptRunDeliverer`) may take before the child is
    # killed; ``None`` = no limit. Ignored by the detached launch deliverer.
    timeout: Optional[float] = 600
    # Optional launch-time child-env factory (``None`` = inherit this process's env).
    # A callable, not a dict: the env must reflect launch-time state, and the spec is
    # built at import time. Bridges use it to keep source-app-private vars (e.g. an
    # ``OCIO`` pointing inside the source install -- see ``AppLauncher.handoff_env``)
    # from leaking into the target app.
    launch_env: Optional[Callable[[], Optional[Dict[str, str]]]] = None


class ScriptLaunchDeliverer(Deliverer):
    """Render a template, write it next to the payload, launch a **fresh** app on it.

    Shared by every script-launch bridge: validate the requested mode against
    the template's declared modes, render the ``templates/<stem>`` file with the
    payload path + the bridge's :meth:`render_context` substituted, write it to a temp
    script beside the payload, and launch a **fresh** detached instance of the target
    app pointed at that script (never attach to a running session -- the ecosystem
    session-safety rule).
    """

    def __init__(self, spec: ScriptLaunchSpec):
        self.spec = spec

    def _template_path(self, template: str) -> Path:
        return (
            Path(self.spec.template_dir) / f"{template}{self.spec.template_extension}"
        )

    def _exe(self, bridge: HandoffBridge) -> Optional[str]:
        """A hook. The executable this deliverer runs (the interactive one)."""
        return bridge.app_path

    def _env(self, bridge: HandoffBridge) -> Optional[Dict[str, str]]:
        """The child env from the spec hook; ``None`` = inherit this process's.

        Sanitizing the child env is best-effort by contract: a failing hook must never
        cost the user the hand-off -- degrade to the inherited env.
        """
        if self.spec.launch_env is None:
            return None
        try:
            return self.spec.launch_env()
        except Exception:
            bridge.logger.warning(
                "launch_env hook failed; running with the inherited environment.",
                exc_info=True,
            )
            return None

    # When False (the launch route), an UNANNOTATED template is assumed to support the
    # spec's primary mode, so a custom template a user drops in just works. The blocking
    # route flips it: its template has to write a specific artifact, which an
    # unannotated script demonstrably does not do -- see :class:`ScriptRunDeliverer`.
    strict_modes: bool = False

    def _declared_modes(self, template_path: Path) -> Tuple[str, ...]:
        """Modes *template_path* offers, read per :attr:`strict_modes`."""
        if not template_path.is_file():
            return ()
        if self.strict_modes:
            return script_template.ScriptTemplate.declared_modes(template_path) or ()
        return script_template.ScriptTemplate.template_modes(
            template_path, self.spec.modes
        )

    def preflight(self, bridge: HandoffBridge, request: HandoffRequest) -> bool:
        spec = self.spec
        template_path = self._template_path(request.template)
        # A header line that did not read states nothing (a typed timeout is the
        # spec's again): said here, where the script is about to run.
        for problem in script_template.ScriptTemplate.declared(template_path).problems:
            bridge.logger.warning(problem)
        allowed = self._declared_modes(template_path)
        if request.mode not in allowed:
            bridge.logger.error(
                f"Template '{request.template}' does not support mode "
                f"'{request.mode}'. Declared: {allowed}"
            )
            return False
        if not self._exe(bridge):
            bridge.logger.error(spec.app.not_found_message)
            return False
        return True

    def deliver(
        self, bridge: HandoffBridge, payload: Payload, request: HandoffRequest
    ) -> Optional[Dict[str, Any]]:
        script = self.render(bridge, payload, request)
        if script is None:
            return None

        script_path = str(
            Path(payload.primary).with_suffix(self.spec.template_extension)
        )
        Path(script_path).write_text(script, encoding="utf-8")
        bridge.logger.info(
            f"Sending to {self.spec.app.name} ({request.template}) with script "
            f"{script_path}"
        )

        # The script sits beside the payload under %TEMP%, which holds the user's
        # name, and a target may decode its command line in the ANSI code
        # page -- so the path always rides in the child's env as well, where a
        # launch that must not name it reads it (see ScriptLaunchSpec).
        shim_args, env = AppLauncher.python_args_via_env(
            [script_path], self._env(bridge)
        )
        launch_args = self.spec.launch_args
        # FRESH instance every time -- never attach to a running session. Detached:
        # control returns immediately.
        proc = AppLauncher.launch(
            self._exe(bridge),
            args=launch_args(script_path) if launch_args else shim_args,
            detached=True,
            env=env,
        )
        if proc is None:
            bridge.logger.error(
                f"Failed to launch {self.spec.app.name}: {self._exe(bridge)}"
            )
            return None

        bridge.logger.info(f"Sent to {self.spec.app.name} (interactive session).")
        return {
            "script": script_path,
            "template": request.template,
            "mode": request.mode,
            "payload": payload.primary,
        }

    def _context(
        self, bridge: HandoffBridge, payload: Payload, request: HandoffRequest
    ) -> Dict[str, str]:
        """The ``__KEY__`` substitution context: the payload path + the bridge's params.

        The payload path is exposed under two tokens: ``PAYLOAD_PATH``, the
        carrier-neutral name, and ``FBX_PATH``, the name every template was written
        against before a payload could be anything but FBX. Both always hold the
        same path -- a USD payload arrives under ``FBX_PATH`` too -- so a template
        that must know the format reads the path's extension, not the token name.
        """
        primary = script_template.ScriptTemplate.child_path(payload.primary)
        context = {"PAYLOAD_PATH": primary, "FBX_PATH": primary}
        context.update(bridge.render_context(request.params))
        return context

    def render(
        self, bridge: HandoffBridge, payload: Payload, request: HandoffRequest
    ) -> Optional[str]:
        """Return the rendered script body for *request*'s template, or ``None``
        (logged) when it is missing or not saved as UTF-8."""
        template_path = self._template_path(request.template)
        if not template_path.is_file():
            available = sorted(
                p.stem
                for p in script_template.ScriptTemplate.list_templates(
                    self.spec.template_dir, self.spec.template_extension
                )
            )
            bridge.logger.error(
                f"Template '{request.template}' not found at {template_path}. "
                f"Available: {available}"
            )
            return None
        context = self._context(bridge, payload, request)
        try:
            return script_template.ScriptTemplate.render_template(template_path, context)
        except UnicodeDecodeError:
            bridge.logger.error(
                f"Template '{template_path}' is not saved as UTF-8: save it as UTF-8 "
                "and send again."
            )
            return None


class ScriptRunDeliverer(ScriptLaunchDeliverer):
    """Render a template, run a **fresh** app on it ATTACHED, and keep what it wrote.

    The blocking sibling of :class:`ScriptLaunchDeliverer`: same template discovery,
    mode validation, rendering and env sanitizing (inherited) -- only the delivery
    differs. Instead of launching a detached GUI and returning immediately, this runs
    the target headlessly through :meth:`pythontk.ScriptRunner.run_script_to_artifact`
    and judges the hand-off by the **artifact** the script was asked to write (the exit
    code is advisory: a DCC that crashes in teardown after saving still succeeded).

    The artifact path rides on :attr:`HandoffRequest.extras` under ``"output"``; the
    rendered template writes it at ``__OUT_PART__`` and renames that to ``__OUT_FILE__``
    (a hidden staging sibling, promoted on success: :meth:`deliver`) as its last step,
    so an app that dies part way through its save leaves no artifact and the run
    fails (:meth:`_partial_path`); it reads its own name as ``__ARTIFACT_FILE__``, for
    whatever it names after the file the user gets. That is what turns a one-way
    "send" into "write me a file" -- and the file's *destination* is what distinguishes
    the two modes this serves. ``save_as`` hands it to the user (the target app's native
    scene format); ``round_trip`` hands it to the script's tool (else
    :meth:`HandoffBridge._ingest`), which folds it back into the host and leaves the artist with changed scene state rather than a
    deliverable. Identical mechanics, so one deliverer covers both: a bridge registers
    whichever modes apply via its spec's ``modes=``.

    Mode declarations are read STRICTLY here: the template must name the mode itself.
    The lenient reading the launch route uses would green-light any template -- including
    the interactive ``import`` recipe, which has no ``__OUT_FILE__`` and never saves, so
    the run would fail on the missing artifact minutes later instead of in preflight.
    """

    strict_modes = True
    consumes = True

    def _exe(self, bridge: HandoffBridge) -> Union[str, RemoteApp, None]:
        """The HEADLESS executable, which for some targets is another binary than the GUI's;
        the app on the machine the bridge runs on (``run_on``), where it names one."""
        machine = getattr(bridge, "run_on", "")
        return RemoteApp(machine, bridge.app_spec.key) if machine else bridge.headless_app_path

    def preflight(self, bridge: HandoffBridge, request: HandoffRequest) -> bool:
        if not super().preflight(bridge, request):
            return False
        exe = self._exe(bridge)
        refusal = exe.refusal if isinstance(exe, RemoteApp) else ""
        if refusal:
            bridge.logger.error(refusal)
        return not refusal

    def _placed(self, bridge: HandoffBridge, payload: Payload, request: HandoffRequest) -> Union[str, RemoteApp, None]:
        """:meth:`_exe`, one on another machine told what of this one the run needs: the payload with
        all that lies beside it under its name, the files the settings its script reads name, the
        folders they name (it writes to those, one it has yet to make included), the folder the
        artifact's own media goes to, and the target's toolkit. The file the artifact replaces is
        none of it, nor is what a slot the script has not would name (the scene that is open)."""
        exe = self._exe(bridge)
        if not isinstance(exe, RemoteApp):
            return exe
        toolkit = bridge.toolkit
        exe = exe.importing(toolkit.roots()) if toolkit is not None else exe
        given = self._context(bridge, payload, request)
        output = self._named_path(given.pop("ARTIFACT_FILE"))
        script = self._template_path(request.template).read_text(encoding="utf-8")
        context = {slot: given[slot] for slot in script_template.ScriptTemplate.unresolved(script) if slot in given}
        media = self._named_path(context.pop("MEDIA_DIR", ""))
        named = [path for path in map(self._named_path, context.values()) if path]
        beside = [*TempArtifacts.family(payload.primary)] if payload.primary else []
        extras = [path for path in map(self._named_path, payload.extras.values()) if path]
        others = [path for path in (*extras, *named) if path not in beside]
        folders = [
            path if os.path.isdir(path) or not os.path.splitext(path)[1] else os.path.dirname(path)
            for path in others
            if not os.path.isfile(path)
        ]
        kept = [media] if media else []
        exe = exe.reading(*beside, *(p for p in others if p != output and os.path.isfile(p)), *filter(os.path.isdir, kept))
        return exe.writing(*folders, *kept)

    @staticmethod
    def _named_path(value: Any) -> Optional[str]:
        """The absolute path *value* is: a text, or one as it is written into a script (a literal)."""
        try:
            told = ast.literal_eval(value)
        except (ValueError, SyntaxError, TypeError):
            told = value
        if not isinstance(told, str) or "\n" in told or not os.path.isabs(told):
            return None
        return os.path.abspath(told)

    def _context(
        self, bridge: HandoffBridge, payload: Payload, request: HandoffRequest
    ) -> Dict[str, str]:
        context = super()._context(bridge, payload, request)
        # The template is pointed at the STAGING sibling, never the caller's path --
        # see :meth:`deliver`. Recomputed rather than threaded through the request so
        # there is one definition of where the child writes.
        output = request.get("output")
        staged = self._staging_path(output) if output else ""
        context["OUT_FILE"] = script_template.ScriptTemplate.child_path(staged)
        # What the save writes before it renames to OUT_FILE: "exists" then
        # means "finished" (:meth:`_partial_path`).
        context["OUT_PART"] = script_template.ScriptTemplate.child_path(
            self._partial_path(staged) if staged else ""
        )
        # The file the user gets: what a script names something after (the
        # folder its media goes to), where the staging sibling's name would do.
        context["ARTIFACT_FILE"] = script_template.ScriptTemplate.child_path(output)
        # Where what the file keeps outside itself goes: its project's, which the
        # child may not see (it runs on another machine).
        context["MEDIA_DIR"] = script_template.ScriptTemplate.child_path(self._media_dir(output) if output else "")
        return context

    @staticmethod
    def _media_dir(output: str) -> str:
        """:meth:`pythontk.Workspace.media_dir` of the file *output*, beside it where it is saved in no
        project or its project cannot be read: a home for its media never costs the save."""
        try:
            project = Workspace.for_path(output)
        except OSError:
            project = None
        return (project or Workspace(os.path.dirname(output))).media_dir(output)

    @staticmethod
    def _staging_path(artifact: str) -> str:
        """A hidden sibling of *artifact* with the SAME extension.

        Same directory so promoting it is an atomic same-filesystem
        :func:`os.replace`; same extension because templates branch on it (a binary
        scene file's target must still be written as binary). A leftover from a killed run is
        cleared by the runner before the next one.
        """
        path = Path(artifact)
        return str(path.with_name(f".{path.stem}.saving{path.suffix}"))

    @staticmethod
    def _partial_path(staged: str) -> str:
        """Where a save template writes before it renames to *staged*
        (``__OUT_PART__``): a sibling with the SAME extension, for
        :meth:`_staging_path`'s reasons.

        The runner judges a run by its artifact (the exit code is advisory), so
        the artifact must exist only once the save finished: an app that dies
        part way through its save leaves this file and no artifact, the run
        fails, and the user's file stands. Cleared before a run and after a
        failed one. The runner's one rule (``ScriptRunner.part_path``), which
        every script that writes an artifact follows.
        """
        from pythontk.core_utils.handoff.script_run import ScriptRunner

        return ScriptRunner.part_path(staged)

    # Seam for tests: stub the headless run without patching pythontk internals.
    @staticmethod
    def run(app_exe, script_text, *, artifact, launch_args, timeout, env=None):
        from pythontk.core_utils.handoff import script_run

        return script_run.ScriptRunner.run_script_to_artifact(
            app_exe,
            script_text,
            artifact=artifact,
            launch_args=launch_args,
            timeout=timeout,
            env=env,
            script_prefix="handoff_run",
        )

    def _timeout(self, request: HandoffRequest) -> Optional[float]:
        """Per-request timeout override, else the spec's."""
        timeout = request.get("timeout")
        return self.spec.timeout if timeout is None else timeout

    def deliver(
        self, bridge: HandoffBridge, payload: Payload, request: HandoffRequest
    ) -> Optional[Dict[str, Any]]:
        artifact = request.get("output")
        if not artifact:
            bridge.logger.error(
                f"Mode '{request.mode}' needs an output path (request.extras['output'])."
            )
            return None

        script = self.render(bridge, payload, request)
        if script is None:
            return None

        os.makedirs(os.path.dirname(os.path.abspath(artifact)) or ".", exist_ok=True)
        timeout = self._timeout(request)
        exe = self._placed(bridge, payload, request)
        where = f" on {exe.machine}" if isinstance(exe, RemoteApp) else ""
        bridge.logger.info(
            f"Running {self.spec.app.name} headlessly{where} ({request.template}) -> {artifact}"
        )
        # The target app writes to a staging sibling, promoted only on success. The
        # runner CLEARS the artifact path before running (a leftover would fake
        # success), which for a save-over is destructive: a failed run would take the
        # user's existing scene with it. Same directory, so the promotion is an atomic
        # same-filesystem replace; the extension is preserved because templates branch
        # on it (a binary scene file's must be written as binary).
        staging = self._staging_path(artifact)
        partial = self._partial_path(staging)
        try:
            os.remove(partial)  # a killed run's: the template must start clean
        except OSError:
            pass
        try:
            result = self.run(
                exe,
                script,
                artifact=staging,
                launch_args=self.spec.launch_args,
                timeout=timeout,
                env=self._env(bridge),
            )
        except Exception as error:  # noqa: BLE001 - reported, never raised at the caller
            # A killed (timeout) or half-finished child can leave a partial file, and
            # an EMPTY one is a failure the runner reports without removing. Neither
            # may be left sitting in the user's output folder.
            for leftover in (staging, partial):
                try:
                    os.remove(leftover)
                except OSError:
                    pass
            bridge.logger.error(
                f"{self.spec.app.name} did not produce {artifact}: {error}"
            )
            return None

        from pythontk.file_utils._file_utils import FileUtils

        try:
            FileUtils.replace_file(staging, artifact)
        except OSError as error:
            # The scene WAS written and only the promotion failed (target open in
            # another app, read-only, ...). The staged file is KEPT and named: the
            # result the user waited minutes for must not be discarded over a rename.
            bridge.logger.error(
                f"{self.spec.app.name} saved successfully but {artifact} could not be "
                f"replaced ({error}). The result is at {staging}."
            )
            return None

        bridge.logger.info(
            f"Saved {artifact} in {result.duration:.1f}s "
            f"({os.path.getsize(artifact) // 1024} KB)."
        )
        for warning in result.warnings:  # what only the child saw
            bridge.logger.warning(warning)
        return {
            "output": artifact,
            "warnings": result.warnings,
            "template": request.template,
            "mode": request.mode,
            "payload": payload.primary,
            "duration": result.duration,
            "returncode": result.returncode,
        }


class ScriptLaunchBridge(HandoffBridge):
    """A :class:`HandoffBridge` whose delivery is :class:`ScriptLaunchDeliverer`.

    Subclasses set the :attr:`spec` (:class:`ScriptLaunchSpec`) and implement
    :meth:`render_context` (+ the :meth:`_resolve_objects` / :meth:`_produce` hooks,
    typically via a DCC export mixin). The deliverer and discovery are wired from the
    spec, so a concrete bridge is just data + the DCC-specific export.
    """

    spec: Optional[ScriptLaunchSpec] = None
    # Optional second spec for the BLOCKING route (headless argv, and a different
    # executable where the target has one). Set it and the bridge gains
    # :meth:`save_as`; leave it None and the bridge stays send-only. A round trip
    # rides it too: its target writes a NEW file (a bake returns the document of
    # what it made), mechanically a ``save_as`` run, so the spec declares
    # ``modes=(SAVE_AS, ROUND_TRIP)`` and the script names the tool that lands it
    # (:attr:`TOOLS`) -- the mode says where the result lands, the spec says how it
    # is written.
    run_spec: Optional[ScriptLaunchSpec] = None
    # Template + accepted extensions for :meth:`save_as` (the first is the default
    # appended when the caller's path has none). The endings of the bridge's own
    # files only: what a script declares it writes (its header's ``Extension``) is
    # accepted because the script declares it (:meth:`resolve_save_path`).
    save_template: str = "_save_scene"
    # What a WHOLE-SCENE write (``objects=None``) and a transfer file carry over the
    # hand-off's own defaults, which suit a few chosen objects: the motion.
    scene_params: Dict[str, Any] = {}
    save_extensions: Tuple[str, ...] = ()
    #: The machine a BLOCKING run (:attr:`run_spec`) is made on, by its name in
    #: :meth:`pythontk.RemoteWorkspace.hosts`; empty is this computer. What a run reads
    #: is sent there and what it makes comes home (:class:`~pythontk.RemoteApp`). An app
    #: opened for a person (``send``) opens on this computer whatever it says.
    run_on: str = ""
    #: The tools a script of this bridge may name in its header (``# Tool:``), each
    #: by its name: the class, or its ``"module:Class"``, imported when a script asks
    #: for it or the tools' settings are gathered (:class:`~pythontk.ScriptTools`). A
    #: subclass rebinds the table.
    TOOLS: Mapping[str, Any] = MappingProxyType({})

    def __init__(self, app_path: Optional[str] = None):
        super().__init__(app_path=app_path)
        if self.spec is None:
            raise TypeError(
                f"{type(self).__name__} must set a ScriptLaunchSpec `spec`."
            )
        self.app_spec = self.spec.app
        self.payload_prefix = self.spec.payload_prefix
        self.deliverer = ScriptLaunchDeliverer(self.spec)
        # Per-mode registry (instance-owned: a class-level dict would leak one
        # bridge's strategies into every other).
        self.deliverers = {mode: self.deliverer for mode in self.spec.modes}
        if self.run_spec is not None:
            # A run_spec that forgets `modes=` inherits ScriptLaunchSpec's default
            # `(SEND_TO,)` and would REPLACE the interactive send deliverer here --
            # send() would then run the target headlessly and report a missing
            # artifact, with nothing pointing at the one-word omission that caused
            # it. Registering a mode twice is always a declaration bug, so refuse at
            # construction rather than mis-dispatch at send time.
            clash = sorted(set(self.run_spec.modes) & set(self.deliverers))
            if clash:
                raise ValueError(
                    f"{type(self).__name__}.run_spec claims mode(s) {clash}, already "
                    f"served by another spec. Set `modes=` on it (e.g. "
                    f"`modes=({SAVE_AS!r},)`)."
                )
            run = ScriptRunDeliverer(self.run_spec)
            self.deliverers.update({mode: run for mode in self.run_spec.modes})

    def declared(self, template: str, mode: Optional[str] = None) -> "script_template.ScriptDeclaration":
        """What the script *template* says of itself in its header, read from the
        folder the run for *mode* renders it from (the send's where *mode* is none):
        a blocking run's spec may keep its scripts in a folder of its own."""
        # The deliverer's path: it reads this bridge's own spec, as the run does.
        deliverer = (self.deliverers or {}).get(mode) or self.deliverer
        return script_template.ScriptTemplate.declared(deliverer._template_path(template))

    def tool(self, template: str, mode: Optional[str] = None) -> "script_tool.ScriptTool":
        """The tool the script *template* names in its header (:meth:`declared`),
        made for this bridge; the one that is the bridge alone where it names none.

        Raises:
            ValueError: It asks for a tool :attr:`TOOLS` has not.
        """
        return script_tool.ScriptTools.made(self.TOOLS, self.declared(template, mode).tool, self, script=template)

    def _tool(self, request: HandoffRequest) -> "script_tool.ScriptTool":
        return self.tool(request.template, request.mode)

    def params_defaults(self) -> Dict[str, Any]:
        """The settings the tools of :attr:`TOOLS` bring, each with its value
        (``ScriptTools.defaults``). A bridge with settings of its own overrides
        this and adds them to ``super()``'s."""
        return script_tool.ScriptTools.defaults(self.TOOLS)

    def render_context(self, params: Dict[str, Any]) -> Dict[str, str]:
        """Format *params* into a ``__KEY__`` substitution context.

        Plain Python source literals -- ``repr`` renders bool / str / number / tuple
        exactly as a ``.py`` template needs them, which is what every template in the
        ecosystem is. Subclasses override to reach a richer, spec-aware formatter (or a
        different target language), and can call back here as the dependency-free
        fallback when that formatter's UI toolkit is unavailable (a DCC running
        headless). The tokens a tool works out of the values for its script
        (``ScriptTools.tokens``) are added: a formatter that replaces this adds them too.
        """
        context = {key: repr(value) for key, value in params.items()}
        context.update(script_tool.ScriptTools.tokens(self.TOOLS, params))
        return context

    @classmethod
    def machines(cls) -> List[str]:
        """The machines :attr:`run_on` may name: those this user named that have the bridge's
        app, by the app's name whichever of its executables a blocking run starts. Empty
        where the bridge has no such run."""
        return RemoteApp.machines(cls.spec.app.key) if cls.run_spec is not None else []

    # ------------------ save_as (write the TARGET app's native format) ------
    def save_app(self, out_path: str) -> Optional[str]:
        """The headless app a :meth:`save_as` to *out_path* runs, or ``None``: it is not
        here, or a bridge that writes the format itself says none is needed (hook)."""
        return self.run_on or self.headless_app_path

    def save_as(
        self,
        out_path: str,
        objects: Optional[List[Any]] = None,
        *,
        template: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **extras: Any,
    ) -> Optional[Dict[str, Any]]:
        """Write *out_path* in the TARGET app's native scene format (blocking).

        The same hand-off the interactive ``send()`` performs, delivered to a
        **headless** instance of the target that brings the payload in and saves the
        result. So an artist in one app gets a real scene file of the other, without
        the other app being open for it, and without a second export pipeline to
        maintain.

        Unlike ``send()``, ``objects=None`` means the WHOLE SCENE (via
        :meth:`_scene_objects`) -- "save the scene as ..." is about the scene, not the
        selection. Pass an explicit list to save just those.

        Returns the deliverer's result dict (``output`` / ``duration`` / ``returncode``)
        or ``None`` on a handled, already-logged failure. Requires :attr:`run_spec`.
        """
        if self.run_spec is None:
            self.logger.error(
                f"{type(self).__name__} has no `run_spec`; save_as is unavailable."
            )
            return None
        if objects is None:
            params = {**self.scene_params, **(params or {})}
            objects = self._scene_objects()  # None -> the host selection

        template = template or self.save_template
        request = HandoffRequest(
            template=template,
            mode=SAVE_AS,
            params=self.merge_params(params),
            extras={
                "output": self.resolve_save_path(out_path, self.declared(template, SAVE_AS).extension or ""),
                "timeout": timeout,
                **extras,
            },
        )
        return self._run(objects, request)

    # ------------------ write_transfer (the payload, a file of its own) -----
    def write_transfer(
        self,
        out_path: str,
        objects: Optional[List[Any]] = None,
        *,
        params: Optional[Dict[str, Any]] = None,
        **extras: Any,
    ) -> Optional[str]:
        """Write the transfer file alone: what every route hands the target app.

        The export :meth:`send` and :meth:`save_as` make, kept where it is asked
        for and read by nobody yet: the target's own toolkit reads it later, in
        that app alone, on this machine or another. A conversion run in a child
        of the host is this call too. The target app is not looked for.

        It names the images and sounds of the scene where they are; one stored in the
        scene, with no file of its own, is written to a ``.media`` folder of its name beside it.

        Parameters:
            out_path: The file. Its extension picks the carrier, of those the bridge
                offers (:attr:`carriers`); a bare name gets the first one's.
            objects: What it holds; ``None`` is the whole scene, as in
                :meth:`save_as`.
            params: Tunable values over the defaults and :attr:`scene_params`: kept to
                be opened later, it holds the motion whatever it holds of the scene.

        Returns:
            Its path, or ``None`` on a handled, already-logged failure, which
            leaves no file.
        """
        from pythontk.core_utils.handoff.script_run import ScriptRunner

        out = os.path.abspath(os.path.expanduser(os.path.expandvars(str(out_path))))
        params = {**self.scene_params, **(params or {})}
        named = CARRIER_BY_EXTENSION.get(os.path.splitext(out)[1].lower())
        if named in self.carriers:
            params.setdefault(CARRIER_PARAM, named)
        resolved = self.export_set(objects)
        if self.requires_objects and not resolved:
            self.logger.error("No valid objects to write a transfer file of.")
            return None
        request = HandoffRequest(
            template=self.save_template, mode=SAVE_AS, params=self.merge_params(params), extras=extras
        )
        extension = self.payload_extension(request)
        if not out.lower().endswith(extension):
            out += extension
        part = ScriptRunner.part_path(out)
        request.extras["payload_path"] = part
        request.extras.setdefault("media_dir", os.path.splitext(out)[0] + ".media")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            payload = self._produce(resolved, request)
            if payload is None or not payload.primary:
                return None
            from pythontk.file_utils._file_utils import FileUtils

            # Whole, or not at all: a move onto a file that is there is a copy on Windows.
            FileUtils.move_file(payload.primary, os.path.dirname(out), new_name=os.path.basename(out))
            return out
        except Exception as error:  # noqa: BLE001
            self.logger.error(f"No transfer file written: {error}", exc_info=True)
            return None
        finally:
            if os.path.isfile(part):
                os.remove(part)

    # ------------------ round_trip (send it out, bring the result back) -----
    def round_trip(
        self,
        objects: Optional[List[Any]] = None,
        *,
        template: str = "import",
        params: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        out: str,
        **extras: Any,
    ) -> Optional[Dict[str, Any]]:
        """Export *objects*, let the target app work on them, and re-ingest the result.

        The third hand-off shape. ``send()`` is one-way and ``save_as()`` writes a file
        for the user; this one closes the loop: the same export pipeline feeds a
        **headless** target, and the script's tool (else :meth:`_ingest`) brings the
        result back onto the host's own objects (transfer, clean up). That is what makes
        "unwrap these in a UV app" or "bake these lightmaps in another app" a mode of
        the shared skeleton rather than
        a parallel pipeline with its own discovery, preflight and logging.

        What the caller gets back is CHANGED HOST STATE, never a file to go looking for
        -- which is the whole reason this is not spelled ``save_as``. The target writes
        a NEW intermediate (a manifest, a map set) that the tool reads, through
        the :class:`ScriptRunDeliverer` registered for :data:`ROUND_TRIP`: *out* names it,
        as ``save_as``'s does, and is required; the difference is purely what happens to the file
        after.

        Requires a deliverer registered for the mode (a ``modes=`` entry on
        :attr:`run_spec`) and something to take the result back: the tool the script
        names (:attr:`TOOLS`), or an :meth:`_ingest` override -- without either the
        result is delivered and then simply reported, which is a silent no-op rather
        than a round trip.

        Returns what the tool's ``land`` (or :meth:`_ingest`) returns, or ``None`` on
        a handled, already-logged failure.
        """
        if ROUND_TRIP not in (self.deliverers or {}):
            self.logger.error(
                f"{type(self).__name__} has no deliverer for '{ROUND_TRIP}'; "
                "round_trip is unavailable. Declare it on `run_spec`, via its "
                "`modes=`."
            )
            return None
        request = HandoffRequest(
            template=template,
            mode=ROUND_TRIP,
            params=self.merge_params(params),
            extras={
                "timeout": timeout,
                # Normalized the same way ``save_as`` normalizes its destination, so
                # the deliverer gets an identical contract.
                "output": self.resolve_save_path(out, self.declared(template, ROUND_TRIP).extension or "")
                if out
                else None,
                **extras,
            },
        )
        try:
            landed = not isinstance(self._tool(request), script_tool.PureScriptTool)
        except ValueError:
            landed = True  # a tool the bridge has not: the run is refused, with its reason
        if not landed and type(self)._ingest is HandoffBridge._ingest:
            # The target WILL run and write its result; the default identity ingest
            # then throws that away and reports success. Warn rather than refuse --
            # the work is already worth reporting by the time this could be detected
            # on the far side, and the run itself is not wrong, only pointless.
            self.logger.warning(
                f"{type(self).__name__} does not override `_ingest`, and the script "
                f"{template!r} names no tool; the round trip will run and discard its result."
            )
        return self._run(objects, request)

    @classmethod
    def resolve_save_path(cls, out_path: str, extension: str = "") -> str:
        """Absolute *out_path*, ending as the file written there does.

        Parameters:
            out_path: Where the run is asked to write.
            extension: What the script that writes it declares (its header's
                ``Extension``, :meth:`declared`), where it declares one.

        Returns:
            The path as it is where it ends in *extension* or one of
            :attr:`save_extensions`; else with *extension* appended, or the first
            of :attr:`save_extensions` for a script that declares none.
        """
        path = os.path.abspath(os.path.expanduser(os.path.expandvars(str(out_path))))
        accepted = tuple(ending.lower() for ending in (*cls.save_extensions, extension) if ending)
        if accepted and not path.lower().endswith(accepted):
            path += extension or cls.save_extensions[0]
        return path

    def render_template(
        self, template: str, payload_path: str, params: Dict[str, Any]
    ) -> Optional[str]:
        """Render *template*'s body with *payload_path* + *params* (no launch).

        A convenience for previewing/testing the rendered script. *params* is used
        as-is (already merged by the caller).
        """
        return self.deliverer.render(
            self,
            Payload(primary=payload_path),
            HandoffRequest(template=template, params=params),
        )

    # ------------------ Template helpers (for the slot/UI layer) ------------
    @property
    def modes(self) -> Tuple[str, ...]:
        """Every mode this bridge can deliver: the registry's, :attr:`spec`'s first."""
        return tuple(self.deliverers or ()) or tuple(self.spec.modes)

    @ClassProperty
    def template_modes_allowed(cls) -> Tuple[str, ...]:
        """The modes a template may declare, read with no bridge made: what the
        specs serve. The first is what a declaration of none of them falls back to,
        so a mode a spec serves is never restated here: one left out would launch a
        blocking template as a send, with no file for it to write."""
        served = [mode for spec in (cls.spec, cls.run_spec) if spec for mode in spec.modes]
        return tuple(dict.fromkeys(served))

    @classmethod
    def template_modes(cls, template_path: Any) -> Tuple[str, ...]:
        """The modes a template declares (``BRIDGE_MODES``)."""
        return script_template.ScriptTemplate.template_modes(template_path, cls.template_modes_allowed)

    @classmethod
    def list_template_modes(cls) -> List[Tuple[str, str]]:
        """``[(stem, mode), ...]`` for the bridge's template directory."""
        return script_template.ScriptTemplate.list_template_modes(
            cls.spec.template_dir, cls.spec.template_extension, cls.template_modes_allowed
        )

    @classmethod
    def list_templates(cls) -> List[Path]:
        """User-visible template paths for the bridge."""
        return script_template.ScriptTemplate.list_templates(
            cls.spec.template_dir, cls.spec.template_extension
        )

    @classmethod
    def template_path(cls, stem: str) -> Path:
        """The file of the template named *stem*. One place builds it: a path to
        no file reads as a template that declares nothing, so its bake would be
        stopped by the default timeout."""
        return Path(cls.spec.template_dir) / f"{stem}{cls.spec.template_extension}"

    @classmethod
    def template_output_ext(cls, template_path: Any) -> str:
        """The extension of what a template writes (its header's ``Extension``),
        else the first of :attr:`save_extensions`. A template is the one place its
        own contract is written (``ScriptTemplate.declared``)."""
        default = cls.save_extensions[0] if cls.save_extensions else ""
        return script_template.ScriptTemplate.declared(template_path).extension or default

    @classmethod
    def template_output_mode(cls, template_path: Any) -> str:
        """How the path of what a blocking template writes is chosen
        (its header's ``Output``): ``"prompt"``, for a file a person names, or
        ``"auto"``, for one the bridge reads back and nobody opens."""
        return script_template.ScriptTemplate.declared(template_path).output or "prompt"

    @classmethod
    def template_timeout(cls, template_path: Any) -> Optional[float]:
        """The seconds a template may take (its header's ``Timeout``), or ``None``
        for the spec's. Stated by one that outlasts it, such as a lightmap bake: a run
        stopped by the timeout leaves no file, which reads as a bake that failed."""
        return script_template.ScriptTemplate.declared(template_path).timeout


__all__ = [
    "SEND_TO",
    "SAVE_AS",
    "ROUND_TRIP",
    "CARRIER_PARAM",
    "CARRIER_EXTENSIONS",
    "CARRIER_BY_EXTENSION",
    "AppSpec",
    "HandoffRequest",
    "Payload",
    "Deliverer",
    "HandoffBridge",
    "ScriptLaunchSpec",
    "ScriptLaunchDeliverer",
    "ScriptRunDeliverer",
    "ScriptLaunchBridge",
]

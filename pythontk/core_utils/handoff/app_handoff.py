# !/usr/bin/python
# coding=utf-8
"""Generic, Qt-free / DCC-free engine for "export something and hand it to an app".

The reusable backbone the ecosystem's app hand-off bridges share. It is built around
**two orthogonal extension axes** so a single, stable skeleton supports every bridge
shape -- script-launch (a DCC, a UV tool), copy-to-project (an engine), and
launch-or-attach + RPC round-trip (a texturing app, a baker):

* **Template-Method** -- :meth:`HandoffBridge.send` owns the invariant flow:
  ``resolve objects -> preflight -> produce a payload -> deliver -> ingest``. It knows
  nothing about FBX, scripts, RPC, or any specific app. The trailing *ingest* step is
  what makes a **round trip** a mode of the one skeleton rather than a second pipeline:
  every hand-off produces and delivers, and the ones that bring a result back add a
  step instead of forking. It is a plain hook, not a Strategy -- every inbound leg in
  the ecosystem is irreducibly host-specific (re-import and transfer UVs onto the
  originals; rebuild materials from a manifest), so there is no shared algorithm for a
  strategy object to hold.
* **Strategy** -- the *deliver* step is a pluggable :class:`Deliverer`. pythontk ships
  two: :class:`ScriptLaunchDeliverer` (render a template, launch a **fresh** app on it,
  return immediately) and its blocking sibling :class:`ScriptRunDeliverer` (run the
  target headlessly and keep the artifact it wrote -- what makes ``save_as`` a native
  file of the *target* app possible). Other deliverers (an engine's copy-to-Assets,
  an app's RPC) live with their app glue and plug into the same seam.
* **Per-mode strategies** -- :attr:`HandoffBridge.deliverers` maps a request *mode* to
  a deliverer, so one bridge supports three shapes off one export pipeline, with no
  branch in the skeleton: :meth:`~HandoffBridge.send` (``SEND_TO``, a detached launch),
  :meth:`~HandoffBridge.save_as` (``SAVE_AS``, a blocking run that keeps a native file
  of the target's format) and :meth:`~HandoffBridge.round_trip` (``ROUND_TRIP``, a
  blocking run whose artifact the script's tool, else
  :meth:`~HandoffBridge._ingest`, folds back onto the host's objects). The mode
  strings are declared once, in :mod:`.script_template`: each script's ``# Mode:``
  line names them on disk, so a local copy would be a second dialect of a file format.
* **Data, not subclass attrs** -- per-app discovery is an :class:`AppSpec` dataclass;
  the script-launch deliverer is configured by a :class:`ScriptLaunchSpec` dataclass.
  A bridge declares *usage* as data and contributes only what truly differs.

This module is the skeleton: the bridge, its deliverer seam, the request, the payload
and the carrier vocabulary. The script-launch half (the spec, its two deliverers and
:class:`~pythontk.ScriptLaunchBridge`) is :mod:`.script_launch`.

This is the bottom-of-stack rule: no ``maya`` / ``bpy`` / ``PySide`` here. DCC bridges
defer their ``import maya.cmds`` / ``import bpy`` into call bodies so the surface
resolves headlessly.
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    TYPE_CHECKING,
)

from pythontk.core_utils.app_launcher import AppLauncher
from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.core_utils.handoff import script_template, script_tool
from pythontk.core_utils.handoff.handoff_scope import HandoffScope
from pythontk.file_utils._file_utils import FileUtils
from pythontk.file_utils.usd._usd import USD_EXTENSIONS

if TYPE_CHECKING:  # import-time only: the runtime import is deferred into the body
    from pythontk.core_utils.handoff.child_packages import ChildPackages
    from pythontk.file_utils.temp_artifacts import TempArtifacts

# Re-export so callers get the canonical mode constants from one place.
SEND_TO = script_template.SEND_TO
SAVE_AS = script_template.SAVE_AS
ROUND_TRIP = script_template.ROUND_TRIP

#: The request param that picks the payload's interchange format (a *carrier*).
CARRIER_PARAM = "CARRIER"
#: Every carrier a hand-off payload can travel as, ``{carrier: extension}``. Which
#: format the payload is written in is a property of hand-off bridges in general --
#: the same selection can leave as FBX or as USD -- so the vocabulary lives here,
#: once, and a bridge only declares the subset its TARGET can read
#: (:attr:`HandoffBridge.carriers`). The DCC-side mixins turn a carrier into the
#: matching export call; nothing here knows how either format is written.
CARRIER_EXTENSIONS: Dict[str, str] = {"fbx": ".fbx", "usd": ".usd", "ma": ".ma"}
#: The inverse, widened to every spelling a carrier's files come in (a ``.usda``
#: / ``.usdc`` / ``.usdz`` payload is still the ``usd`` carrier) -- what a writer
#: table is keyed on once a path exists (:meth:`HandoffBridge.carrier_of`).
CARRIER_BY_EXTENSION: Dict[str, str] = {
    **{ext: carrier for carrier, ext in CARRIER_EXTENSIONS.items()},
    **{ext: "usd" for ext in USD_EXTENSIONS},
}

#: The request param that picks how a hand-off treats the RIG LOGIC driving what
#: it carries (constraints, IK, drivers, expressions -- what neither carrier has
#: a form for). A vocabulary like the carrier's: one spelling for every panel and
#: every producer, and a bridge declares nothing -- every hand-off offers them all.
RIG_MODE_PARAM = "RIG_MODE"
#: How the receiving import thins the keys a transfer baked, beside the rig's mode:
#: ``None`` keeps every key (a transfer's default), ``True`` is Optimize Keys at its
#: default level, or a level by name (``ForeignSceneHost.normalize_optimize_level``).
REDUCE_KEYS_PARAM = "REDUCE_KEYS"
#: In order, because the FIRST is what an undecided request gets (like
#: :attr:`HandoffBridge.carriers`): ``rig`` carries the rig as a RigGraph beside the
#: motion it makes, so the reader builds it; ``bake`` carries that motion as keys and
#: names the apparatus for the reader to drop; ``raw`` leaves the apparatus in, its
#: logic gone. A bake is the caller's choice, never a default: a rig with one part
#: keyed answers its controls nowhere. The engine is
#: :mod:`pythontk.core_utils.engines.rig_graph`.
RIG_MODES: Tuple[str, ...] = ("rig", "bake", "raw")


class RigChoice(NamedTuple):
    """What a person may have done with a rig as its scene crosses: its *name*, the
    mode the engine takes (:data:`RIG_MODES`), how the keys baked are thinned
    (:data:`REDUCE_KEYS_PARAM`), and its words: *text* takes ``{verb}`` (the act:
    "Convert", "Send"), *note* ``{where}`` the rig is rebuilt ("here", "in <app>")."""

    name: str
    rig_mode: str
    reduce_keys: Optional[str]
    text: str
    note: str


#: The choices, in the order offered, wherever a person is asked. ``"extremes"`` is
#: Optimize Keys at the level made for a bake.
RIG_CHOICES: Tuple[RigChoice, ...] = (
    RigChoice(
        "rig", "rig", None, "Transfer the rig",
        "Rebuilt {where} as editable relationships where it can be; what cannot be keeps its "
        "motion as keys. Keys as set: nothing thinned.",
    ),
    RigChoice(
        "bake", "bake", None, "Bake to keys",
        "Every frame of what the rig moves keyed, the rig's own objects (controls, helpers) left "
        "behind; nothing thinned.",
    ),
    RigChoice(
        "bake_optimize", "bake", "extremes", "Bake to keys + optimize",
        "Baked and the rig left behind, then Optimize Keys at Extremes: each curve's shape in "
        "its fewest keys, a channel that never leaves its default unkeyed.",
    ),
    RigChoice(
        "raw", "raw", None, "{verb} raw",
        "The rig's own objects kept as plain objects, their logic lost; the motion it made keyed "
        "on what it drove.",
    ),
)  # fmt: skip


# --------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class AppSpec:
    """Declarative target-application executable-discovery config (data, not code).

    A frozen dataclass a bridge attaches to declare *how to find* its target app,
    resolved through :meth:`pythontk.AppLauncher.resolve_app_path`. Replaces the pile
    of per-bridge ``EXE_ENV_VARS`` / ``APP_NAMES`` / ``SCAN_GLOBS`` class attributes.
    """

    name: str = "target app"
    env_vars: Tuple[str, ...] = ()
    location_env_vars: Tuple[Tuple[str, Any], ...] = ()  # ((env_var, suffix), ...)
    app_names: Tuple[str, ...] = ()
    scan_globs: Tuple[str, ...] = ()
    not_found_msg: str = ""

    #: Attribute holding the memoized :meth:`resolve` result (see :attr:`path`).
    #: Written through ``object.__setattr__`` -- the dataclass is frozen, and the
    #: cache is derived state, not a field: it stays out of ``__eq__``/``__hash__``
    #: so a spec that has probed still compares equal to one that hasn't.
    _CACHE_ATTR = "_resolved_path"

    @property
    def key(self) -> str:
        """The app's name as a machine's settings spell it (``programs`` of
        :meth:`pythontk.RemoteWorkspace.hosts`): lowercase, no spaces."""
        return self.name.lower().replace(" ", "_")

    def resolve(self) -> Optional[str]:
        """Resolve the executable, first hit wins (env -> find_app -> install scan).

        Uncached by design: this is the "look right now" call a launch path wants.
        Callers asking repeatedly (a visibility gate, a panel init) want :attr:`path`.
        """
        return AppLauncher.resolve_app_path(
            env_vars=self.env_vars,
            location_env_vars=self.location_env_vars,
            app_names=self.app_names,
            scan_globs=self.scan_globs,
        )

    @property
    def path(self) -> Optional[str]:
        """:meth:`resolve`, memoized for this spec instance.

        Discovery is not cheap -- ``find_app`` hits the Windows ``App Paths``
        registry and ``scan_globs`` walks both Program Files roots, measured at
        12-155ms per app (a MISS is the expensive case, since it exhausts every
        stage). Anything that asks repeatedly -- a panel's availability gate,
        which re-runs on every show -- must not pay that each time.

        Specs are module-level singletons attached to their bridge class, so
        per-instance memoization is per-app process-wide without a registry.
        A miss is cached too: "not installed" is the answer that would otherwise
        cost the most to re-derive. Use :meth:`refresh` after an install.
        """
        try:
            return object.__getattribute__(self, self._CACHE_ATTR)
        except AttributeError:
            pass
        found = self.resolve()
        object.__setattr__(self, self._CACHE_ATTR, found)
        return found

    @property
    def available(self) -> bool:
        """Whether the target app is installed (cached -- see :attr:`path`)."""
        return bool(self.path)

    def refresh(self) -> Optional[str]:
        """Discard the memoized :attr:`path` and re-probe. Returns the new value.

        For the case the cache is otherwise wrong about: the user installed the
        app during this session and wants the tool to light up without a restart.
        """
        try:
            object.__delattr__(self, self._CACHE_ATTR)
        except AttributeError:
            pass
        return self.path

    @property
    def not_found_message(self) -> str:
        """A user-facing "couldn't find it" message (custom, or a sensible default)."""
        return self.not_found_msg or f"{self.name} executable not found."


@dataclass
class HandoffRequest:
    """The unit of work threaded through the skeleton.

    *template* / *mode* drive the deliverer; *params* are the merged tunable knob
    values; *extras* carries any per-bridge orchestration knobs (e.g. ``output_dir``,
    ``target``) a richer ``send()`` wrapper wants to pass its producer/deliverer
    without widening the generic signature.
    """

    template: str = "import"
    mode: str = SEND_TO
    params: Dict[str, Any] = field(default_factory=dict)
    extras: Dict[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any = None) -> Any:
        """Read a per-bridge orchestration knob from :attr:`extras`."""
        return self.extras.get(key, default)


@dataclass
class Payload:
    """What :meth:`HandoffBridge._produce` hands to the deliverer.

    *primary* is the main artifact path (typically the exported FBX) and may be
    ``None`` for templates that operate on an already-loaded project and export
    nothing. *extras* carries any side artifacts (material manifest, bake-pairs
    sidecar, staged textures, output dir, ...). A producer returning ``None`` (not a
    ``Payload``) signals a *failed* produce and aborts the hand-off.
    """

    primary: Optional[str] = None
    extras: Dict[str, Any] = field(default_factory=dict)


# ----------------------------------------------------------------------- strategy
class Deliverer:
    """Strategy: hand a produced :class:`Payload` to the target app.

    :meth:`preflight` validates the request *before* the (possibly expensive) produce
    step so a bad mode / missing exe / missing project aborts early. :meth:`deliver`
    performs the hand-off and returns a result dict, or ``None`` on a handled
    (already-logged) failure.
    """

    #: Whether the payload has been read when :meth:`deliver` returns: the run
    #: then removes it (:meth:`HandoffBridge._release_payload`). A launched
    #: app's is read later, and goes from there (``TempArtifacts.reclaim``).
    consumes: bool = False

    def preflight(self, bridge: "HandoffBridge", request: HandoffRequest) -> bool:
        """Validate *request* before producing the payload. Default: always proceed."""
        return True

    def deliver(
        self, bridge: "HandoffBridge", payload: Payload, request: HandoffRequest
    ) -> Optional[Dict[str, Any]]:
        """Hand *payload* to the target app; return a result dict or ``None``."""
        raise NotImplementedError


# ---------------------------------------------------------------------- orchestrator
class HandoffBridge(LoggingMixin):
    """Template-Method base: ``resolve -> preflight -> produce -> deliver``.

    A subclass supplies the polymorphic steps and (optionally) declares its target
    app + deliverer as data:

    * :attr:`app_spec` -- an :class:`AppSpec` (discovery), or override :attr:`app_path`.
    * :attr:`deliverer` -- a :class:`Deliverer` strategy, or override :meth:`_deliver`.
    * :meth:`_resolve_objects` -- read the host selection.
    * :meth:`_produce` -- build the :class:`Payload` (export FBX, sidecars, ...).

    Bridges that expose tunable params override :meth:`params_defaults`. Bridges with a
    richer public ``send()`` (extra app-specific kwargs) override :meth:`send` to pack
    those into :attr:`HandoffRequest.extras` and call :meth:`_run`.
    """

    app_spec: Optional[AppSpec] = None
    deliverer: Optional[Deliverer] = None
    # Per-mode delivery strategies, ``{mode: Deliverer}``. A mode absent here falls back
    # to :attr:`deliverer`, so a single-strategy bridge ignores this entirely. It is the
    # seam a second delivery *shape* plugs into (e.g. the blocking
    # :class:`ScriptRunDeliverer` under ``SAVE_AS`` beside the detached launch under
    # ``SEND_TO``) without touching the skeleton or the existing strategy.
    #
    # ``None``, not ``{}``: a mutable class-level default is shared by every subclass
    # that never rebinds it, so one bridge doing ``self.deliverers[mode] = x`` would
    # silently register that strategy on every other bridge in the process.
    deliverers: Optional[Dict[str, Deliverer]] = None
    # When False, an empty selection is allowed (e.g. a template that targets an
    # already-loaded project and exports nothing).
    requires_objects: bool = True
    # Temp payload filename stem (``<prefix>_<tag>.fbx``). Also the namespace
    # the run scratch is allocated in -- see :meth:`_scratch_dir`.
    payload_prefix: str = "handoff"
    # Carriers (see :data:`CARRIER_EXTENSIONS`) this bridge can produce AND its
    # target can read, in preference order: the first is what a request that
    # doesn't choose gets, and a request asking for any other is refused in
    # :meth:`_run` before anything is exported. A single entry means the bridge
    # offers no choice (a target that only reads FBX). Declared as data so a
    # panel can render the choice from the same tuple the engine enforces.
    carriers: Tuple[str, ...] = ("fbx",)

    #: The toolkit the target's scripts run on, by its import name; ``None`` where
    #: they run on the target alone. The sender brings it (:attr:`toolkit`).
    target_package: Optional[str] = None
    #: What a hand-off still does where that toolkit is absent, for the question a person
    #: is asked (``ChildPackages.without``); "" where nothing goes on without it.
    target_without: str = ""

    # Modes whose staged artifacts the run itself CONSUMES, so it may delete
    # them -- a blocking round trip that relocates its real output somewhere
    # durable. See :meth:`_scratch_policy`, which reads this; the panel-side
    # twin is ``uitk.ParamPanelSlots.TRANSIENT_OUTPUT_MODES``, which stops the
    # same run inheriting a durable Output Dir it would then delete.
    scoped_scratch_modes: Tuple[str, ...] = ()

    # ``HandoffRequest.extras`` keys the run scratch rides on. Underscored and
    # documented as private: no deliverer reads them, and a bridge stamping its
    # own key here would collide with the produce/ingest pair's bookkeeping.
    _SCRATCH_STORE_KEY = "_scratch_store"
    _SCRATCH_ROOT_KEY = "_scratch_root"

    #: The scene records this run's file went without, by key, each with why
    #: (``ExportSnapshot.lost``), as :meth:`_published` found them.
    _lost_records: Mapping[str, str] = {}

    def __init__(self, app_path: Optional[str] = None):
        super().__init__()
        self._app_path = app_path

    # ------------------ The target's toolkit --------------------------------
    @property
    def toolkit(self) -> Optional["ChildPackages"]:
        """The :attr:`target_package` and the pythontk it runs on: where they are,
        whether a fetch would bring them, and the fetch. ``None`` without one."""
        from pythontk.core_utils.handoff.child_packages import ChildPackages

        return ChildPackages(self.target_package, without=self.target_without) if self.target_package else None

    def toolkit_context(self, landing: Any) -> Dict[str, str]:
        """The render context of a script that uses :attr:`toolkit`: ``TOOLKITS``, the
        lines that let the target import it (:meth:`ScriptTemplate.import_text`); and
        ``LANDING``, those lines and the text of *landing*, the file the scripts that
        land a scene share. Such a script runs either way: *landing* does what the
        target can alone where the toolkit is not to be found."""
        lines = script_template.ScriptTemplate.import_text(self.toolkit.roots())
        with open(landing, encoding="utf-8") as fh:
            return {"TOOLKITS": lines, "LANDING": lines + fh.read()}

    # ------------------ Executable discovery (data-driven) ------------------
    @property
    def app_path(self) -> Optional[str]:
        """Resolved target executable (cached), or ``None``.

        Resolves from :attr:`app_spec` on first access; override the property (or set
        :attr:`app_path`) for targets whose discovery doesn't fit the env/scan model.
        """
        if not self._app_path and self.app_spec is not None:
            self._app_path = self.app_spec.resolve()
        return self._app_path

    @app_path.setter
    def app_path(self, value: Optional[str]) -> None:
        self._app_path = value

    @property
    def headless_app_path(self) -> Optional[str]:
        """Executable for a BLOCKING/headless run; defaults to :attr:`app_path`.

        Most targets are one binary run two ways (``blender`` vs ``blender
        --background``). Maya is not: the GUI ``maya.exe`` is the interactive target
        while a headless run belongs in ``mayapy``, so that bridge overrides this and
        derives the interpreter from whatever :attr:`app_path` resolved to -- an
        explicit user path still drives both.
        """
        return self.app_path

    # ------------------ Parameters ------------------------------------------
    #: Resolves a parameter key a caller or a saved preset may still spell the
    #: retired way to its live key -- a :meth:`~pythontk.Deprecation.values`
    #: resolver (wrapped in ``staticmethod``), so each retirement is on the
    #: deprecation roster from import and warns when used.  ``None``: no key
    #: was ever renamed.  :meth:`merge_params` applies it.
    param_aliases: Optional[Callable[[str], str]] = None

    def params_defaults(self) -> Dict[str, Any]:
        """Return ``{key: default}`` for the bridge's tunable params (default empty)."""
        return {}

    def merge_params(self, params: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Merge *params* over :meth:`params_defaults` (user values win).

        A value under a key :attr:`param_aliases` retires moves to the live
        key -- before the merge, so the live key's default cannot shadow it --
        unless the live key was given too, which then wins.
        """
        given = dict(params or {})
        resolve = self.param_aliases
        if resolve is not None:
            for key in list(given):
                live = resolve(key)
                if live != key:
                    value = given.pop(key)
                    given.setdefault(live, value)
        merged = self.params_defaults()
        merged.update(given)
        return merged

    # ------------------ Carrier ---------------------------------------------
    def carrier(self, request: HandoffRequest) -> str:
        """The carrier *request* travels as: ``params["CARRIER"]``, else the first of
        :attr:`carriers`. Lower-cased; NOT validated -- :meth:`_run` refuses a
        carrier the bridge doesn't offer, so a producer never sees one."""
        chosen = request.params.get(CARRIER_PARAM) or self.carriers[0]
        return str(chosen).strip().lower()

    def payload_extension(self, request: HandoffRequest) -> str:
        """The file extension of *request*'s carrier (``".fbx"`` / ``".usd"``)."""
        return CARRIER_EXTENSIONS[self.carrier(request)]

    @staticmethod
    def carrier_of(path: str) -> str:
        """The carrier a payload *path* names, by extension (``"fbx"`` / ``"usd"``).

        The key a producer's writer table is looked up with, so a bridge that
        stages its own payload path only has to name it right and every writer
        stays a one-entry addition. Raises ``ValueError`` for an extension no
        carrier owns -- a path like that is a bug upstream, never a silent FBX.
        """
        ext = os.path.splitext(str(path))[1].lower()
        try:
            return CARRIER_BY_EXTENSION[ext]
        except KeyError:
            raise ValueError(
                f"No hand-off carrier writes {ext or '<no extension>'!r} "
                f"({', '.join(sorted(CARRIER_BY_EXTENSION))})."
            ) from None

    # ------------------ Orchestration ---------------------------------------
    def send(
        self,
        objects: Optional[List[Any]] = None,
        *,
        template: str = "import",
        mode: str = SEND_TO,
        params: Optional[Dict[str, Any]] = None,
        **extras: Any,
    ) -> Optional[Dict[str, Any]]:
        """Export *objects* and hand them to the target app (one-way).

        Returns the deliverer's result dict on success, or ``None`` on a handled
        failure (always logged). ``objects=None`` uses the host's current selection.
        A send that went without a scene record it could not state says so last,
        and names it under the result's ``lost_records``.
        Extra keyword args ride along in :attr:`HandoffRequest.extras`.
        """
        request = HandoffRequest(
            template=template,
            mode=mode,
            params=self.merge_params(params),
            extras=extras,
        )
        return self._run(objects, request)

    def _run(
        self, objects: Optional[List[Any]], request: HandoffRequest
    ) -> Optional[Dict[str, Any]]:
        """The invariant skeleton; the public ``send()`` wrappers funnel through here."""
        self._lost_records = {}
        resolved = self._resolve_objects(objects)
        if self.requires_objects and not resolved:
            self.logger.error(f"No valid objects supplied for '{request.mode}'.")
            return None

        # A carrier the target can't read is a failed hand-off however well the
        # export goes, so it is refused here, before the export is paid for. An
        # unknown spelling is refused too rather than mapped to the default: the
        # caller asked for something specific and would otherwise get FBX silently.
        carrier = self.carrier(request)
        if carrier not in self.carriers or carrier not in CARRIER_EXTENSIONS:
            self.logger.error(
                f"Carrier '{carrier}' is not one this hand-off offers "
                f"({', '.join(self.carriers)})."
            )
            return None

        # What shapes the payload and takes the result: the bridge alone, or the tool
        # the script names. One it asks for and the bridge has not stops the run here.
        try:
            tool = self._tool(request)
        except ValueError as error:
            self.logger.error(str(error))
            return None

        # Preflight lets the deliverer abort (bad mode, missing exe, missing project)
        # *before* the potentially expensive produce step.
        if not self._preflight(resolved, request):
            return None

        try:
            payload = tool.produce(resolved, request)
        except Exception as e:  # noqa: BLE001
            self.logger.error(f"Failed to produce the export payload: {e}")
            return None
        if payload is None:  # producer signaled a handled failure
            return None

        result = self._deliver(payload, request)
        if result is None:  # deliverer signaled a handled failure
            return None

        # The return leg. A one-way hand-off's default ingest is the identity, so
        # send-only bridges pay nothing for the step existing.
        ingested = tool.land(result, resolved, payload, request)
        if ingested is not None:
            # The run completed end to end, so a scoped scratch has served its
            # purpose. HERE rather than in ``_ingest``: that hook is routinely
            # overridden (and legitimately without calling ``super()``), and an
            # invariant a subclass can silently skip is not an invariant. A
            # failure anywhere above -- including a return leg that reports one
            # by returning ``None`` -- leaves the scratch on disk to inspect.
            self._discard_scratch(request, ingested)
            deliverer = self._deliverer_for(request)
            if deliverer is not None and deliverer.consumes:
                self._release_payload(payload.primary)
            if self._lost_records:
                ingested["lost_records"] = list(self._lost_records)
                self.logger.warning(
                    f"Done, without {', '.join(self._lost_records)}: "
                    + " ".join(self._lost_records.values())
                )
        return ingested

    def _tool(self, request: HandoffRequest) -> "script_tool.ScriptTool":
        """A hook. What shapes *request*'s payload and takes its result: the bridge alone
        (:meth:`_produce`, :meth:`_ingest`). A bridge that runs scripts answers
        with the tool the script names (``ScriptLaunchBridge.tool``).

        Raises:
            ValueError: The script asks for a tool the bridge has not.
        """
        return script_tool.PureScriptTool(self)

    def _deliverer_for(self, request: HandoffRequest) -> Optional[Deliverer]:
        """The strategy for *request*'s mode: :attr:`deliverers`, else :attr:`deliverer`."""
        return (self.deliverers or {}).get(request.mode) or self.deliverer

    def _preflight(self, objects: List[Any], request: HandoffRequest) -> bool:
        """A hook. Validate the request before producing. Delegates to the deliverer.

        A bridge with no deliverer for the mode and no ``_deliver`` of its own
        has nowhere to send the payload, so it refuses here, before the export
        is paid for: a bridge whose delivery the caller attaches (``deliverer=``)
        says what is missing instead of exporting and then raising.
        """
        deliverer = self._deliverer_for(request)
        if deliverer is not None:
            return deliverer.preflight(self, request)
        if type(self)._deliver is HandoffBridge._deliver and "_deliver" not in vars(
            self
        ):
            self.logger.error(
                f"{type(self).__name__} has no deliverer for mode "
                f"'{request.mode}': attach one (deliverer=) before sending."
            )
            return False
        return True

    def _deliver(
        self, payload: Payload, request: HandoffRequest
    ) -> Optional[Dict[str, Any]]:
        """A hook. Hand the produced *payload* to the target app via the deliverer strategy."""
        deliverer = self._deliverer_for(request)
        if deliverer is None:
            raise NotImplementedError(
                "Set a `deliverer` Strategy or override `_deliver()`."
            )
        return deliverer.deliver(self, payload, request)

    def _make_payload_path(self, extension: str = ".fbx") -> str:
        """Return a unique temp payload path (``<payload_prefix>_<tag><extension>``).

        Detached policy: the launched app reads the payload after we return, so
        there is no deterministic delete — allocation instead sweeps *stale*
        same-prefix payloads from prior sessions (see :class:`TempArtifacts`).
        """
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        cached = getattr(self, "_payload_artifacts", None)
        if cached is None or cached.prefix != self.payload_prefix:
            cached = TempArtifacts(self.payload_prefix, policy="detached")
            self._payload_artifacts = cached
        return cached.path(extension=extension)

    def _release_payload(self, path: Optional[str]) -> bool:
        """Delete a payload THIS bridge minted, once its consumer is done with it.

        The counterpart of :meth:`_make_payload_path`, for the hand-offs the
        detached policy cannot serve: a blocking run consumes its own payload
        inside a single call (:attr:`Deliverer.consumes`; the WebXR preview
        converts the FBX to GLB and publishes it). Every other bridge launches
        an app that reads the payload AFTER we return.

        Refuses anything this bridge did not allocate, so a deliverer -- a
        pluggable strategy holding a path it did not create -- cannot delete a
        producer's durable file. Paired here rather than left to the caller so
        the store stays this class's business: a bridge that allocates
        differently overrides both halves together.

        Takes everything beside it under its name (``TempArtifacts.family``).
        An FBX SDK import writes ``<stem>.fbm``, the textures the FBX embedded
        EXTRACTED AGAIN, so roughly the size of the payload: measured on a
        production assembly, the 324 MB payload went and a 314 MB ``.fbm``
        stayed. Each is adopted into the store before removal, so the ownership
        rule still holds -- the path is derived from one this bridge minted.

        Returns:
            True when the payload was this bridge's and is now gone.
        """
        store = getattr(self, "_payload_artifacts", None)
        if not path or store is None or not store.release(path):
            return False
        for beside in store.family(path):
            store.release(store.register(beside))
        return True

    # ------------------ Run scratch -----------------------------------------
    def _scratch_policy(self, request: HandoffRequest) -> str:
        """Lifetime for what this run stages: a :class:`TempArtifacts` policy.

        ``"detached"`` (the default) is the only sound answer for a hand-off the
        target app reads AFTER we return: there is no completion signal, so
        nothing may delete, and allocation sweeps stale leftovers by age instead.

        Return ``"scoped"`` for a run that CONSUMES what it stages -- a blocking
        round trip whose real output is relocated somewhere durable. The
        skeleton (:meth:`_run`) then removes the scratch once the run completes
        end to end, and KEEPS it on any failure, so a broken run stays
        inspectable and the age-gated sweep reclaims it later (a host that dies
        mid-run would skip any ``finally``).

        Reads :attr:`scoped_scratch_modes`, so the ordinary case is one line of
        DATA on the bridge; override this only for a policy the mode alone
        cannot express.

        Opting into ``"scoped"`` for a run whose real output can land INSIDE the
        scratch means also overriding :meth:`_delivered_paths` -- otherwise the
        cleanup takes that output with it.
        """
        return "scoped" if request.mode in self.scoped_scratch_modes else "detached"

    def _run_scratch(self, request: HandoffRequest) -> "TempArtifacts":
        """The temp store this run allocates its scratch directories from.

        One store per run, memoized on the request, so every directory the run
        opens shares one lifetime and one cleanup.
        """
        from pythontk.file_utils.temp_artifacts import TempArtifacts

        store = request.extras.get(self._SCRATCH_STORE_KEY)
        if store is None:
            store = TempArtifacts(
                self.payload_prefix, policy=self._scratch_policy(request)
            )
            request.extras[self._SCRATCH_STORE_KEY] = store
        return store

    def _scratch_dir(self, request: HandoffRequest, name: str) -> str:
        """Return this run's scratch directory called *name*, created.

        The ``mkdtemp`` replacement for staging a hand-off: what it adds over a
        raw allocation is an owner (see :meth:`_scratch_policy`) and a swept
        prefix namespace, so an abandoned directory is collected on a later run
        rather than leaking forever.
        """
        store = self._run_scratch(request)
        # Every run takes a unique ROOT, whatever its policy: two hosts running
        # at once must not share -- or delete -- one directory, and a detached
        # send must not rewrite the files an app launched by the last one is
        # still reading (one FIXED folder per bridge did). Nothing deletes a
        # detached root; the store's age sweep bounds the generations. The
        # readable names live inside it, so a root kept after a failure still
        # says what the run staged.
        root = request.extras.get(self._SCRATCH_ROOT_KEY)
        if root is None:
            root = store.dir_path()
            request.extras[self._SCRATCH_ROOT_KEY] = root
        target = os.path.join(root, name)
        os.makedirs(target, exist_ok=True)
        return target

    # ------------------ What a producer writes ------------------------------
    def _run_output(self, request: HandoffRequest, name: str) -> Tuple[str, str]:
        """``(folder, file stem)`` this run writes under, the folder created: the
        *request*'s ``output_dir`` / ``output_name``, else its scratch and *name*. Both
        are put on the request, so what delivers reads the ones that were produced."""
        folder = request.get("output_dir") or self._scratch_dir(request, "handoff")
        os.makedirs(folder, exist_ok=True)
        name = request.get("output_name") or name
        request.extras.update(output_dir=folder, output_name=name)
        return folder, name

    def _model_payload(self, request: HandoffRequest, name: str, write: Callable[[str], Any]) -> Optional[Payload]:
        """The payload of this run's model, which *write* exports to the path it is handed
        (:meth:`_run_output`, in the *request*'s carrier); ``None`` for a failure, said."""
        folder, name = self._run_output(request, name)
        path = os.path.join(folder, f"{name}{self.payload_extension(request)}")
        written = self._write_model(self.carrier(request).upper(), path, lambda: write(path))
        return Payload(primary=path) if written else None

    def _write_model(self, what: str, path: str, write: Callable[[], Any], count: str = "") -> bool:
        """Run *write*, which exports *what* (named as in a sentence, *count* saying how
        much of it) to *path*, and say so. ``False`` when it raised: a handled failure,
        said, for a producer to act on."""
        self.logger.info(f"Exporting {what}{f' ({count})' if count else ''} ...")
        what = what[:1].upper() + what[1:]
        try:
            write()
        except Exception as e:  # noqa: BLE001 - an exporter raises what it likes
            self.logger.error(f"{what} export failed: {e}")
            return False
        self._say_written(what, path)
        return True

    def _write_sidecar(self, what: str, path: str, data: Any) -> None:
        """Write *data* as JSON to *path*, beside the model it goes with, and say so."""
        FileUtils.write_json(path, data)
        self._say_written(what, path)

    def _add_sidecar(self, payload: Payload, key: str, ending: str, what: str, data: Any) -> Payload:
        """*payload* with *data* written beside its model (:meth:`_write_sidecar`), in the
        model's name with *ending* in place of its extension; the path is the extra *key*."""
        payload.extras[key] = f"{os.path.splitext(payload.primary)[0]}{ending}"
        self._write_sidecar(what, payload.extras[key], data)
        return payload

    def _say_written(self, what: str, path: str) -> None:
        self.logger.info(f"{what} written: {self.logger.log_link(path, 'open', path=path)}")

    def _delivered_paths(self, result: Optional[Dict[str, Any]]) -> List[str]:
        """Paths this run DELIVERED, for the scoped-scratch guard.

        Any one of these inside the run scratch keeps the whole scratch: a
        bridge whose durable destination can fall back to the run's own output
        directory would otherwise delete the very files it just produced.
        Default: none, which is correct for every ``detached`` bridge (nothing
        is ever deleted) and for a scoped run that always relocates its output.
        """
        return []

    def _discard_scratch(self, request: HandoffRequest, result=None) -> None:
        """Remove this run's scratch, unless something it delivered lives in it."""
        store = request.extras.pop(self._SCRATCH_STORE_KEY, None)
        root = request.extras.pop(self._SCRATCH_ROOT_KEY, None)
        if store is None or store.policy != "scoped" or not root:
            return
        for path in self._delivered_paths(result):
            if path and FileUtils.is_under(os.path.abspath(str(path)), os.path.abspath(root)):
                self.logger.warning(
                    f"Scratch folder kept: this run's output landed inside it, "
                    f"so it holds the only copy. Move what you need somewhere "
                    f"permanent -- a later run sweeps this folder: {root}"
                )
                return
        if store.cleanup():
            self.logger.info(f"Staged hand-off artifacts cleaned up: {root}")

    @staticmethod
    def import_roots(*packages: str) -> List[str]:
        """``sys.path`` entries that make *packages* importable in a launched child app.

        A launched app does NOT inherit the parent's importable set. Blender in
        particular ignores ``PYTHONPATH`` outright (verified on 5.1: the variable is
        set in the child's environment and never reaches ``sys.path``), so a template
        that imports a toolkit to do post-import work silently degrades to its
        "toolkit unavailable" branch unless the roots are threaded in explicitly.

        Returns ONLY the roots for the named packages -- never the parent's whole
        ``sys.path``. A cross-version child (Maya's 3.11 -> Blender's 3.13) would
        otherwise get the parent's ``site-packages`` prepended, shadowing the child's
        own stdlib with binary-incompatible modules.

        Namespace-package aware: with a monorepo root on ``sys.path``, ``<repo>/pkg/``
        resolves as an EMPTY namespace module (``__file__ is None``) and its naive
        "parent directory" is the unusable repo root. When the spec has no real
        ``__init__.py`` this looks one level in for the actual package and returns
        that directory instead.

        A folder offers all it holds: a child that must not see the rest is given
        the packages by name (:meth:`package_roots`).
        """
        return list(dict.fromkeys(HandoffBridge.package_roots(*packages).values()))

    @staticmethod
    def package_roots(*packages: str) -> Dict[str, str]:
        """``{package: the folder that holds it}`` for each of *packages* this
        session can import (as :meth:`import_roots` finds them), for
        :meth:`pythontk.ScriptTemplate.import_text`."""
        import os
        import importlib.util

        roots: Dict[str, str] = {}
        for name in packages:
            try:
                spec = importlib.util.find_spec(name)
            except (ImportError, ValueError, ModuleNotFoundError):
                continue
            if spec is None:
                continue

            root = ""
            if spec.origin and os.path.isfile(spec.origin):
                # Real package: <root>/<name>/__init__.py -> <root>
                root = os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))
            else:
                for loc in list(getattr(spec, "submodule_search_locations", []) or []):
                    if os.path.isfile(os.path.join(loc, name, "__init__.py")):
                        root = os.path.abspath(loc)
                        break
            if root:
                roots[name] = root
        return roots

    @staticmethod
    def own_python_folders() -> List[str]:
        """The folders that belong to this process's own Python: its prefixes
        and its per-user site-packages, each ``normcase``-d and ending in a
        separator, so ``normcase(abspath(path)).startswith(folder)`` tests a
        path. What :meth:`child_sys_path` drops."""
        import os
        import site
        import sys

        roots = [sys.prefix, getattr(sys, "base_prefix", sys.prefix)]
        try:  # an embedded Python's `site` may not implement it
            roots.append(site.getusersitepackages())
        except (AttributeError, OSError):
            pass
        folders = [os.path.normcase(os.path.abspath(p)) + os.sep for p in roots if p]
        return list(dict.fromkeys(folders))

    @staticmethod
    def child_sys_path(entries: Optional[Sequence[str]] = None) -> List[str]:
        """The parent's importable set, minus what belongs to the parent's OWN Python.

        The counterpart to :meth:`import_roots`, for the other kind of child. A
        script that runs the SAME app as its parent (a bake, a save-as) wants
        everything the parent can import, not a named subset -- but "the same app"
        holds only while the parent IS that app. Driven from a workspace venv
        instead, handing over the whole ``sys.path`` puts the PARENT's stdlib and
        site-packages ahead of the child's, and a cross-version child dies on the
        first binary module it resolves to the wrong build: measured, a Blender 5.1
        bake driven from a Python 3.11 venv failed with ``ValueError: unsupported
        hash type sha256`` / ``ModuleNotFoundError: _sha512``, a traceback naming
        hashlib from a scene bake.

        Dropping everything under ``sys.prefix`` / ``sys.base_prefix`` -- and under
        the per-user site-packages, which is the parent's Python's too (versioned,
        ``Python311``, and built for it, pywin32's entries included) but lives
        outside every prefix -- is inert in production: the child is the same
        build and already has its own copies of exactly those. Repo roots, which
        live outside all of them, survive: those are what the child actually
        needed from the parent.

        A layered environment puts packages outside every prefix too: ``uv run
        --with`` (the MCP servers' launch) runs an ephemeral environment whose
        ``.pth`` files add the workspace venv and uv's cached archive. So any
        entry inside a ``site-packages`` / ``dist-packages`` folder, or inside a
        virtual environment (a folder holding ``pyvenv.cfg``), is dropped as
        well: it holds packages built for the parent's Python. Measured
        2026-11-10: kept, the workspace venv's 3.11 ``pxr`` led an owned DCC's
        path on Python 3.13 (its own failed to load) and broke another DCC's USD
        plug-in modules.

        COMPOSE it with :meth:`import_roots` when the child must import a named
        toolkit. The parent may only be able to import that toolkit through its own
        ``site-packages`` -- an editable install contributing to a namespace package,
        which is precisely what this drops -- so name the roots rather than hope they
        are already on the list: ``import_roots("blendertk", "pythontk") +
        child_sys_path()``, roots first.

        Also dropped: ``""`` (``sys.path``'s stand-in for the current directory,
        which means a DIFFERENT directory in the child) and any relative entry, for
        the same reason.

        Parameters:
            entries: The path list to filter; defaults to the live ``sys.path``.

        Returns:
            list: Absolute, de-duplicated entries, in the order given.
        """
        import os
        import sys

        prefixes = HandoffBridge.own_python_folders()
        kept: List[str] = []
        for entry in sys.path if entries is None else entries:
            if not entry or not os.path.isabs(entry):
                continue
            absolute = os.path.abspath(entry)
            spelled = os.path.normcase(absolute) + os.sep
            if any(spelled.startswith(prefix) for prefix in prefixes):
                continue
            if HandoffBridge._in_an_environment(absolute):
                continue
            if absolute not in kept:
                kept.append(absolute)
        return kept

    @staticmethod
    def _in_an_environment(path: str) -> bool:
        """Whether *path* lies in a Python environment's package folders: inside
        a ``site-packages`` / ``dist-packages`` folder, or inside a virtual
        environment (a folder holding ``pyvenv.cfg``), itself included."""
        import os

        folder = os.path.abspath(path)
        while True:
            if os.path.basename(folder).lower() in ("site-packages", "dist-packages"):
                return True
            if os.path.isfile(os.path.join(folder, "pyvenv.cfg")):
                return True
            parent = os.path.dirname(folder)
            if parent == folder:
                return False
            folder = parent

    # ------------------ Subclass hooks --------------------------------------
    def _resolve_objects(self, objects):  # pragma: no cover - subclass contract
        """Return the list of objects to export; ``None`` -> host selection."""
        raise NotImplementedError

    def _scene_objects(self) -> Optional[List[Any]]:
        """Everything a WHOLE-SCENE hand-off should carry, or ``None`` if unsupported.

        Used by :meth:`ScriptLaunchBridge.save_as` ("save the scene as ..." means the
        scene, not whatever happens to be selected) and by the ``"all"`` scope of
        :meth:`scope_objects`. ``None`` (the default) means the host
        can't enumerate itself, and the caller falls back to the selection.
        """
        return None

    def export_set(self, objects: Optional[Sequence[Any]] = None) -> List[Any]:
        """What a blocking run of *objects* carries, each as the send itself resolves
        it: the whole scene where none are named ("save the scene as ..." means the
        scene, not whatever is selected), else the ones named.

        Public because a caller that holds one set across both legs of a round trip
        (a tool that lands what it sent) must hold the list the send will make. A host
        that cannot enumerate itself narrows to the selection, as :meth:`scope_objects`
        does.
        """
        if objects is None:
            objects = self._scene_objects()  # None -> the host selection
        return self._resolve_objects(objects)

    def scope_objects(self, scope: str = HandoffScope.SELECTED) -> List[Any]:
        """The objects *scope* resolves to, through the host hooks.

        The scope vocabulary is the ecosystem's, not this bridge's:
        :class:`~pythontk.core_utils.handoff.handoff_scope.HandoffScope`'s
        ``"selected"`` / ``"all"`` / ``"visible"``, resolved by its one
        precedence rule like every other hand-off. Public because a *caller*
        needs the answer: a panel that sends blind cannot tell "nothing
        selected" from "the scene is empty" from "the export failed", and those
        three want three different messages. On the base rather than on one
        kind of bridge, since every panel that sends a host's scope -- a preview
        push, an engine send -- asks it the same question.

        ``"selected"`` is the default AND the fallback for any unknown value:
        an unrecognized scope must never silently WIDEN a send to the whole
        scene. A host that cannot answer a widening hook (either returns
        ``None``) falls back to the selection for the same reason.
        """
        # ``None`` is the skeleton's "the selection" (``_resolve_objects``), so it
        # is what the selection lookup answers -- and a widening hook that cannot
        # enumerate its host (``None``) narrows to it, NOT to an empty scene,
        # which would report a populated scene as nothing to send.
        objects = HandoffScope.resolve(
            scope,
            selected=lambda: None,
            all=self._scene_objects,
            visible=self._visible_objects,
        )
        return self._resolve_objects(objects)

    def _visible_objects(self) -> Optional[List[Any]]:
        """Everything CURRENTLY VISIBLE, or ``None`` if unsupported.

        The sibling of :meth:`_scene_objects`, and deliberately next to it: both are
        the same kind of thing -- a host read that widens a hand-off past the
        selection -- and the scope vocabulary every bridge panel offers
        (:meth:`uitk.bridge.Parameters.scope_spec`) names exactly these two plus the
        selection. Split apart, the visible read grew a second copy in each DCC's
        bridge-slots base while the whole-scene read stayed here.

        ``None`` (the default) means the host can't answer, and the caller falls back
        to the selection -- never to the whole scene, which would silently WIDEN a
        hand-off the user deliberately narrowed.
        """
        return None

    def _produce(
        self, objects, request: HandoffRequest
    ) -> Optional[Payload]:  # pragma: no cover
        """Build and return the :class:`Payload` (``None`` aborts the hand-off)."""
        raise NotImplementedError

    @contextlib.contextmanager
    def _published(self, bracket: ContextManager[Any]) -> Iterator[Any]:
        """*bracket* around a send's write, one that does not open stopping the
        send in words that say so: a file is written with what the scene says
        now, or not at all, never with the records of an earlier publish.

        An error of the write inside the block goes on as it was raised. A
        record the publish lost is the run's to name (:attr:`_lost_records`).

        Parameters:
            bracket: The host's export bracket, opened with the send's context
                (its ``FbxUtils.export_prepared``); what it yields is yielded.
        """
        with contextlib.ExitStack() as opened:
            try:
                snapshot = opened.enter_context(bracket)
            except Exception as error:
                raise self.unpublished(error, "sent") from error
            if snapshot is not None:  # a send that carries no record publishes none
                self._lost_records = {**self._lost_records, **snapshot.lost}
            yield snapshot

    @staticmethod
    def unpublished(error: BaseException, undone: str) -> RuntimeError:
        """The error that stops a write whose scene records could not be
        published: why, and what was not done for it. Raise it ``from`` *error*.

        Parameters:
            error: What the publish raised.
            undone: What did not happen: ``"sent"`` for a hand-off,
                ``"written"`` for an export.
        """
        return RuntimeError(
            f"The scene's records could not be published, so nothing was {undone}: "
            f"{type(error).__name__}: {error}"
        )

    def _ingest(
        self,
        result: Dict[str, Any],
        objects: List[Any],
        payload: Payload,
        request: HandoffRequest,
    ) -> Optional[Dict[str, Any]]:
        """Bring the delivered result back into the host. Default: pass it through.

        The return leg of a round trip, and the ONLY step that touches host state
        *after* the target app has run. Overriders read what the target wrote (the
        result's ``output``), transfer what came back onto *objects* (the same list
        ``_produce`` exported, so pairing needs no extra bookkeeping), clean up their
        scaffolding, and return an enriched result dict -- or ``None`` to report a
        handled, already-logged failure.

        The hook of a bridge whose return leg is its own. A return leg that
        belongs to one script is that script's tool instead
        (:class:`~pythontk.ScriptTool`, named in the script's header): the bridge
        then holds no word of it. Decided 2026-12-17, in place of "a hook, never a
        strategy": one bridge held a whole tool's send and return, by its script's
        name.
        """
        return result

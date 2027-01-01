# !/usr/bin/python
# coding=utf-8
"""The golden trace every host's export bracket is held to: the order of its steps.

Each host's ``FbxUtils`` keeps its own bracket (``begin_export``, ``end_export``,
``export_prepared``, ``scratch_export``, ``stage``, ``publish``): the core of every
export, too close to its host to share a base class. This is what keeps them one
bracket: the same calls, made on stubs, must run the same steps in the same order
(``Conformance.cases("export_bracket")``). Neither host is the reference; the
trace written here is, and a step only some hosts need is a named trait with its
reason (:attr:`ExportBracketConformance.TRAITS`), which each host's own test says it
has or has not.

A case is ``{"name", "steps"}``. A step is a text, or ``{"trait", "steps"}``: steps
taken inside the guard of a trait, a key of the document's ``traits``. A case read for
the traits a host has is :meth:`ExportBracketConformance.steps`; what the host's
bracket did is :meth:`ExportBracketConformance.trace`, driven on the stubs a test puts
in place (:meth:`ExportBracketConformance.attributes` on its ``FbxUtils``,
:class:`BracketStubStore` for its ``DataNodes``, :meth:`ExportBracketConformance.guard`
for each trait it has).
"""

import contextlib
import random
from typing import Any, Collection, Dict, List, Optional, Union

from pythontk.core_utils.cancel_scope import OperationCancelled
from pythontk.core_utils.engines.scene_export.export_snapshot import ExportContext
from pythontk.core_utils.engines.scene_export.scene_records import SceneRecords, Scope
from pythontk.core_utils.engines.scene_export.scene_store import SceneStoreBase

#: A step of the trace: its text, or the steps inside a trait's guard.
Step = Union[str, Dict[str, Any]]


def _within(trait: str, *steps: Step) -> Step:
    """*steps* inside the guard of *trait*, which some hosts have (``TRAITS``)."""
    return {"trait": trait, "steps": list(steps)}


def _held(*steps: Step) -> Step:
    """*steps* which change neither the selection nor the undo queue: the queue is
    the outer guard, so the selection put back is no step of it either."""
    return _within("undo", _within("selection", *steps))


def _stage(*roles: str) -> Step:
    """The stagers of *roles* prepared: every one, the known ones first, when none
    is named."""
    roles = roles or ("two_way", "one_way", "display", "session")
    return _held(*(f"prepare {{{role}}}" for role in roles))


def _publish(mode: str, *records: str) -> Step:
    """*records* produced under a *mode* context, then what the file states composed
    from them and the scene, which is read and not written."""
    return _held(*(f"produce {record} ({mode})" for record in records), _READ)


#: The scene's own records read, and a tool's stored.
_READ, _STORED = "read the scene", "store in the scene"
#: What has a finish, in reverse; the one-way stager has none.
_FINISHED = ("finish {session}", "finish {display}", "finish {two_way}")
_FINISH = _held(*_FINISHED)
_PIPELINE = ("pipeline", "lightmaps", "materials")


class ExportBracketConformance:
    """The golden trace of a host's export bracket, and what drives one on stubs."""

    #: Text only: nothing to round, so no quantity has a bound.
    TOLERANCE: Dict[str, float] = {}

    #: What the seed names the stagers from: in no order a host could sort them
    #: into, for the order is the one they were declared and registered in.
    NAMES = ("amber", "birch", "cedar", "delta", "ember", "flint", "grove", "heath")

    #: What a host may be that adds a guard to the bracket: what the guard says
    #: on the way in and out, and why a host without the trait goes without it.
    TRAITS: Dict[str, Dict[str, str]] = {
        "selection": {
            "enter": "selection held",
            "leave": "selection put back",
            "why": (
                "The selection is the export set of a selected-only write, and a "
                "node a stager creates replaces it. A host whose "
                "write is handed its objects has nothing to hold."
            ),
        },
        "undo": {
            "enter": "undo off",
            "leave": "undo on",
            "why": (
                "The host records each command, and what a stager changes and puts "
                "back is no step of the person's. An authoring "
                "publish undoes with its tool's edit, so it is recorded. A host "
                "whose undo is a state its operators push records no command."
            ),
        },
    }

    #: Case -> its steps, in the order each host runs the cases.
    TRACE: Dict[str, List[Step]] = {
        # A bracket opened with a context: stage, publish, write, finish. Nothing is
        # stored in the scene, so nothing is put back in it.
        "open": [_stage(), _publish(*_PIPELINE), "write", _FINISH],
        # Opened without one, and a publish inside it: the bracket's all the same.
        "publish_inside": [_stage(), _publish(*_PIPELINE), "write", _FINISH],
        # A bracket inside a bracket stages, publishes and finishes nothing.
        "nested": [
            _stage(),
            _publish(*_PIPELINE),
            "write",
            "write",
            _FINISH,
        ],
        # A publish that raises: what was staged is finished, and the next
        # bracket is an outermost one again.
        "failed_open": [
            _stage(),
            _publish(*_PIPELINE),
            _FINISH,
            "raise",
            _stage(),
            _publish(*_PIPELINE),
            "write",
            _FINISH,
        ],
        # A cancel in a stager's prepare: the bracket never opens, every stager is
        # finished, and the next bracket is an outermost one again.
        "cancelled_open": [
            _stage("two_way", "one_way", "display"),
            _FINISH,
            "raise",
            _stage(),
            _publish(*_PIPELINE),
            "write",
            _FINISH,
        ],
        # The same before any bracket: the writer that staged has nothing to finish.
        "cancelled_stage": [_stage("two_way", "one_way", "display"), _FINISH, "raise"],
        # A cancel in a stager's finish: it runs once more, for what it had not put
        # back yet, the others have theirs, then the cancel goes on up.
        "cancelled_finish": [
            _stage(),
            _publish(*_PIPELINE),
            "write",
            _held("finish {session}", *_FINISHED),
            "raise",
        ],
        # ``only`` with no context publishes those records under a pipeline one.
        "only": [
            _stage(),
            _publish("pipeline", "materials"),
            "write",
            _FINISH,
        ],
        # No write follows it: the stagers of what only the viewport shows and the
        # session's, finished with it.
        "authoring_publish": [
            _within(
                "selection",
                "prepare {display}",
                "prepare {session}",
                "produce lightmaps (authoring)",
                _READ,
                _STORED,
                "finish {session}",
                "finish {display}",
            ),
        ],
        # A publish with no write around it, and none to follow: the same.
        "publish_alone": [
            _held(
                "prepare {display}",
                "prepare {session}",
                "produce lightmaps (pipeline)",
                "produce materials (pipeline)",
                _READ,
                "finish {session}",
                "finish {display}",
            ),
        ],
        # A bracket that names no known stager: those two kinds run all the same.
        "no_known_stager": [
            _stage("display", "session"),
            _publish(*_PIPELINE),
            "write",
            _held("finish {session}", "finish {display}"),
        ],
        # A writer that stages and publishes before its bracket opens (the Scene
        # Exporter): the publish leaves the stagers down, the bracket finishes
        # them.
        "publish_before": [
            _stage(),
            _publish(*_PIPELINE),
            _stage(),
            "write",
            _FINISH,
        ],
        # A tool registers its stager again while it stands: nothing of the new one
        # is prepared, so the next publish prepares it, and finishes it.
        "registered_again": [
            _stage(),
            _held(
                "prepare {session}",
                "produce lightmaps (pipeline)",
                "produce materials (pipeline)",
                _READ,
                "finish {session}",
            ),
            _stage(),
            "write",
            _FINISH,
        ],
        # A throwaway write: a bracket opened inside it prepares nothing.
        "scratch": ["write"],
        # The write raises: the bracket closes as it would have, then the raise.
        "write_raises": [
            _stage(),
            _publish(*_PIPELINE),
            "write",
            _FINISH,
            "raise",
        ],
    }

    # ------------------------------------------------------------ the document
    @classmethod
    def cases(cls, seed: int = 0) -> Dict[str, Any]:
        """The conformance document: ``{"tolerance", "stagers", "traits",
        "cases"}``.

        Parameters:
            seed: Names the stagers (``stagers``: role -> name).
        """
        roles = ("two_way", "one_way", "display", "session")
        names = random.Random(seed).sample(cls.NAMES, len(roles))
        stagers = dict(zip(roles, names))
        return {
            "tolerance": dict(cls.TOLERANCE),
            "stagers": stagers,
            "traits": {name: dict(said) for name, said in cls.TRAITS.items()},
            "cases": [
                {"name": name, "steps": [cls._named(step, stagers) for step in steps]}
                for name, steps in cls.TRACE.items()
            ],
        }

    @classmethod
    def _named(cls, step: Step, stagers: Dict[str, str]) -> Step:
        """*step* with each stager's role filled in with its name."""
        if isinstance(step, str):
            return step.format(**stagers)
        return _within(step["trait"], *(cls._named(s, stagers) for s in step["steps"]))

    @classmethod
    def steps(cls, case: Dict[str, Any], traits: Collection[str] = ()) -> List[str]:
        """What the bracket of a host with *traits* does in *case*, flat: the
        guard of a trait it has says its way in and out, any other is left out.

        Parameters:
            case: One of the document's ``cases``, or a guarded step of one.
            traits: The keys of :attr:`TRAITS` the host has.
        """
        flat: List[str] = []
        for step in case["steps"]:
            flat += [step] if isinstance(step, str) else cls.steps(step, traits)
        if case.get("trait") not in traits:
            return flat
        said = cls.TRAITS[case["trait"]]
        return [said["enter"], *flat, said["leave"]]

    # ------------------------------------------------------------ the host's run
    @classmethod
    def attributes(cls, seed: int = 0) -> Dict[str, Any]:
        """What a test puts on its host's ``FbxUtils`` for :meth:`trace`: the
        stubs as its tables, and a context that reads no scene. Its ``HOST`` is
        none a tool registers for, so no installed tool's hooks join them.

        Parameters:
            seed: The document's.
        """
        stagers = cls.cases(seed)["stagers"]
        BracketStubs.stagers = stagers
        here = (__name__, BracketStubs.__name__)
        return {
            "HOST": "conformance",
            "STAGERS": {
                stagers["two_way"]: (*here, "prepare_two_way", "finish_two_way"),
                stagers["one_way"]: (*here, "prepare_one_way", None),
                stagers["display"]: (*here, "prepare_display", "finish_display"),
            },
            "DISPLAY_STAGERS": (stagers["display"],),
            "PRODUCERS": {
                SceneRecords.MATERIALS: (*here, "produce_materials"),
                SceneRecords.LIGHTMAPS: (*here, "produce_lightmaps"),
            },
            "export_context": staticmethod(BracketStubs.context),
        }

    @classmethod
    @contextlib.contextmanager
    def guard(cls, trait: str):
        """The stub of the guard a host with *trait* (a key of :attr:`TRAITS`) has."""
        said = cls.TRAITS[trait]
        BracketStubs.log.append(said["enter"])
        try:
            yield
        finally:
            BracketStubs.log.append(said["leave"])

    @classmethod
    def trace(cls, bracket: Any, name: str) -> List[str]:
        """What *bracket* does in the case *name*, on the stubs.

        Parameters:
            bracket: The host's ``FbxUtils``, with :meth:`attributes` on it.
            name: A key of :attr:`TRACE`.
        """
        stubs = BracketStubs
        stubs.log, stubs.cancels = [], None
        BracketStubStore.reset()
        own = BracketStubStore.lightmaps()
        session = stubs.stagers["session"]
        bracket.register_export_stager(
            session, prepare=stubs.prepare_session, finish=stubs.finish_session
        )
        try:
            getattr(cls, f"_run_{name}")(bracket, stubs.context(), stubs.write)
        except (BracketStubError, OperationCancelled):
            stubs.log.append("raise")
        finally:
            bracket.unregister_export_stager(session)
        if BracketStubStore.lightmaps() != own:
            stubs.log.append("the scene's lightmaps lost")
        return stubs.log

    # The calls of each case.
    @staticmethod
    def _run_open(bracket, ctx, write):
        with bracket.export_prepared(ctx):
            write()

    @staticmethod
    def _run_publish_inside(bracket, ctx, write):
        with bracket.export_prepared():
            bracket.publish(ctx)
            write()

    @staticmethod
    def _run_nested(bracket, ctx, write):
        with bracket.export_prepared(ctx):
            with bracket.export_prepared(ctx, only=[SceneRecords.LIGHTMAPS]):
                write()
            write()

    @classmethod
    def _run_failed_open(cls, bracket, _ctx, write):
        ctx = BracketStubs.context(ExportContext.PIPELINE)
        BracketStubStore.refuses = True
        try:
            bracket.begin_export(ctx)
        except BracketStubError:
            BracketStubs.log.append("raise")
        BracketStubStore.refuses = False
        cls._run_open(bracket, ctx, write)

    @classmethod
    def _run_cancelled_open(cls, bracket, ctx, write):
        BracketStubs.cancels = "prepare display"
        try:
            bracket.begin_export(ctx)
        except OperationCancelled:
            BracketStubs.log.append("raise")
        BracketStubs.cancels = None
        cls._run_open(bracket, ctx, write)

    @staticmethod
    def _run_cancelled_stage(bracket, _ctx, _write):
        BracketStubs.cancels = "prepare display"
        bracket.stage()

    @classmethod
    def _run_cancelled_finish(cls, bracket, ctx, write):
        BracketStubs.cancels = "finish session"
        cls._run_open(bracket, ctx, write)

    @staticmethod
    def _run_only(bracket, _ctx, write):
        with bracket.export_prepared(only=[SceneRecords.MATERIALS]):
            write()

    @staticmethod
    def _run_authoring_publish(bracket, _ctx, _write):
        bracket.publish(BracketStubs.context(ExportContext.AUTHORING))

    @staticmethod
    def _run_publish_alone(bracket, ctx, _write):
        bracket.publish(ctx)

    @staticmethod
    def _run_no_known_stager(bracket, ctx, write):
        with bracket.export_prepared(ctx, stagers=()):
            write()

    @staticmethod
    def _run_publish_before(bracket, ctx, write):
        bracket.stage()
        bracket.publish(ctx)
        with bracket.export_prepared():
            write()

    @staticmethod
    def _run_registered_again(bracket, ctx, write):
        bracket.stage()
        bracket.register_export_stager(
            BracketStubs.stagers["session"], prepare=BracketStubs.prepare_session
        )
        bracket.publish(ctx)
        with bracket.export_prepared():
            write()

    @classmethod
    def _run_scratch(cls, bracket, ctx, write):
        with bracket.scratch_export():
            cls._run_open(bracket, ctx, write)

    @staticmethod
    def _run_write_raises(bracket, ctx, write):
        with bracket.export_prepared(ctx):
            write()
            raise BracketStubError("the write failed")


class BracketStubError(RuntimeError):
    """What a stub raises where a case has something fail."""


class BracketStubs:
    """The stagers, producers and write a bracket is driven on: each only says
    when it ran, into :attr:`log`. A class, for a table's row names one."""

    log: List[str] = []
    #: What the scene's lightmaps are.
    LIGHTMAPS = {"objects": [{"name": "near"}, {"name": "far"}]}
    #: The document's stagers: role -> name.
    stagers: Dict[str, str] = {}
    #: The phase and role a cancel arrives in, ``"prepare display"``.
    cancels: Optional[str] = None

    @staticmethod
    def context(mode: str = ExportContext.PIPELINE, **decisions: Any) -> ExportContext:
        """A context of *mode* that reads no scene."""
        return ExportContext(mode=mode, **decisions)

    @classmethod
    def write(cls) -> None:
        cls.log.append("write")

    @classmethod
    def _ran(cls, phase: str, role: str) -> None:
        cls.log.append(f"{phase} {cls.stagers[role]}")
        if cls.cancels == f"{phase} {role}":
            raise OperationCancelled()

    @classmethod
    def prepare_two_way(cls) -> None:
        cls._ran("prepare", "two_way")

    @classmethod
    def finish_two_way(cls) -> None:
        cls._ran("finish", "two_way")

    @classmethod
    def prepare_one_way(cls) -> None:
        cls._ran("prepare", "one_way")

    @classmethod
    def prepare_display(cls) -> None:
        cls._ran("prepare", "display")

    @classmethod
    def finish_display(cls) -> None:
        cls._ran("finish", "display")

    @classmethod
    def prepare_session(cls) -> None:
        cls._ran("prepare", "session")

    @classmethod
    def finish_session(cls) -> None:
        cls._ran("finish", "session")

    @classmethod
    def produce_materials(cls, ctx: ExportContext) -> Any:
        """A transient record: the file's alone, never stored."""
        cls.log.append(f"produce materials ({ctx.mode})")
        return SceneRecords.MATERIALS.make({"materials": []})

    @classmethod
    def produce_lightmaps(cls, ctx: ExportContext) -> Any:
        """An authored record, which the scene stores."""
        cls.log.append(f"produce lightmaps ({ctx.mode})")
        return SceneRecords.LIGHTMAPS.make(dict(cls.LIGHTMAPS))


class BracketStubStore(SceneStoreBase):
    """The scene's records in memory, saying when they are read and stored."""

    data: Dict[Scope, Dict[str, str]] = {}
    #: Whether every reading of a whole carrier raises: a scene whose records
    #: cannot be reached.
    refuses: bool = False

    @classmethod
    def reset(cls) -> None:
        """A scene that holds a lightmaps record of its own."""
        cls.refuses = False
        stored = SceneRecords.LIGHTMAPS.make(dict(BracketStubs.LIGHTMAPS)).text
        cls.data = {Scope.DELIVERABLE: {SceneRecords.LIGHTMAPS.key: stored}}

    @classmethod
    def lightmaps(cls) -> Optional[str]:
        """The lightmaps record as the scene stores it."""
        return cls.read(Scope.DELIVERABLE, SceneRecords.LIGHTMAPS.key)

    @classmethod
    def read(cls, scope: Scope, key: str) -> Optional[str]:
        return cls.data.get(Scope(scope), {}).get(key)

    @classmethod
    def write(cls, scope: Scope, key: str, text: Optional[str]) -> Optional[str]:
        if BracketStubs.log[-1:] != [_STORED]:
            BracketStubs.log.append(_STORED)
        held = cls.data.setdefault(Scope(scope), {})
        held.update({key: text} if text else {})
        if not text:
            held.pop(key, None)
        return cls.name(scope)

    @classmethod
    def values(cls, scope: Scope) -> Dict[str, Any]:
        if BracketStubs.log[-1:] not in ([_READ], [_STORED]):
            BracketStubs.log.append(_READ)
        if cls.refuses:
            raise BracketStubError("the store refused")
        return dict(cls.data.get(Scope(scope), {}))

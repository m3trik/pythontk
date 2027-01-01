# !/usr/bin/python
# coding=utf-8
"""One import's landing: the steps every importer runs, declared once.

A file comes into an open scene in steps: the scene itself, what its document says
beside it (materials, lights), the rig its file states, the clock, thinner keys, the records. Each
importer once sequenced those by hand, so the order, the gates, the stop rule and
the wording of a step that failed were written once per importer.

:attr:`SceneLanding.STEPS` states them once, as rows. An importer registers the
part that does each step it has (``{step name: part(landing)}``); a step with no
part there does not run. :meth:`SceneLanding.run` builds the plan
(:class:`~pythontk.ManifestPlan`, in :attr:`~pythontk.HandoffManifest.LANDING`'s
order) from the rows that pass their gates, and runs it under one progress and
stop protocol.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

from pythontk.core_utils.cancel_scope import OperationCancelled
from pythontk.core_utils.handoff.manifest import HandoffManifest
from pythontk.core_utils.handoff.manifest_plan import ManifestPlan

__all__ = ["LandingStep", "SceneLanding"]

#: ``part(landing)``: the work of one step, done on what the landing holds.
Part = Callable[["SceneLanding"], Any]
#: ``progress(done, total, text) -> bool``; ``False`` asks to stop.
Progress = Callable[[int, int, str], Any]


class LandingStep(NamedTuple):
    """One step of a landing.

    Parameters:
        name: What an importer registers its part under.
        stage: Its place in :attr:`~pythontk.HandoffManifest.LANDING`.
        label: Its progress text, and the name a failure is said under.
        section: The document section that admits it; None for a step no section drives.
        asks: The landing option that admits it (truthy); None for a step no option drives.
        when: ``when(landing) -> bool``, a gate neither a section nor an option states.
        best_effort: A failure is said and the landing goes on; without, it is the import's.
    """

    name: str
    stage: str
    label: str
    section: Optional[str] = None
    asks: Optional[str] = None
    when: Optional[Callable[["SceneLanding"], bool]] = None
    best_effort: bool = True


class _SceneLandingInternal:
    """The gates no section or option states, and the stop rule."""

    manifest: Any
    logger: Any
    landed: bool
    _at: Tuple[int, int]

    @staticmethod
    def _holds_records(landing: "SceneLanding") -> bool:
        """Whether the document carries either section the records ride."""
        return landing.manifest.carries(HandoffManifest.SHOTS) or landing.manifest.carries(HandoffManifest.RECORDS)

    def _failed(self, what: str, error: BaseException) -> None:
        """Say a step's failure: the one wording, whoever ran the step."""
        self.logger.warning(f"{what} failed ({error}); skipped.")

    def _heard(self, progress: Optional[Progress]) -> Progress:
        """*progress* under the stop rule: a stop asked for once the scene has landed is
        said once and the landing finishes, since a stop there would leave half of it."""
        asked = False

        def report(done: int, total: int, text: str) -> Any:
            nonlocal asked
            self._at = done, total
            answer = progress(done, total, text) if progress is not None else None
            if answer is not False or not self.landed:
                return answer
            if not asked and done < total:  # the last report has nothing left to stop
                asked = True
                self.logger.warning("Asked to stop after the scene landed; finishing the import (a stop would leave half of it).")
            return None

        return report


class SceneLanding(_SceneLandingInternal):
    """One import, landed in the steps every importer shares.

    Parameters:
        manifest: The document the file carries, as ``HandoffManifest.of`` reads one
            (a manifest, a mapping, a payload's path); None for a file with none.
        parts: ``{step name: part(landing)}``, what does each step here. A step
            with no part does not run; a name no step has is refused.
        options: What the caller asked for, by name: a step's ``asks`` names the one
            that admits it, and a part reads its own.
        logger: Where a step that failed is said.
        labels: ``{step name: text}`` in place of a step's own label, for an importer
            that names the file's kind.

    Raises:
        ValueError: *parts* or *labels* names a step :attr:`STEPS` does not hold.
    """

    #: The name of the step that brings the scene in: until it is done a stop is obeyed,
    #: with nothing imported; from then on the landing finishes.
    SCENE = "scene"
    #: Every step an importer may have, in the order written within a stage.
    STEPS: Tuple[LandingStep, ...] = (
        # The file's own nodes, and the importer's repairs of them (:meth:`attempt`).
        LandingStep(SCENE, "import", "Importing the scene", best_effort=False),
        LandingStep("materials", "import", "Rebuilding materials", section=HandoffManifest.MATERIALS),
        LandingStep("clock", "clock", "Adopting the scene clock", asks="adopt_clock"),
        LandingStep("lights", "lights", "Building the lights", section=HandoffManifest.LIGHTS),
        LandingStep("sky", "lights", "Lighting the world", asks="sky"),
        # The file states its rig: the importer reads it, and says whether there is one to build or strip.
        LandingStep("rig", "rig", "Building the rig", asks="rig"),
        LandingStep("machinery", "machinery", "Removing the baked rig", asks="machinery"),
        # What the rig left loose in the world, once nothing more of it goes.
        LandingStep("root", "machinery", "Hanging the rig from its root", asks="rig"),
        # A rig is built on a node's angles; what is keyed by none is then keyed as it was.
        LandingStep("turns", "machinery", "Keying the quaternions", asks="turns"),
        LandingStep("keys", "keys", "Reducing baked keys", asks="reduce_keys"),
        LandingStep("records", "records", "Landing the scene data", asks="scene_data", when=_SceneLandingInternal._holds_records),
        LandingStep("parked", "records", "Parking the keys kept beside", asks="parked"),
        # What plays is settled: each channel's layers take the place of what they play together.
        LandingStep("layers", "records", "Layering the animation", asks="layers"),
        # What plays each channel plays it in the end: its node's limits hold it as it does.
        LandingStep("limits", "records", "Holding the limits", asks="limits"),
        # Each action is as it will be: those of one clip become one, by its name.
        LandingStep("clips", "records", "Naming the actions", asks="clips"),
        LandingStep("settle", "records", "Settling the records carriers"),
        LandingStep("media", "records", "Moving the textures out of temp", asks="media_home"),
    )

    def __init__(
        self,
        manifest: Any = None,
        *,
        parts: Mapping[str, Part],
        options: Optional[Mapping[str, Any]] = None,
        logger: Any = None,
        labels: Optional[Mapping[str, str]] = None,
    ) -> None:
        known = {step.name for step in self.STEPS}
        unknown = sorted(set(parts) - known) + sorted(set(labels or ()) - known)
        if unknown:
            raise ValueError(f"No landing step is named {', '.join(map(repr, unknown))}; the steps are {', '.join(sorted(known))}.")
        self.manifest = HandoffManifest.of(manifest)
        self.parts: Dict[str, Part] = dict(parts)
        self.options: Dict[str, Any] = dict(options or {})
        self.logger = logger if logger is not None else logging.getLogger(__name__)
        self.labels: Dict[str, str] = dict(labels or {})
        #: What the import made: the scene step sets it, and a later part may replace it.
        self.objects: List[Any] = []
        #: What one part leaves for another, under a name the two share.
        self.kept: Dict[str, Any] = {}
        #: Whether the scene step is done.
        self.landed = False
        self._report: Optional[Progress] = None  # the running landing's, under the stop rule
        self._at = 0, 1  # where the bar stands: what the last report said

    @staticmethod
    def adopts(asked: Union[bool, str, None], has_content: Callable[[], bool]) -> bool:
        """Whether the open scene takes the clock of what lands, stated once for every
        importer: ``True`` always, ``"auto"`` only into a scene holding nothing a person
        made, anything else never.

        Asked before the import: "nothing a person made" is the scene the person had,
        not the one the import fills.

        Parameters:
            asked: What the caller asked for (an importer's ``scene_settings``).
            has_content: Whether the open scene holds anything a person made; called
                only where the answer depends on it.
        """
        return asked is True or (asked == "auto" and not has_content())

    def plan(self) -> ManifestPlan:
        """The steps that will run: each row with a part here whose gates pass, in
        :attr:`~pythontk.HandoffManifest.LANDING`'s order. Its length is what a
        progress bar counts."""
        plan = HandoffManifest.plan(self.manifest, on_error=self._failed, cancel_prefix="Import stopped before")
        for step in self.STEPS:
            part = self.parts.get(step.name)
            if part is None:
                continue
            plan.add(
                step.section,
                self.labels.get(step.name, step.label),
                self._bound(step, part),
                when=(step.asks is None or bool(self.options.get(step.asks))) and (step.when is None or step.when(self)),
                best_effort=step.best_effort,
                stage=step.stage,
            )
        return plan

    def run(self, progress: Optional[Progress] = None, done_label: Optional[str] = "Imported") -> List[Any]:
        """Run the plan; return what the import made.

        Parameters:
            progress: ``progress(done, total, text) -> bool``, called before each step,
                by a part that reports from inside its own (:meth:`tell`), and once at the
                end. ``False`` before the scene has landed stops the import with nothing
                imported; once it has, the landing finishes and the request is said once.
            done_label: The text of the last report; None makes none.

        Raises:
            pythontk.OperationCancelled: *progress* asked to stop before the scene landed.
            Exception: Whatever a step that is not ``best_effort`` raised.
        """
        self._report = self._heard(progress)
        self.plan().run(progress=self._report, done_label=done_label)
        return self.objects

    def tell(self, text: str) -> None:
        """Report *text* from inside a step, at that step's place on the bar and under the
        same stop rule as the reports between steps (:meth:`run`).

        Raises:
            pythontk.OperationCancelled: *progress* asked to stop, and the scene has not
                landed: the scene's part takes back what it made and lets this out.
        """
        if self._report is not None and self._report(*self._at, text) is False:
            raise OperationCancelled(f"Import stopped: {text}")

    def attempt(self, what: str, step: Callable[[], Any]) -> Any:
        """Run *step*, a piece of a part whose failure must not cost the rest of it:
        said as a step's failure is, and None is returned."""
        try:
            return step()
        except Exception as error:  # noqa: BLE001 -- fidelity, never the import
            self._failed(what, error)
            return None

    def _bound(self, step: LandingStep, part: Part) -> Callable[[], Any]:
        """*part* as the plan calls it; the scene step, done, marks the scene landed."""

        def apply() -> Any:
            made = part(self)
            if step.name == self.SCENE:
                self.landed = True
            return made

        return apply

# !/usr/bin/python
# coding=utf-8
"""One :class:`~pythontk.testing.trial.Trial` at work: a scene at a time, and the smallest cause of each fault."""

import contextlib
import io
import logging
import re
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterator,
    List,
    Mapping,
    NamedTuple,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from pythontk.core_utils.operation_catalog.outcome import Issue
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.testing._trial_stage import Options, Scene, Stage
from pythontk.testing.trial_report import TrialReport

if TYPE_CHECKING:
    from pythontk.testing.trial import Trial


class Fault(NamedTuple):
    """What went wrong in one scene, part by part: what each is about, which is the same in any scene (an
    error's type and words, the kind of thing that changed and whose it is, a check's code), and in words."""

    parts: Tuple[Tuple[Any, str], ...]

    @property
    def about(self) -> FrozenSet[Any]:
        return frozenset(about for about, _ in self.parts)

    @property
    def said(self) -> str:
        words = [said for _, said in self.parts]
        return "; ".join(words[:3]) + (f"; and {len(words) - 3} more" if len(words) > 3 else "")

    def only(self, about: FrozenSet[Any]) -> Optional["Fault"]:
        """The parts of it that are about these; ``None`` when there are none."""
        parts = tuple(part for part in self.parts if part[0] in about)
        return Fault(parts) if parts else None


class Run(NamedTuple):
    """One call of a tool: its faults by question, the points it made, and whether its scene was new."""

    found: Dict[str, Fault]
    points: Any
    fresh: bool


class Cause(NamedTuple):
    question: str
    #: The conditions and options it takes, those that are not the plain ones.
    where: Dict[str, Any]
    fault: Fault
    #: Stated by the trial, so it stays, and must hide nothing.
    known: bool = False


class TrialRun:
    """One trial on a stage: its causes as they are found."""

    #: How many times a scene is tried again without what broke it, for what that hid.
    DEPTH = 4
    #: The most causes told of one question: a tool with more is broken, not caught by an odd scene.
    MOST = 12
    #: How far apart, in the unit the host's places are read in, two points are the same one. The
    #: hosts' objects are a few units large.
    TOLERANCE = 0.02

    def __init__(self, trial: "Trial", stage: Stage):
        self.trial, self.stage = trial, stage
        self.causes: List[Cause] = []
        self.scenes: set = set()
        self.runs = 0
        self.seconds = 0.0
        self.default = {name: values[0] for name, values in trial.options.items()}
        #: The options where no condition is paired with them: every two values of them meet.
        self.choices: List[Options] = IterUtils.all_pairs(trial.options) or [{}]
        self._memo: Dict[Any, Run] = {}
        self._judged: set = set()

    # --- one run ---------------------------------------------------------------------------
    @staticmethod
    def _key(scene: Scene, options: Options) -> Any:
        return tuple(scene.items()), tuple(map(id, options.values()))  # the values are the trial's own

    def ask(
        self, scene: Scene, options: Options, tool: Optional[Callable] = None, fresh: bool = False
    ) -> Dict[str, Fault]:
        """What went wrong, by question; what the tool made is kept for :meth:`_made`."""
        key = (self._key(scene, options), tool)
        run = self._memo.get(key) or self._run(scene, options, tool)
        if (run.found or fresh) and not run.fresh:
            # The run before it may have left the scene other than it was by less than a reading
            # shows, so only a new one tells whose fault it is.
            self.stage.key = None
            run = self._run(scene, options, tool)
        self._memo[key] = run
        return run.found

    def _made(self, scene: Scene, options: Options, fresh: bool = False) -> Any:
        """The points of what the tool made or changed; ``None`` when it raised."""
        raised = "raised" in self.ask(scene, options, fresh=fresh)
        return None if raised else self._memo[self._key(scene, options), None].points

    def _run(self, scene: Scene, options: Options, tool: Optional[Callable]) -> Run:
        import numpy as np

        stage, host = self.stage, self.stage.host
        fresh = stage.set(scene)
        self.scenes.add(stage.key)
        self.runs += 1
        # What the trial's tool loses in a plain scene it loses everywhere, and a check can be slow:
        # asked no more.
        lost = {cause.question for cause in self.causes if not (cause.where or cause.known or tool)}
        kept: Dict[str, Callable[[], Sequence[Any]]] = {}
        found: Dict[str, Fault] = {}
        for name, limits in self.trial.keeps.items():
            if name not in lost:
                with self._told_of(found, name, "the check raised "):
                    kept[name] = host.CHECKS[name](list(stage.given), limits)
        call, named = (tool, {}) if tool else (self.trial.tool, self.trial.named(options))
        try:
            with self._silence():
                host.act(lambda objects: call(objects, **named), stage.given)
        except Exception as error:  # the tool's own: what is asked is whether it raises
            # Given what no tool can work on, a said refusal is an answer.
            if not (isinstance(error, ValueError) and host.MAY_REFUSE.intersection(scene)):
                found["raised"] = self._error(error)
        after = host.read()
        others = [k for k in stage.changed(after) if k in stage.before and k not in stage.owned | stage.noise]
        if others:
            found["others"] = self._named(others)
        for name, faults in kept.items() if "raised" not in found else ():
            with self._told_of(found, name, "the check raised "):
                parts = tuple(map(self._part, faults()))
                if parts:
                    found[name] = Fault(parts)
        flat = [v for k, v in after.items() if k[0] in host.PLACES and (k not in stage.before or k in stage.owned)]
        points = np.concatenate([np.zeros(0), *flat]).reshape(-1, 3)
        with self._told_of(found, "undo", "it all, for undo raised "):
            host.undo()
            left = [k for k in stage.changed(host.read()) if k not in stage.noise]
            if left:
                found["undo"] = self._named(left)
        if "undo" in found:
            stage.key = None
        return Run(found, points, fresh)

    @staticmethod
    @contextlib.contextmanager
    def _silence() -> Iterator[None]:
        """What a tool says of its work, once per run, would bury the report."""
        held = logging.root.manager.disable
        logging.disable(logging.CRITICAL)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yield
        finally:
            logging.disable(held)

    @contextlib.contextmanager
    def _told_of(self, found: Dict[str, Fault], question: str, said: str) -> Iterator[None]:
        """An error in what is asked is a fault of that question, in one scene: not the end of the run."""
        try:
            yield
        except Exception as error:
            found[question] = self._error(error, said)

    def _error(self, error: Exception, said: str = "") -> Fault:
        kind, words = type(error).__name__, " ".join(str(error).split())
        return Fault((((kind, self._wording(words)), f"{said}{kind}: {words[:160]}"),))

    def _part(self, fault: Union[str, Issue]) -> Tuple[Any, str]:
        """A check's fault, as a part of one of the trial's."""
        if isinstance(fault, Issue):
            return fault.code, fault.sentence
        return self._wording(fault), fault

    def _named(self, keys: Sequence[Tuple[str, str]]) -> Fault:
        """What changed, each by its kind and whose it is: the given objects', or its name's, in which an
        object given goes by none (an application names what it makes for one after it)."""
        owned = self.stage.owned
        given = sorted({self._bare(name, "") for name in self._given_names()} - {""}, key=len, reverse=True)

        def whose(key: Tuple[str, str]) -> str:
            leaf = "" if key in owned else self._bare(key[1])
            return next((leaf.replace(name, "@", 1) for name in given if leaf.startswith(name)), leaf)

        return Fault(tuple(((key[0], whose(key)), f"{key[1]} ({key[0]})") for key in sorted(keys)))

    def _given_names(self) -> List[str]:
        return [name.partition(".")[0] for name in self.stage.given if isinstance(name, str)]

    @staticmethod
    def _bare(name: str, number: str = ".0123456789") -> str:
        """A name without what it is under, its namespace and its number."""
        return re.split(r"[|:]", name)[-1].rstrip(number)

    def _wording(self, said: str) -> str:
        """A sentence without the names and numbers that one fault gives anew in each scene."""
        placed = (name for kind, name in self.stage.before if kind in self.stage.host.PLACES)
        names = {self._bare(name) for name in (*self._given_names(), *placed)}

        def plain(token: "re.Match") -> str:
            return "@" if names.intersection(map(self._bare, token[0].split("."))) else token[0]

        said = re.sub(r"-?\d+(\.\d+)?(e[-+]?\d+)?", "#", re.sub(r"[\w|:.]+", plain, said))
        return re.sub(r"@(\W+(and\W+)?@)+", "@", said)

    # --- causes ----------------------------------------------------------------------------
    def judge(self, scene: Scene, options: Options, depth: int = DEPTH) -> None:
        """Every fault of this scene, each with its smallest cause; then the same without those, since
        a tool that raises hides what else it would have done. The conditions of the causes are made
        plain one at a time: another fault may need any of the others."""
        key = self._key(scene, options)
        if key in self._judged or self.stage.conditions.why_not(scene):
            return
        self._judged.add(key)
        causes = [
            cause
            for question, fault in self.ask(scene, options).items()
            if not self._full(question)
            for cause in self._causes_of(question, scene, options, fault)
        ]
        if depth:
            for name in dict.fromkeys(name for cause in causes for name in cause.where):
                self.judge(*self._plainer(scene, options, [name]), depth - 1)

    def _full(self, question: str) -> bool:
        return sum(cause.question == question and not cause.known for cause in self.causes) >= self.MOST

    def _plainer(self, scene: Scene, options: Options, names: Sequence[str]) -> Tuple[Scene, Options]:
        """The same with these conditions and options made plain, those tried alone left out."""
        plain = self.stage.plain
        scene = {n: plain[n] if n in names else v for n, v in scene.items() if n not in names or n in plain}
        return scene, {n: self.default[n] if n in names else v for n, v in options.items()}

    def _odd(self, scene: Scene, options: Options) -> Dict[str, Any]:
        """The conditions and options that are not the plain ones."""
        odd = {n: v for n, v in scene.items() if v != self.stage.plain.get(n)}
        return {**odd, **{n: v for n, v in options.items() if v is not self.default[n]}}

    def _at(self, where: Mapping[str, Any]) -> Tuple[Scene, Options]:
        """The otherwise plain scene, and options, of a cause."""
        scene = {**self.stage.plain, **{n: v for n, v in where.items() if n not in self.default}}
        return scene, {n: where.get(n, v) for n, v in self.default.items()}

    @staticmethod
    def _is(question: str, fault: Fault, other: Optional[Fault]) -> bool:
        """Whether *other* is the same fault, met elsewhere: an error of another type is not."""
        return other is not None and (question != "raised" or {k for k, _ in fault.about} == {k for k, _ in other.about})

    def _causes_of(self, question: str, scene: Scene, options: Options, fault: Fault) -> List[Cause]:
        """What a fault of this scene comes of: the known ones that show in it, and what is not theirs.

        One that is to be mended may hide another until it is. A known one stays, so all it does not say
        where it is stated is a fault of its own."""
        within, held = self.stage.conditions.within, {**scene, **options}
        known = [self._known(question, where) for asked, where, _ in self.trial.known if asked == question and within(where, held)]
        known = [cause for cause in known if cause]
        new = fault.about.difference(*(cause.fault.about for cause in known))
        if known and not new:
            return known
        for cause in self.causes:
            if cause.question == question and not cause.known and within(cause.where, held):
                if cause.fault.about & new if known else self._is(question, fault, cause.fault):
                    return [*known, cause]

        def shows(scene: Scene, options: Options) -> Optional[Fault]:
            now = self.ask(scene, options).get(question)
            if known:
                return now and now.only(new)
            return now if self._is(question, fault, now) else None

        return [*known, self._add(question, *self._smallest(scene, options, shows))]

    def _known(self, question: str, where: Mapping[str, Any]) -> Optional[Cause]:
        """A known fault as it shows where it is stated; ``None`` when it does not."""
        for cause in self.causes:
            if cause.known and cause.question == question and cause.where == where:
                return cause
        fault = self.ask(*self._at(where)).get(question)
        return self._add(question, where, fault, known=True) if fault else None

    def _smallest(
        self, scene: Scene, options: Options, shows: Callable[[Scene, Options], Optional[Fault]]
    ) -> Tuple[Dict[str, Any], Fault]:
        """The conditions and options, of these, none of which a fault can do without."""
        fewer = True
        while fewer:
            fewer = False
            for name in self._odd(scene, options):
                plainer = self._plainer(scene, options, [name])
                if not self.stage.conditions.why_not(plainer[0]) and shows(*plainer):
                    (scene, options), fewer = plainer, True
        return self._odd(scene, options), shows(scene, options)

    def _add(self, question: str, where: Mapping[str, Any], fault: Fault, known: bool = False) -> Cause:
        self.causes.append(Cause(question, dict(where), fault, known))
        return self.causes[-1]

    # --- the same where it should not matter -------------------------------------------------
    def alike(self) -> None:
        within = self.stage.conditions.within
        for scene, name, value in self.stage.awry():
            if name in self.trial.depends:
                continue

            def differs(scene: Scene, choice: Options) -> Optional[Fault]:
                # Told against the same scene without the value, whatever else is made plain; and in new
                # scenes, as a fault is (:meth:`ask`).
                pair = {**scene, name: self.stage.plain[name]}, {**scene, name: value}
                return self._apart(*(self._made(one, choice) for one in pair)) and self._apart(
                    *(self._made(one, choice, fresh=True) for one in pair)
                )

            for choice in self.choices:
                self.judge(scene, choice)
                held = {**scene, **choice}
                if not name or self._full("alike") or any(c.question == "alike" and within(c.where, held) for c in self.causes):
                    continue
                if differs(scene, choice):
                    where, fault = self._smallest({**scene, name: self.stage.plain[name]}, choice, differs)
                    order = {**scene, **choice}  # the conditions, then the options, as every cause tells them
                    self._add("alike", {n: value if n == name else where[n] for n in order if n == name or n in where}, fault)

    def _apart(self, a: Any, b: Any) -> Optional[Fault]:
        """How two results differ, in words; ``None`` when they are the same, or one was not made."""
        import numpy as np

        if a is None or b is None or not (len(a) or len(b)):
            return None
        # Nearly every two are the same, point for point, and then nothing below can count one as elsewhere.
        if a.shape == b.shape and (np.abs(a - b) <= 0.5 * self.TOLERANCE).all():
            return None

        def near(some: Any, others: Any, share: float) -> Any:
            """How many of *others* stand where each of *some* does."""
            return (np.abs(some[:, None] - others[None]) <= share * self.TOLERANCE).all(axis=2).sum(axis=1)

        # As many of them in both, so that a copy more or less is seen; counted closer in its own
        # result, or what lies at the edge of the tolerance in one would be missed in the other.
        lone = sum(int((near(x, y, 1.0) < near(x, x, 0.5)).sum()) for x, y in ((a, b), (b, a)))
        return Fault((("points", f"{lone} of {len(a) + len(b)} points are elsewhere"),)) if lone else None

    # --- the answer --------------------------------------------------------------------------
    SAYS = {
        "raised": "raised {}",
        "others": "changed what it was not given: {}",
        "undo": "one undo does not bring back {}",
        "alike": "makes something else, where nothing should: {}",
    }

    def report(self, slow: bool) -> TrialReport:
        met = self._stated(slow)
        issues = [self._issue(cause) for cause in self.causes]
        for i, (question, where, reason) in enumerate(self.trial.known):
            if i not in met:
                issues.append(self._told(question, f"no longer shows, so take it off the known: {reason}", "error", where))
        for question in filter(self._full, dict.fromkeys(cause.question for cause in self.causes)):
            said = f"{question} has {self.MOST} causes told; any more were not looked for"
            issues.append(Issue(code=f"trial.{question}", message=said, location="other scenes"))
        issues.sort(key=lambda issue: issue.severity)
        return TrialReport(self.trial.name, issues, len(self.scenes), self.runs, self.seconds)

    def _stated(self, slow: bool) -> set:
        """The known faults that still show, by their place in the list, or were not looked for."""
        met, same, within = set(), self.stage.conditions.same, self.stage.conditions.within
        for i, (question, where, _) in enumerate(self.trial.known):
            if not slow and any(same(where.get(name), value) for name, value in self.stage.host.SLOW):
                met.add(i)
            elif any(self._excused(question, where, cause) for cause in self.causes):
                met.add(i)
            elif any(cause.question == question and not cause.where for cause in self.causes):
                met.add(i)  # it shows everywhere, so there too, where it is asked no more
            elif question != "alike":  # its conditions may be more than two, which no scene promises to hold
                covered = any(c.question == question and within(c.where, where) for c in self.causes)
                if self.ask(*self._at(where)).get(question) if covered else self._known(question, where):
                    met.add(i)
        return met

    def _excused(self, question: str, stated: Mapping[str, Any], cause: Cause) -> bool:
        """Whether a fault known at *stated* is this one: at just those conditions, for a known fault
        excuses no narrower one. A difference shows only in a scene turned and off its pivot, whose own
        conditions need no stating."""
        if question != cause.question or not self.stage.conditions.within(stated, cause.where):
            return False
        more = cause.where.keys() - stated.keys()
        return not more or question == "alike" and (not stated or more <= self.stage.host.AWRY.keys())

    def _issue(self, cause: Cause) -> Issue:
        question, where, fault, _ = cause
        said = self.SAYS.get(question, question + ": {}").format(fault.said)
        for asked, stated, reason in self.trial.known:
            if self._excused(asked, stated, cause):
                return self._told(question, f"{said} (known: {reason})", "info", where)
        if self.trial.like and question != "alike":
            theirs = self.ask(self._at(where)[0], {}, self.trial.like).get(question)
            if theirs:
                if fault.about <= theirs.about:
                    return self._told(question, f"{said} (the host's own command does too)", "info", where)
                said += f" (the host's own command: {theirs.said})"
        return self._told(question, said, "error", where)

    @staticmethod
    def _told(question: str, message: str, severity: str, where: Mapping[str, Any]) -> Issue:
        place = ", ".join(f"{name}={value}" for name, value in where.items()) or "a plain scene"
        return Issue(code=f"trial.{question}", message=message, severity=severity, location=place)

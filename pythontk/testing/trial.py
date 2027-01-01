# !/usr/bin/python
# coding=utf-8
"""A tool tried over awkward scenes: what broke, and the one or two conditions that broke it.

Property testing (``hypothesis``) was weighed: it draws values at random by the hundred and shrinks what
fails, where a host's scenes are few, slow and named, so they are paired (``IterUtils.all_pairs``), shared
between tools and shrunk by name here.
"""

import itertools
import time
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Type,
    Union,
)

from pythontk.core_utils.operation_catalog.op_context import OpContext
from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.testing._trial_run import TrialRun
from pythontk.testing._trial_stage import Conditions, Options, Scene, Stage
from pythontk.testing.trial_host import PureTrialHost, TrialHost
from pythontk.testing.trial_report import TrialReport


class Trial:
    """Tests a tool over awkward sample scenes: does it raise, change what it was not given, undo whole?

    The scenes hold every pair of the conditions known to break tools. In each it is asked whether the
    tool raised (``raised``), whether anything it was not given changed (``others``) and whether one undo
    brings the scene back (``undo``); then whether its result is the same where it should not matter:
    another unit, name, up axis (``alike``). What it must keep is asked by name (*keeps*). What it must
    *change* stays the tool's own test.

    A trial starts new scenes: run it in an instance of its own.

    Parameters:
        tool: Called with a list of the objects, and the options by name.
        options: The tool's arguments. A list is choices, the first the plain one, each tried with
            every condition and with one another; anything else is given as it is. One named as a
            condition is (``unit``) is told as ``option unit``.
        keeps: Names of the host's ``CHECKS`` (``shape`` in all; ``uvs``, ``motion`` and more in an
            application's), each held to its own limits; by name, others:
            ``{"shape": ptk.ShapeLimits(stray=5), "uvs": None}``.
        like: The host's own command for the job, called with the objects alone. A fault it shows
            too, in the same words, is the host's.
        depends: Those of the host's ``NEUTRAL`` conditions the result rightly follows.
        known: Faults that stay, each ``(question, conditions and options, reason)``, as the report
            places them, and no narrower one: what else goes wrong there is still a fault. One that no
            longer shows is a fault of the list. An ``alike`` stated with no condition excuses that
            question altogether.
        name: What the report calls the tool; its own name when ``None``.

    Raises:
        ValueError: A name or a value the host or the options do not have.

    Example:
        print(mtk.Trial(mtk.mirror, options={"axis": ["x", "-z"], "pivot": ["object", "world"]}).run())
        box = mtk.Trial.scene(history="skin", name="same name")   # one such scene, to work in
    """

    HOST: Type[TrialHost] = PureTrialHost

    _OPTION = "option "

    def __init__(
        self,
        tool: Callable,
        options: Optional[Mapping[str, Any]] = None,
        keeps: Union[Sequence[str], Mapping[str, Any]] = (),
        like: Optional[Callable] = None,
        depends: Sequence[str] = (),
        known: Sequence[Tuple[str, Mapping[str, Any], str]] = (),
        name: Optional[str] = None,
    ):
        host = self.HOST()
        conditions = Conditions(host)
        self.tool, self.like, self.depends = tool, like, tuple(depends)
        self.keeps: Dict[str, Any] = dict(keeps) if isinstance(keeps, Mapping) else dict.fromkeys(keeps)
        self.name = name or getattr(tool, "__name__", "tool")
        self.options: Dict[str, List[Any]] = {}
        for option, given in (options or {}).items():
            if isinstance(given, list) and not given:
                raise ValueError(f"options: {option!r} has no choices")
            taken = option in conditions.values
            self.options[self._OPTION * taken + option] = given if isinstance(given, list) else [given]
        self._must_be("keeps", list(self.keeps), host.CHECKS)
        self._must_be("depends", self.depends, host.NEUTRAL)
        self._must_be("known", [question for question, _, _ in known], [*TrialRun.SAYS, *host.CHECKS])
        self.known = [(question, self._odd(conditions, where), reason) for question, where, reason in known]

    def _odd(self, conditions: Conditions, where: Mapping[str, Any]) -> Dict[str, Any]:
        """The conditions and options of a known fault that are not the plain ones, each checked."""
        odd, values = {}, {**conditions.values, **self.options}
        self._must_be("known", list(where), values)
        for name, given in where.items():
            match = [i for i, value in enumerate(values[name]) if conditions.same(value, given)]
            if not match:
                raise ValueError(f"known: {name} is never {given!r}, only {', '.join(map(str, values[name]))}")
            if match[0] or not (name in conditions.plain or name in self.options):
                odd[name] = values[name][match[0]]
        why = conditions.why_not(odd)
        if why:
            raise ValueError(f"known: {odd} cannot be: {why}")
        return odd

    @staticmethod
    def _must_be(what: str, given: Sequence[str], among: Any) -> None:
        for name in given:
            if name not in among:
                raise ValueError(f"{what}: {name!r} is none of {', '.join(map(str, among))}")

    def named(self, options: Options) -> Options:
        """*options* by the names the tool knows them by."""
        return {n[len(self._OPTION) :] if n.startswith(self._OPTION) else n: v for n, v in options.items()}

    @classmethod
    def scenes(cls) -> List[Scene]:
        """The conditions of each scene: every two that can meet do in one of them."""
        return Conditions(cls.HOST()).scenes()

    @classmethod
    def scene(cls, **conditions: str) -> List[str]:
        """Start a new sample scene of these conditions, the others plain, to test or try a tool in.

        What a condition sets on the application itself (an up axis) stays so after it.

        Returns:
            The names of the objects a tool would be given.

        Raises:
            ValueError: A condition or a value the host does not have, or two that cannot meet.
        """
        host = cls.HOST()
        known = Conditions(host)
        cls._must_be("scene", list(conditions), known.values)
        for name, value in conditions.items():
            cls._must_be(name, [value], known.values[name])
        scene = {**known.plain, **conditions}
        why = known.why_not(scene)
        if why:
            raise ValueError(f"{conditions} cannot be: {why}")
        return host.build(scene)

    def run(self, slow: bool = False, ctx: Optional[OpContext] = None) -> TrialReport:
        """Try the tool in every scene; *slow* adds the heavy ones (a referenced file, a dense mesh)."""
        return self.run_all([self], slow, ctx)[0]

    @classmethod
    def run_all(
        cls, trials: Sequence["Trial"], slow: bool = False, ctx: Optional[OpContext] = None
    ) -> List[TrialReport]:
        """The reports of several trials, which share each scene: a scene is built once and undone
        between tools, so a list of them takes about half the time of each alone.

        Parameters:
            ctx: Told how far the run is, after each scene; a cancel takes effect there.

        Raises:
            ValueError: A trial of another host.
        """
        strange = [trial.name for trial in trials if trial.HOST is not cls.HOST]
        if strange:
            raise ValueError(f"Not of {cls.HOST.__name__}, so not run with these: {', '.join(strange)}")
        stage = Stage(cls.HOST())
        host, runs = stage.host, [TrialRun(trial, stage) for trial in trials]
        scenes = stage.conditions.scenes()
        rows = [cls._rows(stage.conditions, scenes, run) for run in runs]
        alone = [
            {**stage.plain, name: value}
            for name, values in host.ALONE.items()
            for value in values
            if slow or (name, value) not in host.SLOW
        ]

        def timed(run: TrialRun, step: Callable, *args: Any) -> Any:
            start = time.perf_counter()
            result = step(*args)
            run.seconds += time.perf_counter() - start
            return result

        ctx, awry, done = ctx or OpContext(), stage.awry(), itertools.count(1)
        steps = len(scenes) + len(alone) + len(awry) + len(runs)

        def told(what: str) -> None:
            ctx.progress(next(done) / steps, what)

        with host.session():
            for i, scene in enumerate(scenes):
                for run, row in zip(runs, rows):
                    for options in row[i]:
                        timed(run, run.judge, scene, options)
                told(f"scene {i + 1} of {len(scenes)}")
            for scene in alone:
                for run in runs:
                    timed(run, run.judge, scene, run.default)
                told("what is tried by itself")
            # In step, so that these scenes too are built once; each trial then tells its own apart.
            for scene, name, _ in awry:
                for run in runs:
                    for choice in run.choices if name not in run.trial.depends else ():
                        timed(run, run.ask, scene, choice)
                told("what should change nothing")
            for run in runs:
                timed(run, run.alike)
                told(run.trial.name)
            return [timed(run, run.report, slow) for run in runs]

    @staticmethod
    def _rows(conditions: Conditions, scenes: List[Scene], run: TrialRun) -> List[List[Options]]:
        """The choices of options to try in each scene: every value meets every condition and every
        value of the others."""
        options = run.trial.options
        if not any(len(values) > 1 for values in options.values()):
            return [[run.default] for _ in scenes]
        rows: List[List[Options]] = [[] for _ in scenes]
        paired = {**conditions.host.CONDITIONS, **options}
        # Few names are left to fill, so a few tries find a row as full as many would.
        for row in IterUtils.all_pairs(paired, lambda scene: not conditions.why_not(scene), scenes, tries=6):
            scene = {name: row[name] for name in conditions.plain}
            rows[scenes.index(scene)].append({name: row[name] for name in options})
        return rows

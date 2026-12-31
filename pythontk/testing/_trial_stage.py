# !/usr/bin/python
# coding=utf-8
"""The scenes of a :class:`~pythontk.testing.trial.Trial`: a host's conditions read as data, and its current scene."""

from typing import Any, Dict, List, Mapping, Tuple

from pythontk.iter_utils._iter_utils import IterUtils
from pythontk.testing.trial_host import TrialHost

Scene = Dict[str, str]
Options = Dict[str, Any]


class Conditions:
    """A host's conditions, read as data."""

    #: The scenes of each set of conditions met so far: finding them takes a second, and an agent
    #: runs trial after trial in one session.
    _PAIRED: Dict[str, List[Scene]] = {}

    def __init__(self, host: TrialHost):
        self.host = host
        self.plain: Scene = {name: values[0] for name, values in host.CONDITIONS.items()}
        #: Every value a condition has, those tried alone included.
        self.values = {
            name: [*host.CONDITIONS.get(name, ()), *host.ALONE.get(name, ())] for name in {**host.CONDITIONS, **host.ALONE}
        }

    def why_not(self, scene: Mapping[str, Any]) -> str:
        """Why a scene, whole or in part, cannot be; empty when it can."""
        return next((why for pair, why in self.host.IMPOSSIBLE if pair.items() <= scene.items()), "")

    def scenes(self) -> List[Scene]:
        """The scenes in which every two values that can meet do."""
        key = repr((self.host.CONDITIONS, self.host.IMPOSSIBLE))
        if key not in self._PAIRED:
            self._PAIRED[key] = IterUtils.all_pairs(self.host.CONDITIONS, lambda scene: not self.why_not(scene))
        return [dict(scene) for scene in self._PAIRED[key]]

    @staticmethod
    def same(a: Any, b: Any) -> bool:
        """Whether two values are one. An array, whose ``==`` is no answer, is only itself."""
        return a is b or not (getattr(a, "ndim", 0) or getattr(b, "ndim", 0)) and bool(a == b)

    @classmethod
    def within(cls, some: Mapping[str, Any], held: Mapping[str, Any]) -> bool:
        return all(name in held and cls.same(value, held[name]) for name, value in some.items())


class Stage:
    """One host's current scene, built only where the last run did not leave it as it was."""

    #: How far two readings of a number may lie apart and be one: what an undo rounds, and no more.
    NOISE = 1e-3

    def __init__(self, host: TrialHost):
        self.host = host
        self.conditions = Conditions(host)
        self.plain = self.conditions.plain
        self.key: Any = None

    def set(self, scene: Scene) -> bool:
        """Bring the scene about; whether it was built anew."""
        key = tuple(scene.items())
        if key == self.key:
            return False
        host = self.host
        self.key = None
        self.given = host.build(scene)
        # What a tool that does nothing changes is the scene settling (the first pass) or the host's
        # own noise (the second), never a tool's fault.
        self._nothing()
        self.before = host.read()
        self._nothing()
        self.noise = set(self.changed(host.read()))
        self.owned = host.owned(self.given)
        self.key = key
        return True

    def _nothing(self) -> None:
        self.host.act(lambda objects: None, self.given)
        self.host.undo()

    def awry(self) -> List[Tuple[Scene, str, str]]:
        """The scene told awry, then the same with each neutral value."""
        plain = {**self.plain, **self.host.AWRY}
        neutral = [(name, value) for name, values in self.host.NEUTRAL.items() for value in values]
        return [(plain, "", "")] + [({**plain, name: value}, name, value) for name, value in neutral]

    def changed(self, now: Mapping) -> List[Tuple[str, str]]:
        """The keys that read otherwise than before the tool ran, new and lost ones too."""
        return [k for k in {**self.before, **now} if not self._one(self.before.get(k), now.get(k))]

    @classmethod
    def _one(cls, a: Any, b: Any) -> bool:
        """Whether two readings are one: arrays to within ``NOISE``, all else by ``==``."""
        if hasattr(a, "ndim") and hasattr(b, "ndim"):
            if a.shape != b.shape:
                return False
            import numpy as np

            with np.errstate(invalid="ignore"):
                near = abs(a - b) <= cls.NOISE
            return bool(near.all() or (near | (a == b) | (a != a) & (b != b)).all())  # no number is only no number
        if isinstance(a, tuple) and isinstance(b, tuple):
            return len(a) == len(b) and all(map(cls._one, a, b))
        return a is b or not (hasattr(a, "ndim") or hasattr(b, "ndim")) and bool(a == b)

# !/usr/bin/python
# coding=utf-8
"""A morph between two meshes, keyed over time and shaped between its ends, with no DCC.

A *setup* is a base mesh, the target it turns into and the morph between them,
keyed from 0 to 1 (:class:`BlendshapeSetup`). A *tween* is a copy of the base at
one weight, or at the weight one frame has, that a person sculpts
(:class:`BlendshapeTween`); applying it makes it the morph's shape at that
weight. Which weights a tween may take, which of two at one weight counts, what
is refused, what is reported and in what order an export is made ready are
written here. The scene is the host's: :class:`BlendshapeAnimatorBase` reaches
it through :attr:`~BlendshapeAnimatorBase.HOST`, a :class:`BlendshapeHost`. A
host library's animator binds its own and adds only what that host alone has.

A mesh a person sculpted is deleted only once its shape is in the morph, and the
scene says for certain that it is that morph's. One whose shape is not stays, in
view and named (:attr:`BlendshapeAnimatorBase.unapplied`), unless they say to delete
it; one whose morph is a guess (:meth:`BlendshapeHost.guesses`) is hidden.
"""

import functools
from dataclasses import dataclass
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
    runtime_checkable,
)

from pythontk.core_utils.logging_mixin import LoggingMixin
from pythontk.math_utils.weights import Weights


class TweenStatus(Enum):
    """What came of applying one tween."""

    APPLIED = "applied"
    SKIPPED_DUPLICATE = "skipped_duplicate"
    ERROR = "error"


@dataclass
class BlendshapeSetup:
    """A morph bound for editing; a host adds what it finds the morph by.

    Attributes:
        base: The mesh that changes shape, as its host holds it.
        target: The mesh it turns into, or ``None`` when there is none (removed
            for an export, or not known).
        morph: The morph's name: a deformer node's, a shape key's.
    """

    base: Any
    target: Any
    morph: str


@runtime_checkable
class BlendshapeHost(Protocol):
    """What the Blendshape Animator asks of the host whose scene it edits.

    A mesh is whatever the host holds one by (a node's name, an object): the
    model hands it back and never looks inside. A call that cannot do what it
    is asked raises ``RuntimeError``, unless its answer says so.
    """

    #: The tag that names the morph a tween belongs to: saved in scenes.
    MORPH_TAG: str
    #: Whether a tween may stand at weight 0 or 1, on the base's or the target's
    #: own shape.
    TWEENS_AT_ENDS: bool
    #: Which of two selected meshes is the base and which the target, in words.
    PAIR: str
    #: The names of the meshes in which the last :meth:`apply` kept a shape that another took
    #: the place of (logged).
    displaced: Sequence[str]
    #: What the last :meth:`adopt` or :meth:`apply` found in the morph itself, or put right
    #: there, that a person should look at, in words.
    remarks: Sequence[str]

    def find(self, ref: Any) -> Optional[Any]:
        """The mesh *ref* stands for (its name, or the mesh itself), or ``None``
        when the scene has none, or no longer."""

    def name(self, obj: Any) -> Optional[str]:
        """The name *obj* goes by (``None``: it is gone)."""

    def counts(self, obj: Any) -> Optional[Tuple[int, int]]:
        """The vertices and faces of *obj*, or ``None`` when it is no mesh."""

    def base_counts(self, base: Any) -> Optional[Tuple[int, int]]:
        """The vertices and faces of *base* a morph of it moves: without those that
        what stands on top of the morph adds."""

    def selected(self) -> List[Any]:
        """The meshes selected, the base of a pair first (:attr:`PAIR`)."""

    def active(self) -> Optional[Any]:
        """The mesh a person works on though it may not be selected, or ``None`` where the
        host has no such thing."""

    def bind(self, base: Any, target: Any, name: str) -> BlendshapeSetup:
        """The morph from *base* to *target*: the one it has, or a new one called
        *name*, ready to key. One it has is refused, with nothing changed, where
        :meth:`set_keys` would be."""

    def setups(self, base: Any) -> List[BlendshapeSetup]:
        """The morphs *base* already carries, the one most likely meant first."""

    def adopt(self, setup: BlendshapeSetup) -> None:
        """*setup* is the one worked on from now, or an undo brought the scene back: tag
        what it has in the scene with what tells it from another's later, where that
        lacks (an older scene) or has the name its morph had before a rename."""

    def lost(self, setup: BlendshapeSetup) -> Optional[str]:
        """What of *setup*'s base and morph is gone from the scene, in words, or
        ``None`` while both are there."""

    def keys(self, setup: BlendshapeSetup) -> List[float]:
        """The frames the morph is keyed at."""

    def set_keys(self, setup: BlendshapeSetup, start: int, end: int) -> None:
        """Key the morph 0 at *start* and 1 at *end*, linear, in place of what it had.

        Raises:
            RuntimeError: Something else than one set of keys on time moves it (a
                driver, keys on layers), which is a person's work: named, and
                nothing is changed.
        """

    def try_weight(self, setup: BlendshapeSetup, weight: float) -> None:
        """Draw the morph at *weight*, then put it back."""

    def make_tween(
        self,
        setup: BlendshapeSetup,
        name: str,
        weight: float,
        group: str,
        frame: Optional[int] = None,
    ) -> Any:
        """A mesh of its own called *name*, under *group* (made when missing):
        the base as the morph has it at *weight*, and at *frame* if one is given."""

    def tagged(self) -> List[Any]:
        """Every object in the scene that has the tag :attr:`BlendshapeTween.TWEEN`."""

    def owners(
        self, objs: Sequence[Any], setups: Sequence[BlendshapeSetup]
    ) -> List[Optional[BlendshapeSetup]]:
        """The one of *setups*, all of one base, that each of the tweens *objs* is of;
        ``None`` for one of another base or morph."""

    def strays(self, setup: BlendshapeSetup) -> List[Tuple[Any, Optional[str]]]:
        """The tweens of *setup*'s base that are no morph's, each with what it is and what
        to do, to be read after its name; ``None`` for one whose tags name a morph that is
        gone, or has another name that nothing says is it."""

    def guesses(self, setup: BlendshapeSetup) -> List[Tuple[Any, str]]:
        """The tweens of *setup*'s base that went to a morph of it though the scene does not
        say for certain which is theirs, each with which it is, what else it may be and what
        settles it, to be read after its name. It is a guess until a person settles it: no
        apply does."""

    def newest(self, objs: Sequence[Any]) -> Any:
        """The one of *objs* made last."""

    def tag(self, obj: Any, name: str) -> Any:
        """What the tag *name* on *obj* holds, or ``None`` without one."""

    def setup_tags(self, setup: BlendshapeSetup) -> Dict[str, Any]:
        """What else the tweens of *setup* are tagged with, where the base's name and the
        morph's are not enough to tell them from another setup's."""

    def set_tags(self, obj: Any, tags: Dict[str, Any]) -> None:
        """Write *tags* on *obj*, over those it has."""

    def flaw(self, setup: BlendshapeSetup) -> Optional[str]:
        """What in *setup*'s morph itself makes it play wrong whatever is applied, and what to
        do about it, in words; ``None`` where nothing does. No tween is applied till then."""

    def apply(
        self, setup: BlendshapeSetup, tweens: Sequence["BlendshapeTween"]
    ) -> List[TweenStatus]:
        """Make each tween's mesh the morph's shape at its weight, in order, in
        place of the one it had there; with none too, have the morph play every shape it
        has as :meth:`apply` left it. Each has as many vertices as the base, and
        a weight of its own. A shape there that may be another tween's is not lost:
        a guess is refused, and for any other it is kept aside first.

        Returns:
            One status a tween, ``APPLIED`` only when the morph has its shape and
            plays it: not where a person muted that, which stays so. What went wrong
            is logged.
        """

    def holds_target(self, setup: BlendshapeSetup) -> bool:
        """Whether the morph has the shape *setup*'s target has now, and plays it."""

    def holder(self, setup: BlendshapeSetup, obj: Any) -> Optional[str]:
        """The morph of *setup*'s base that has the shape *obj* has now, its own first, or
        ``None``: *obj* is the only copy of it."""

    def loose(self, setup: BlendshapeSetup) -> List[Any]:
        """The meshes that *setup*'s base had a morph made to, where the scene does not say
        which morph that is now."""

    def holds(
        self, setup: BlendshapeSetup, tweens: Sequence["BlendshapeTween"]
    ) -> List[bool]:
        """Whether the morph has, at the weight of each of *tweens*, the shape its mesh
        has now, and plays it."""

    def show(self, obj: Any, shown: bool) -> None:
        """Show *obj*, or hide it."""

    def delete(self, objs: Sequence[Any]) -> List[str]:
        """Delete *objs*, and the animator's own tween group once it is empty:
        the names of those deleted (one that stays is logged)."""

    def select(self, objs: Sequence[Any]) -> list:
        """Select *objs* alone, and return them."""

    def clean_history(self, setup: BlendshapeSetup) -> None:
        """Take what an export needs none of off the base, the morph and its
        keys left (logged)."""

    def one_undo(self, name: str, edit: Callable[[], Any]) -> Any:
        """Run *edit* as one undo step called *name* and return its answer."""


class PureBlendshapeHost:
    """The :class:`BlendshapeHost` with no scene: it finds no mesh, so nothing
    is bound, and an edit is only run."""

    MORPH_TAG = "morphName"
    TWEENS_AT_ENDS = False
    PAIR = "the base first, the target second"
    displaced = remarks = ()

    def find(self, ref: Any) -> Optional[Any]:
        return None

    def name(self, obj: Any) -> Optional[str]:
        return obj

    def counts(self, obj: Any) -> Optional[Tuple[int, int]]:
        return None

    def base_counts(self, base: Any) -> Optional[Tuple[int, int]]:
        return self.counts(base)

    def selected(self) -> List[Any]:
        return []

    def active(self) -> Optional[Any]:
        return None

    def bind(self, base: Any, target: Any, name: str) -> BlendshapeSetup:
        raise RuntimeError("there is no scene to build a morph in")

    def setups(self, base: Any) -> List[BlendshapeSetup]:
        return []

    def adopt(self, setup: BlendshapeSetup) -> None:
        pass

    def lost(self, setup: BlendshapeSetup) -> Optional[str]:
        return "The scene"

    def keys(self, setup: BlendshapeSetup) -> List[float]:
        return []

    def set_keys(self, setup: BlendshapeSetup, start: int, end: int) -> None:
        pass

    def try_weight(self, setup: BlendshapeSetup, weight: float) -> None:
        pass

    def make_tween(
        self,
        setup: BlendshapeSetup,
        name: str,
        weight: float,
        group: str,
        frame: Optional[int] = None,
    ) -> Any:
        raise RuntimeError("there is no scene to make a mesh in")

    def tagged(self) -> List[Any]:
        return []

    def owners(
        self, objs: Sequence[Any], setups: Sequence[BlendshapeSetup]
    ) -> List[Optional[BlendshapeSetup]]:
        """By its tags alone."""
        base = BlendshapeTween.BASE
        said = [
            {base: self.name(s.base), self.MORPH_TAG: s.morph, **self.setup_tags(s)}
            for s in setups
        ]
        return [
            next(
                (
                    setup
                    for setup, tags in zip(setups, said)
                    if all(self.tag(obj, name) == value for name, value in tags.items())
                ),
                None,
            )
            for obj in objs
        ]

    def strays(self, setup: BlendshapeSetup) -> List[Tuple[Any, Optional[str]]]:
        return []

    def guesses(self, setup: BlendshapeSetup) -> List[Tuple[Any, str]]:
        return []

    def flaw(self, setup: BlendshapeSetup) -> Optional[str]:
        return None

    def newest(self, objs: Sequence[Any]) -> Any:
        return objs[-1]

    def tag(self, obj: Any, name: str) -> Any:
        return None

    def setup_tags(self, setup: BlendshapeSetup) -> Dict[str, Any]:
        return {}

    def set_tags(self, obj: Any, tags: Dict[str, Any]) -> None:
        pass

    def apply(
        self, setup: BlendshapeSetup, tweens: Sequence["BlendshapeTween"]
    ) -> List[TweenStatus]:
        return [TweenStatus.ERROR for _tween in tweens]

    def holds_target(self, setup: BlendshapeSetup) -> bool:
        return False

    def holder(self, setup: BlendshapeSetup, obj: Any) -> Optional[str]:
        return None

    def loose(self, setup: BlendshapeSetup) -> List[Any]:
        return []

    def holds(
        self, setup: BlendshapeSetup, tweens: Sequence["BlendshapeTween"]
    ) -> List[bool]:
        return [False for _tween in tweens]

    def show(self, obj: Any, shown: bool) -> None:
        pass

    def delete(self, objs: Sequence[Any]) -> List[str]:
        return []

    def select(self, objs: Sequence[Any]) -> list:
        return []

    def clean_history(self, setup: BlendshapeSetup) -> None:
        pass

    def one_undo(self, name: str, edit: Callable[[], Any]) -> Any:
        return edit()


class BlendshapeTween:
    """One tween: a mesh, and the tags on it that say where it belongs.

    The tags are saved with the scene and are the one record of it, so a tween
    is read from them each time and a copy of a tween is one too.

    Attributes:
        obj: The mesh, as its host holds it.
    """

    #: The tags every host writes, beside its own :attr:`BlendshapeHost.MORPH_TAG`.
    TWEEN = "isInbetweenTarget"
    WEIGHT = "inbetweenWeight"
    BASE = "baseMesh"
    FRAME = "targetFrame"

    def __init__(self, obj: Any, host: BlendshapeHost):
        self.obj = obj
        self._host = host

    @classmethod
    def mark(
        cls,
        obj: Any,
        host: BlendshapeHost,
        setup: BlendshapeSetup,
        weight: float,
        frame: Optional[float] = None,
    ) -> "BlendshapeTween":
        """Tag *obj* as *setup*'s tween at *weight* (made at *frame*, if at one)."""
        tags = {
            cls.TWEEN: True,
            cls.WEIGHT: float(weight),
            cls.BASE: host.name(setup.base),
            host.MORPH_TAG: setup.morph,
            **host.setup_tags(setup),
        }
        if frame is not None:
            tags[cls.FRAME] = int(frame) if frame == int(frame) else float(frame)
        host.set_tags(obj, tags)
        return cls(obj, host)

    @property
    def mesh(self) -> str:
        """The mesh's name."""
        return self._host.name(self.obj)

    @property
    def weight(self) -> float:
        """The weight it stands at."""
        return Weights.round_weight(self._host.tag(self.obj, self.WEIGHT))

    @property
    def target_frame(self) -> Optional[int]:
        """The frame it was made at, or ``None`` when it was made at a weight."""
        return None if self._frame is None else round(self._frame)

    @property
    def _frame(self) -> Optional[float]:
        """The frame its weight is the morph's at: a whole one, but for a tween that
        moved off a taken weight."""
        return self._host.tag(self.obj, self.FRAME)

    @property
    def base_mesh_name(self) -> str:
        """The base mesh it belongs to."""
        return str(self._host.tag(self.obj, self.BASE))

    @property
    def blendshape_name(self) -> str:
        """The morph it belongs to."""
        return str(self._host.tag(self.obj, self._host.MORPH_TAG))

    @classmethod
    def among(
        cls, objs: Sequence[Any], host: BlendshapeHost, setups: Sequence[BlendshapeSetup]
    ) -> List[Tuple["BlendshapeTween", BlendshapeSetup]]:
        """Those of *objs* that are tweens of one of *setups*, all of one base, each with
        that one. Told at once: a host may have to read a whole mesh to tell it of one."""
        tweens = [
            cls(obj, host)
            for obj in objs
            if host.tag(obj, cls.TWEEN) and host.tag(obj, cls.WEIGHT) is not None
        ]
        owners = host.owners([t.obj for t in tweens], setups) if tweens else []
        return [(t, owner) for t, owner in zip(tweens, owners) if owner is not None]


class _BlendshapeAnimatorInternal(LoggingMixin):
    """What :class:`BlendshapeAnimatorBase` is made of; see the module docstring."""

    #: The host adapter (:class:`BlendshapeHost`) the scene is reached through.
    HOST: BlendshapeHost = PureBlendshapeHost()

    #: How far a tween may move from a taken weight to a free one, nearest first.
    _NEARBY = (0.001, 0.002, 0.005, 0.01)

    def __init__(self):
        super().__init__()
        self._setup: Optional[BlendshapeSetup] = None
        #: Each tween the last apply, cleanup or export looked at, with what came of
        #: it: ``ERROR`` (its vertices are not the base's, or it was refused),
        #: ``SKIPPED_DUPLICATE`` (another counts at its weight) or ``APPLIED``.
        self.results: List[Tuple[BlendshapeTween, TweenStatus]] = []
        #: The names of what the last export was to put away and could not (logged): still
        #: in view, though the morph has its shape.
        self.left_in_view: List[str] = []
        #: The names of the tweens' meshes the last export hid and did not delete, for
        #: their morph is a guess (logged).
        self.kept: List[str] = []
        #: The names of the meshes a morph of the base was made to, where nothing says which
        #: morph, as the last export told them: this one has no target, or a wrong one (logged).
        self.unclaimed: List[str] = []
        #: The names of the meshes in which the last apply kept a shape that a tween's took
        #: the place of, in a file that does not say it was the tween's own (logged).
        self.displaced: List[str] = []
        #: What the host found in the morph itself, or put right there, as the setup was bound
        #: or at the last apply, in words (logged).
        self.remarks: List[str] = []
        #: The names of the tweens of the base that were no morph's when the setup was
        #: bound, and of those that went to theirs by a guess (logged).
        self.strays: List[str] = []
        self.guesses: List[str] = []
        #: What makes the morph itself play wrong, in words (logged), or ``None``: as the
        #: setup was bound, or at the last apply.
        self.flaw: Optional[str] = None

    @staticmethod
    def _one_step(name: str) -> Callable:
        """Decorate a method to run as one undo step of the host's, called *name*."""

        def decorate(method):
            @functools.wraps(method)
            def step(self, *args, **kwargs):
                return self.HOST.one_undo(
                    f"Blendshape Animator: {name}",
                    lambda: method(self, *args, **kwargs),
                )

            return step

        return decorate

    # ------------------------------------------------------------------ meshes
    def _validate_setup(self) -> bool:
        """Whether a setup is bound and still in the scene; if not, say so.

        A setup needs no target: an export takes it away once the morph holds
        its shape.
        """
        if self._setup is None:
            self.logger.error("Setup not complete. Run create() first.")
            return False
        lost = self.HOST.lost(self._setup)
        if lost:
            self.logger.error(f"{lost} no longer exists.")
        return not lost

    def _matched(self, base: Any, other: Any) -> Optional[List[Any]]:
        """The base and the mesh to shape it the two refs name, or ``None`` (logged)
        where one is no mesh or their vertices are not as many."""
        meshes, counts = [], []
        for ref, read in ((base, self._base_vertices), (other, self._vertices)):
            obj = self.HOST.find(ref)
            if obj is None:
                self.logger.error(f"{ref} cannot be found")
                return None
            vertices = read(obj)
            if vertices is None:
                self.logger.error(f"{self.HOST.name(obj)} is not a mesh")
                return None
            meshes.append(obj)
            counts.append(vertices)
        if counts[0] != counts[1]:
            said = ", ".join(
                f"{self.HOST.name(m)}: {n}" for m, n in zip(meshes, counts)
            )
            self.logger.error(f"Vertex count mismatch - {said}")
            return None
        return meshes

    def _vertices(self, obj: Any) -> Optional[int]:
        """How many vertices *obj* has, or ``None`` when it is no mesh."""
        counts = self.HOST.counts(obj)
        return counts[0] if counts else None

    def _base_vertices(self, base: Any = None) -> Optional[int]:
        """How many vertices of *base* (the setup's own) a morph moves."""
        counts = self.HOST.base_counts(self._setup.base if base is None else base)
        return counts[0] if counts else None

    @classmethod
    def _carrier(cls, meshes: Sequence[Any]) -> Optional[Any]:
        """The first of *meshes* that carries a morph and is no tween."""
        return next(
            (
                mesh
                for mesh in meshes
                if not cls.HOST.tag(mesh, BlendshapeTween.TWEEN)
                and cls.HOST.setups(mesh)
            ),
            None,
        )

    def _target(self) -> Optional[Any]:
        """The setup's target while it is in the scene."""
        target = self._setup.target
        return None if target is None else self.HOST.find(target)

    def _target_mismatched(self) -> bool:
        """Whether there is a target whose vertices are not the base's (logged)."""
        target = self._target()
        if target is None:
            self.logger.info("No target mesh to check")
            return False
        ours, theirs = self._base_vertices(), self._vertices(target)
        if theirs == ours:
            self.logger.info(f"Target mesh topology OK: {theirs}v")
            return False
        self.logger.warning(f"Target mesh topology mismatch: {theirs}v vs {ours}v")
        return True

    def _show(self, obj: Any, shown: bool) -> bool:
        """Show *obj* or hide it, or say why it is as it was and answer False."""
        name, done = self.HOST.name(obj), "Shown" if shown else "Hidden"
        try:
            self.HOST.show(obj, shown)
        except RuntimeError as e:
            self.logger.warning(f"  Not {done.lower()}: {name}: {e}")
            return False
        self.logger.info(f"  {done}: {name}")
        return True

    def _cleanup_target_mesh(self) -> None:
        """Hide the target and let it go: the setup works on without one."""
        target = self._target()
        if target is not None:
            self._show(target, False)
        self._setup.target = None

    # ------------------------------------------------------------------ tweens
    def _tweens(self) -> List[BlendshapeTween]:
        """This setup's tweens, by weight: never another's in the same scene."""
        found = BlendshapeTween.among(self.HOST.tagged(), self.HOST, [self._setup])
        return sorted((tween for tween, _setup in found), key=lambda t: t.weight)

    def _strays(self) -> List[BlendshapeTween]:
        """The tweens of this base that are no morph's, each told of: what was sculpted on
        one would be left out unseen."""
        strays = []
        for obj, why in self.HOST.strays(self._setup):
            tween = BlendshapeTween(obj, self.HOST)
            if self.HOST.tag(obj, tween.WEIGHT) is None:
                continue
            strays.append(tween)
            why = why or (
                f"says it is a tween of '{tween.blendshape_name}', and no morph of "
                f"{self.base_mesh} is known by that name. What was sculpted on it is in none: "
                f"write the name its morph has now in its '{self.HOST.MORPH_TAG}'"
            )
            self.logger.error(f"  {tween.mesh} {why}")
        return strays

    def _guesses(self) -> List[Any]:
        """The tweens of this base that went to their morph by a guess, each told of."""
        found = self.HOST.guesses(self._setup)
        for obj, why in found:
            self.logger.warning(f"  {self.HOST.name(obj)} {why}")
        return [obj for obj, _why in found]

    def _flaw(self) -> Optional[str]:
        """What makes the morph itself play wrong, told of."""
        flaw = self.HOST.flaw(self._setup)
        if flaw:
            self.logger.error(flaw)
        return flaw

    @classmethod
    def _still_there(cls, tweens: Sequence[BlendshapeTween]) -> List[BlendshapeTween]:
        """Those of *tweens* whose mesh is still in the scene."""
        there = [t for t in tweens if cls.HOST.find(t.obj) is not None]
        if len(there) < len(tweens):
            cls.logger.warning(
                f"{len(tweens) - len(there)} tween mesh(es) no longer exist"
            )
        return there

    def _free_weight(self, weight: float, taken: Set[float]) -> Optional[float]:
        """*weight*, or the nearest one free within a hundredth when a tween has
        it, or ``None`` where no tween can stand (logged)."""
        weight = Weights.round_weight(weight)
        ends = self.HOST.TWEENS_AT_ENDS
        if not (0.0 <= weight <= 1.0 if ends else 0.0 < weight < 1.0):
            self.logger.warning(
                f"Skipping weight {weight:.3f}: a tween stands between 0 and 1"
                + ("" if ends else ", never at either")
            )
            return None
        if weight not in taken:
            return weight
        for step in self._NEARBY:
            for offset in (step, -step):
                nearby = Weights.round_weight(weight + offset)
                if 0.0 < nearby < 1.0 and nearby not in taken:
                    self.logger.info(
                        f"Weight {weight:.3f} is taken, using {nearby:.3f} beside it"
                    )
                    return nearby
        self.logger.warning(f"Skipping weight {weight:.3f}: taken, and all beside it")
        return None

    def _add_tweens(
        self,
        places: Sequence[Tuple[float, Optional[int]]],
        group_name: Optional[str],
        name_prefix: str,
    ) -> List[BlendshapeTween]:
        """A tween at each ``(weight, frame)`` of *places* that has room for one."""
        taken = {tween.weight for tween in self._tweens()}
        made: List[BlendshapeTween] = []
        for asked, frame in places:
            weight = self._free_weight(asked, taken)
            if weight is None:
                continue
            stands = frame
            if frame is not None and weight != asked:  # not at the frame asked for
                start, end = self.frame_range()
                stands = start + weight * (end - start)
            at = "" if frame is None else f"_f{frame}"
            name = f"{name_prefix}{at}_w{round(weight * 1000):03d}"
            try:
                obj = self.HOST.make_tween(
                    self._setup, name, weight, group_name or self.TWEEN_GROUP, frame
                )
            except RuntimeError as e:
                self.logger.error(f"Could not make {name}: {e}")
                continue
            made.append(
                BlendshapeTween.mark(obj, self.HOST, self._setup, weight, stands)
            )
            taken.add(weight)
        self.logger.info(
            f"Created {len(made)} tween meshes at weights: {[t.weight for t in made]}"
        )
        if made:
            self.logger.info("Sculpt them, then call: edit_apply_tweens()")
        return made

    def _process_existing_inbetweens(self, inbetween_meshes: Sequence[Any]) -> None:
        """Make tweens of meshes already sculpted, evenly spread, and apply them.

        One that does not match the base is left out, not marked: a cleanup may
        delete a mismatched tween, and this mesh is the person's own.
        """
        if not self._validate_setup():
            return
        weights = Weights.generate_weights(len(inbetween_meshes))
        tweens = []
        for ref, weight in zip(inbetween_meshes, weights):
            matched = self._matched(self._setup.base, ref)
            if matched:
                tweens.append(
                    BlendshapeTween.mark(matched[1], self.HOST, self._setup, weight)
                )
        self.logger.info(
            f"Added {len(tweens)}/{len(inbetween_meshes)} existing in-between meshes"
        )
        if tweens:
            self.edit_apply_tweens(tweens)

    def _matching(self, tweens: Sequence[BlendshapeTween]) -> List[BlendshapeTween]:
        """Those of *tweens* with as many vertices as the base (the rest logged)."""
        ours = self._base_vertices()
        kept = []
        for tween in tweens:
            theirs = self._vertices(tween.obj)
            if theirs == ours:
                kept.append(tween)
            else:
                self.logger.error(
                    f"  {tween.mesh}: {theirs} vertices, the base has {ours}: a morph "
                    "moves the base's own, so what was added or cut is on the mesh alone"
                )
        return kept

    def _counted(self, tweens: Sequence[BlendshapeTween]) -> List[BlendshapeTween]:
        """Those of *tweens* that count, lowest weight first: of several at one
        weight the last made, as a copy is sculpted in place of its original (the
        rest logged)."""
        at: Dict[float, List[BlendshapeTween]] = {}
        for tween in tweens:
            at.setdefault(tween.weight, []).append(tween)
        counted = []
        for weight in sorted(at):
            last = at[weight][0]
            if len(at[weight]) > 1:
                obj = self.HOST.newest([tween.obj for tween in at[weight]])
                last = next(tween for tween in at[weight] if tween.obj == obj)
                others = [t.mesh for t in at[weight] if t is not last]
                self.logger.warning(
                    f"  {last.mesh}, made last, counts at weight {weight:.3f}, not "
                    f"{', '.join(others)}: what was sculpted there is in no morph. To have "
                    f"each, give them weights of their own ('{last.WEIGHT}') and apply again"
                )
            counted.append(last)
        return counted

    def _bind(self, setup: BlendshapeSetup) -> None:
        """Work on *setup* from now on, and tell which tweens of its base to look at."""
        self._setup = setup
        self.HOST.adopt(setup)
        self._remark()
        self.strays = [tween.mesh for tween in self._strays()]
        self.guesses = [self.HOST.name(obj) for obj in self._guesses()]
        self.flaw = self._flaw()

    def _remark(self) -> None:
        """Take over :attr:`remarks` from the host, each told of."""
        self.remarks = list(self.HOST.remarks)
        for remark in self.remarks:
            self.logger.warning(remark)

    def _say_unapplied(self) -> None:
        """Name the tweens the morph does not have the shape of."""
        names = [tween.mesh for tween, _status in self.unapplied if tween.mesh]
        if names:
            self.logger.warning(f"Not in the morph, so kept: {', '.join(names)}")

    def _target_stays(self) -> bool:
        """:attr:`target_differs`, said in the log with what has the target's shape; and
        :attr:`unclaimed`, which one that differs, or is not known, may be instead."""
        differs, self.unclaimed = self.target_differs, []
        if differs:
            self.logger.warning(
                f"{self.target_mesh} stays: '{self.blendshape}' does not play the shape it "
                f"has now. {self._holder_told(self._target())}"
            )
        if differs or self._target() is None:
            for obj in self.HOST.loose(self._setup):
                self.unclaimed.append(self.HOST.name(obj))
                self.logger.warning(
                    f"{self.HOST.name(obj)} is what a morph of {self.base_mesh} was made to, "
                    f"and nothing says which. {self._holder_told(obj)}"
                )
        return differs

    def _holder_told(self, obj: Any) -> str:
        """Which morph has the shape of *obj*, in words: with none, it must not be lost."""
        holder = self.HOST.holder(self._setup, obj)
        if holder is None:
            return "No morph has that shape: the mesh is the only copy"
        return f"'{holder}' has that shape"


class BlendshapeAnimatorBase(_BlendshapeAnimatorInternal):
    """One setup, its tweens and what is done with them; see the module docstring.

    Each edit is one undo step where the host has them
    (:meth:`BlendshapeHost.one_undo`).
    """

    #: The frames :meth:`create` keys when it is given none.
    DEFAULT_START_FRAME = 1
    DEFAULT_END_FRAME = 100

    #: The group new tween meshes go under unless one is named (the panel's
    #: Add Tweens option box opens on it).
    TWEEN_GROUP = "_morphInbetweens"

    # ------------------------------------------------------------------ setup
    @property
    def base_mesh(self) -> Optional[str]:
        """The base mesh's name (``None`` unbound)."""
        return self.HOST.name(self._setup.base) if self._setup else None

    @property
    def target_mesh(self) -> Optional[str]:
        """The target mesh's name (``None`` unbound, or with no target)."""
        target = self._target() if self._setup else None
        return None if target is None else self.HOST.name(target)

    @property
    def target_differs(self) -> bool:
        """Whether there is a target the morph does not hold the shape of: sculpted
        since the morph was made from it, or given other vertices."""
        return (
            self.has_setup()
            and self._target() is not None
            and not self.HOST.holds_target(self._setup)
        )

    @property
    def blendshape(self) -> Optional[str]:
        """The morph's name (``None`` unbound)."""
        return self._setup.morph if self._setup else None

    @property
    def unapplied(self) -> List[Tuple[BlendshapeTween, TweenStatus]]:
        """Those of :attr:`results` whose shape the morph does not have."""
        return [r for r in self.results if r[1] is not TweenStatus.APPLIED]

    def has_setup(self) -> bool:
        """True while a setup is bound and its base mesh and morph still exist."""
        return self._setup is not None and self.HOST.lost(self._setup) is None

    def in_morph(self, tweens: Sequence[BlendshapeTween]) -> List[bool]:
        """Whether the morph has the shape each of *tweens*' meshes has now: not once it
        was sculpted again after it was applied, where the host does not read it live.
        Asked for at once, they share what the host has to read for any of them."""
        if not tweens or not self.has_setup():
            return [False for _tween in tweens]
        return self.HOST.holds(self._setup, tweens)

    def guessed(self, tweens: Sequence[BlendshapeTween]) -> List[bool]:
        """Whether it is a guess that each of *tweens* is of this morph: where it is another's,
        that one has not its shape, whatever :meth:`in_morph` says."""
        if not tweens or not self.has_setup():
            return [False for _tween in tweens]
        found = [obj for obj, _why in self.HOST.guesses(self._setup)]
        return [tween.obj in found for tween in tweens]

    @classmethod
    def worked_on(cls) -> List[str]:
        """The names of the meshes a person may be changing: those selected, whole or in
        part, and the active one, which may be sculpted without being selected."""
        found = [*cls.HOST.selected(), cls.HOST.active()]
        return [cls.HOST.name(obj) for obj in dict.fromkeys(found) if obj is not None]

    def relink(self) -> None:
        """Tag what the setup has in the scene again, after an undo or a redo: one that
        went back past the loading of the setup took what that wrote."""
        if self.has_setup():
            self.HOST.adopt(self._setup)

    def frame_range(self) -> Optional[Tuple[int, int]]:
        """The first and last frame the morph is keyed at, or ``None``."""
        keys = self.HOST.keys(self._setup) if self.has_setup() else []
        return (int(min(keys)), int(max(keys))) if len(keys) >= 2 else None

    def remembered_range(self) -> Optional[Tuple[int, int, int]]:
        """The key range the tweens made at frames remember: ``(start, end, off)``,
        *off* the frames either may be wrong by; ``None`` when no two of them say.

        Each holds a frame and the weight the keys gave it, so two of them are
        on the line the keys drew: it is 0 at the first key and 1 at the last.
        The two furthest apart are read, for a weight is rounded, and the closer
        they stand the more of the line that turns.
        """
        tweens = self._tweens() if self.has_setup() else []
        held = [tween for tween in tweens if tween.target_frame is not None]
        if not held:
            return None
        low, high = held[0], held[-1]
        frames = high._frame - low._frame
        step = 10**-Weights.PRECISION
        if frames <= 0 or high.weight - low.weight < 1.5 * step:
            return None

        def line(first: float, last: float) -> Tuple[float, float]:
            length = frames / (last - first)
            start = low._frame - first * length
            return start, start + length

        ends = line(low.weight, high.weight)
        off = max(
            abs(end - read)
            for i in (-step / 2, step / 2)
            for j in (-step / 2, step / 2)
            for end, read in zip(line(low.weight + i, high.weight + j), ends)
        )
        return round(ends[0]), round(ends[1]), int(off + 0.5)

    @_BlendshapeAnimatorInternal._one_step("Create Setup")
    def create(
        self,
        base_mesh: Any = None,
        target_mesh: Any = None,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        name: str = "morph",
        test_setup: bool = True,
    ) -> bool:
        """Morph *base_mesh* into *target_mesh* over a range of frames.

        A morph the base already has toward that target is keyed again. One that
        fails leaves the setup bound before as it was.

        Parameters:
            base_mesh: The mesh that changes shape; either mesh left out, the
                two selected ones are taken, in the host's order.
            target_mesh: The mesh it turns into, with as many vertices.
            start_frame: The frame it leaves the base's shape
                (:attr:`DEFAULT_START_FRAME`).
            end_frame: The frame it reaches the target's (:attr:`DEFAULT_END_FRAME`).
            name: What a new morph is called.
            test_setup: Draw it once at its middle.

        Returns:
            True with the setup bound; why not is logged.
        """
        self.logger.info("=== CREATE PHASE: Setting up morph animation ===")
        start = self.DEFAULT_START_FRAME if start_frame is None else start_frame
        end = self.DEFAULT_END_FRAME if end_frame is None else end_frame

        pair = [base_mesh, target_mesh]
        if None in pair:
            pair = self.HOST.selected()
            if len(pair) != 2:
                self.logger.error(f"Select exactly 2 meshes: {self.HOST.PAIR}")
                return False
        meshes = self._matched(*pair)
        if not meshes:
            return False
        try:
            setup = self.HOST.bind(*meshes, name)
            self.HOST.set_keys(setup, start, end)
            if test_setup:
                self.HOST.try_weight(setup, 0.5)
        except RuntimeError as e:
            self.logger.error(f"in CREATE phase: {e}")
            return False
        self._bind(setup)
        self.logger.info(
            f"CREATE phase complete: {self.base_mesh} -> {self.target_mesh}"
        )
        self.logger.info(f"Animation range: {start} to {end}")
        return True

    @classmethod
    def selected_base(cls) -> Optional[str]:
        """The name of the first selected mesh that carries a morph -- the setup
        a panel binds to when the selection changes -- or ``None``. A tween is a
        target, never a base, so it is passed over."""
        base = cls._carrier(cls.HOST.selected())
        return None if base is None else cls.HOST.name(base)

    @classmethod
    def from_existing(
        cls, base_mesh: Any = None, target_mesh: Any = None
    ) -> Optional["BlendshapeAnimatorBase"]:
        """An animator bound to a morph *base_mesh* already carries, or ``None``.

        Parameters:
            base_mesh: The mesh, or its name; the first selected one that
                carries a morph if none is given.
            target_mesh: Which morph is meant where it carries several: the
                target of one, or a tween. The host takes the likeliest if none is
                given, or none of the other selected meshes says.
        """
        cls.logger.info("=== LOADING EXISTING SETUP ===")
        host = cls.HOST
        if base_mesh is None:
            named = host.selected()
            base = cls._carrier(named)
        else:
            named, base = [], host.find(base_mesh)
        if base is None:
            cls.logger.error(
                "Select a mesh that carries a morph"
                if base_mesh is None
                else f"{base_mesh} cannot be found"
            )
            return None
        setups = host.setups(base)
        if target_mesh is not None:
            named = [host.find(target_mesh)]
        named = [mesh for mesh in named if mesh not in (None, base)]
        owners = [owner for _tween, owner in BlendshapeTween.among(named, host, setups)]
        meant = [
            setup
            for setup in setups
            # a host may have to read a mesh to tell a target: not where none is named
            if named
            and (setup.target in named or any(owner is setup for owner in owners))
        ]
        if target_mesh is None:
            meant += setups
        if not meant:
            toward = "" if target_mesh is None else f" to {target_mesh}"
            cls.logger.error(f"No morph{toward} found on {host.name(base)}")
            return None

        animator = cls()
        animator._bind(meant[0])
        keyed = animator.frame_range()
        if keyed:
            cls.logger.info(f"Found keyframe range: {keyed[0]} to {keyed[1]}")
        else:
            cls.logger.warning("No animation keyframes found")
        cls.logger.info(
            f"Loaded existing setup: {animator.base_mesh} -> {animator.target_mesh}"
        )
        return animator

    @classmethod
    def basic_workflow(
        cls,
        base_mesh: Any = None,
        target_mesh: Any = None,
        inbetween_meshes: Optional[Sequence[Any]] = None,
        start_frame: Optional[int] = None,
        end_frame: Optional[int] = None,
        frame_range: Optional[Union[Tuple[int, int], List[int]]] = None,
        name: str = "morph",
    ) -> Optional["BlendshapeAnimatorBase"]:
        """:meth:`create`, with tweens ready to sculpt, or *inbetween_meshes*
        already sculpted spread over the morph and applied.

        Returns:
            The animator, or ``None`` when no setup could be made (logged).
        """
        if frame_range is not None:
            if not isinstance(frame_range, (tuple, list)) or len(frame_range) != 2:
                cls.logger.error("frame_range must be (start_frame, end_frame)")
                return None
            start_frame, end_frame = frame_range

        animator = cls()
        if not animator.create(base_mesh, target_mesh, start_frame, end_frame, name):
            return None
        if inbetween_meshes:
            animator._process_existing_inbetweens(inbetween_meshes)
        else:
            animator.edit_weight_based(count=3)
        return animator

    # ------------------------------------------------------------------ tweens
    @_BlendshapeAnimatorInternal._one_step("Add Tweens")
    def edit_weight_based(
        self,
        weights: Optional[Sequence[float]] = None,
        count: int = 3,
        weight_range: Tuple[float, float] = (0.0, 1.0),
        group_name: Optional[str] = None,
        name_prefix: Optional[str] = None,
    ) -> List[BlendshapeTween]:
        """Add a tween at each of *weights*, or *count* evenly spaced ones.

        A weight a tween of this setup has moves to a free one within a
        hundredth, or is skipped, as one outside the morph is.

        Parameters:
            weights: Where to add them.
            count: How many, when no weights are given.
            weight_range: What the evenly spaced ones lie inside of.
            group_name: The group they go under (:attr:`TWEEN_GROUP`).
            name_prefix: What their names begin with (``"morph_ib"``).

        Returns:
            The tweens made.
        """
        if not self._validate_setup():
            return []
        if weights is None:
            weights = Weights.generate_weights(count, weight_range)
        return self._add_tweens(
            [(weight, None) for weight in weights],
            group_name,
            name_prefix or "morph_ib",
        )

    @_BlendshapeAnimatorInternal._one_step("Add Tweens")
    def edit_frame_based(
        self,
        frames: Optional[Sequence[int]] = None,
        target_frame: Optional[int] = None,
        group_name: Optional[str] = None,
        name_prefix: Optional[str] = None,
    ) -> List[BlendshapeTween]:
        """Add a tween at *target_frame* and each of *frames*: at the weight the
        frame has between the first key and the last.

        Parameters:
            frames: Where to add them, strictly between the two keys.
            target_frame: One more, added first.
            group_name: The group they go under (:attr:`TWEEN_GROUP`).
            name_prefix: What their names begin with (``"tween"``).

        Returns:
            The tweens made.
        """
        if not self._validate_setup():
            return []
        keyed = self.frame_range()
        if keyed is None:
            self.logger.error("The morph has no keys for a frame to stand between")
            return []
        start, end = keyed
        places = []
        for frame in ([] if target_frame is None else [target_frame]) + list(
            frames or ()
        ):
            if start < frame < end:
                places.append((Weights.frame_to_weight(frame, start, end), frame))
            else:
                self.logger.error(f"Frame {frame} must be between {start} and {end}")
        return self._add_tweens(places, group_name, name_prefix or "tween")

    def tween_topology(
        self,
    ) -> Tuple[Optional[int], List[Tuple[BlendshapeTween, Optional[int]]]]:
        """This setup's tweens with their vertex counts, beside the base mesh's:
        what a tween list shows as a match or a mismatch.

        Returns:
            ``(base_count, [(tween, count), ...])`` by weight, a count ``None``
            where it can't be read; ``(None, [])`` without a setup.
        """
        if not self.has_setup():
            return None, []
        return self._base_vertices(), [
            (tween, self._vertices(tween.obj)) for tween in self._tweens()
        ]

    @_BlendshapeAnimatorInternal._one_step("Delete Tweens")
    def delete_tweens(self, tweens: Sequence[BlendshapeTween]) -> List[str]:
        """Delete the tweens' meshes, and :attr:`TWEEN_GROUP` once it is empty.

        Returns:
            The names of the meshes deleted.
        """
        return self.HOST.delete([t.obj for t in self._still_there(tweens)])

    @classmethod
    def select_tweens(cls, tweens: Sequence[BlendshapeTween]) -> list:
        """Select the tweens' meshes that still exist, in place of the selection.

        Returns:
            The meshes selected, as the host's own calls take them.
        """
        there = [t.obj for t in cls._still_there(tweens)]
        return cls.HOST.select(there) if there else []

    # ------------------------------------------------------------------ apply
    @_BlendshapeAnimatorInternal._one_step("Apply Tweens")
    def apply_tweens(
        self,
        tweens: Optional[Sequence[BlendshapeTween]] = None,
        skip_duplicates: bool = True,
        validate_topology: bool = False,
    ) -> List[Tuple[BlendshapeTween, TweenStatus]]:
        """Make the tweens' shapes the morph's at their weights, lowest first,
        and report each. Of several at one weight the last made counts.

        Parameters:
            tweens: The tweens; every one of this setup by default.
            skip_duplicates: One that another at its weight counts before is a
                skip, not an error.
            validate_topology: Leave out of the answer the tweens whose vertices
                are not as many as the base's; else each is reported as an error.
                None of them is ever applied: a shape is an offset for each vertex.

        Returns:
            ``(tween, status)`` a tween, by weight; ``[]`` without a setup.
            :attr:`results` has those left out too. With no *tweens* given, a tween of
            the base that is no morph's any more is an error among them. All are errors
            where the morph itself plays wrong (:meth:`BlendshapeHost.flaw`, logged).
        """
        self.results, self.displaced, self.remarks = [], [], []
        if not self._validate_setup():
            return []
        strays = self._strays() if tweens is None else []
        tweens = self._tweens() if tweens is None else self._still_there(tweens)
        tweens = list({tween.obj: tween for tween in tweens}.values())
        self.flaw = self._flaw()
        matching = self._matching(tweens)
        counted = self._counted(matching)
        came = [TweenStatus.ERROR for _tween in counted]
        if not self.flaw:
            came = self.HOST.apply(self._setup, counted)
            self.displaced = list(self.HOST.displaced)
            self._remark()
        if not tweens and not strays:
            self.logger.info("No tween meshes to apply")
            return []

        passed = (
            TweenStatus.SKIPPED_DUPLICATE if skip_duplicates else TweenStatus.ERROR
        )
        status = dict.fromkeys([*tweens, *strays], TweenStatus.ERROR)
        status.update(dict.fromkeys(matching, passed))
        status.update(zip(counted, came))
        results = [(t, status[t]) for t in sorted(status, key=lambda t: t.weight)]
        self.results = results
        for tween, came in results:
            self.logger.info(
                f"  {tween.mesh} at weight {tween.weight:.3f}: {came.value}"
            )
        applied = len(results) - len(self.unapplied)
        self.logger.info(f"Applied {applied}/{len(results)} tween edits")
        if validate_topology:
            results = [(tween, came) for tween, came in results if tween in matching]
        return results

    def edit_apply_tweens(
        self, tweens: Optional[Sequence[BlendshapeTween]] = None
    ) -> List[BlendshapeTween]:
        """:meth:`apply_tweens`, answering with the tweens that applied."""
        return [
            tween
            for tween, status in self.apply_tweens(tweens)
            if status is TweenStatus.APPLIED
        ]

    def apply_all_edits(self) -> bool:
        """:meth:`apply_tweens` for the whole setup: whether any applied."""
        return bool(self.edit_apply_tweens())

    # ------------------------------------------------------------------ diagnostics
    def diagnose_topology_issues(self) -> bool:
        """Compare the target's and every tween's vertices and faces with the
        base's (logged).

        Returns:
            False with a tween that does not match, or no setup.
        """
        if not self._validate_setup():
            return False
        ours = self.HOST.base_counts(self._setup.base)
        self.logger.info(f"Base mesh '{self.base_mesh}': {ours[0]}v, {ours[1]}f")
        self._target_mismatched()

        mismatched = 0
        for tween in self._tweens():
            theirs = self.HOST.counts(tween.obj)
            said = f"{theirs[0]}v, {theirs[1]}f" if theirs else "no mesh"
            if theirs == ours:
                self.logger.info(f"  {tween.mesh}: {said} (MATCH)")
            else:
                self.logger.error(f"  {tween.mesh}: {said} (MISMATCH)")
                mismatched += 1
        if mismatched:
            self.logger.warning(f"{mismatched} meshes have topology mismatches")
            self.logger.info(
                "Bring their vertices back to the base's: what was sculpted on them is on "
                "them alone"
            )
        return not mismatched

    @_BlendshapeAnimatorInternal._one_step("Cleanup Topology")
    def cleanup_topology_mismatches(
        self, delete_mismatched: bool = False, apply_valid_only: bool = True
    ) -> bool:
        """Apply the tweens whose vertices are as many as the base's, and name the
        others (:attr:`unapplied`) or delete them.

        Parameters:
            delete_mismatched: Delete those that do not match, sculpted as they
                may be, and hide and let go a target that does not.
            apply_valid_only: Apply those that do, first.

        Returns:
            True, or False without a setup.
        """
        self.results, self.displaced, self.remarks = [], [], []
        if not self._validate_setup():
            return False
        target_mismatched = self._target_mismatched()
        tweens = self._tweens()
        valid = self._matching(tweens)
        invalid = [tween for tween in tweens if tween not in valid]
        self.logger.info(f"Found {len(valid)} valid and {len(invalid)} invalid tweens")

        if apply_valid_only and valid:
            self.apply_tweens(valid)
        if delete_mismatched and invalid:
            deleted = self.HOST.delete([tween.obj for tween in invalid])
            self.logger.info(f"Deleted {len(deleted)} mismatched meshes")
        if delete_mismatched and target_mismatched:
            self._cleanup_target_mesh()
        self.results = self.results + [
            (tween, TweenStatus.ERROR)
            for tween in invalid
            if self.HOST.find(tween.obj) is not None
        ]
        self._say_unapplied()
        return True

    @_BlendshapeAnimatorInternal._one_step("Recover Animation")
    def recover_animation(self) -> bool:
        """Key a morph that lost its keys again: over the range its tweens made
        at frames remember (:meth:`remembered_range`), else over the default one.

        Returns:
            True with keys on the morph, new or its own. That the new ones are the
            default's, or may be frames off, is logged.
        """
        if not self._validate_setup():
            return False
        keyed = self.frame_range()
        if keyed:
            self.logger.info(f"Animation already exists ({keyed[0]} to {keyed[1]})")
            return True
        remembered = self.remembered_range()
        start, end, off = remembered or (
            self.DEFAULT_START_FRAME,
            self.DEFAULT_END_FRAME,
            0,
        )
        try:
            self.HOST.set_keys(self._setup, start, end)
        except RuntimeError as e:
            self.logger.error(f"Failed to recover animation: {e}")
            return False
        if self.frame_range() is None:
            self.logger.error("Failed to recover animation: the morph took no keys")
            return False
        if remembered is None:
            self.logger.warning(
                f"Keyed over the default range, {start} to {end}: no two tweens made "
                "at frames say what it was"
            )
        elif off:
            self.logger.warning(
                f"Keyed again: {start} to {end}, either up to {off} frame(s) off, for "
                "the tweens that say so stand close together"
            )
        else:
            self.logger.info(f"Animation keyed again: {start} to {end}")
        return True

    # ------------------------------------------------------------------ export
    @_BlendshapeAnimatorInternal._one_step("Finalize for Export")
    def finalize_for_export(
        self,
        cleanup_scene: bool = True,
        delete_construction_history: bool = True,
        hide_target_mesh: bool = True,
        delete_inbetween_meshes: bool = True,
    ) -> bool:
        """Apply every edit, then leave the scene with the base and its morph.

        A tween the morph does not have the shape of stays, in view and named
        (:attr:`unapplied`), and so does such a target (:attr:`target_differs`). The
        tween that counts at another's weight stays with it: were it gone, the next
        apply would put the other's shape over it. One that is in the morph and cannot be
        put away stays too, named in :attr:`left_in_view`. One whose morph is a guess is
        hidden, never deleted, and named in :attr:`kept`: a wrong guess costs no sculpt.

        Parameters:
            cleanup_scene: Put the target and the tweens away, as the last two
                say; off, both stay as they are.
            delete_construction_history: Clean the base's history, the morph
                and its keys left, where the host keeps one.
            hide_target_mesh: Hide the target.
            delete_inbetween_meshes: Delete this setup's tweens that applied;
                off, they are hidden.

        Returns:
            True with the target's shape and every tween's in the morph; False when
            one's is not, the morph itself plays wrong, or without a setup.
        """
        self.results, self.left_in_view, self.kept = [], [], []
        if not self._validate_setup():
            return False
        results = self.apply_tweens()
        target_stays = self._target_stays()
        whole = not (self.unapplied or target_stays or self.flaw)

        if cleanup_scene:
            target = self._target()
            if hide_target_mesh and target is not None:
                if not self._show(target, target_stays) and not target_stays:
                    self.left_in_view.append(self.target_mesh)
            unapplied = [tween.obj for tween, _status in self.unapplied]
            still_open = BlendshapeTween.among(unapplied, self.HOST, [self._setup])
            open_weights = {tween.weight for tween, _setup in still_open}
            meshes = [
                tween.obj
                for tween, status in results
                if status is TweenStatus.APPLIED and tween.weight not in open_weights
            ]
            going, hidden = [], meshes
            if delete_inbetween_meshes:
                guessed = [obj for obj, _why in self.HOST.guesses(self._setup)]
                going = [mesh for mesh in meshes if mesh not in guessed]
                hidden = [mesh for mesh in meshes if mesh in guessed]
                self.kept = [self.HOST.name(mesh) for mesh in hidden]
                deleted = self.HOST.delete(going)
                self.logger.info(f"  Deleted {len(deleted)} in-between mesh objects")
            stay = [mesh for mesh in going if self.HOST.find(mesh) is not None]
            stay += [mesh for mesh in hidden if not self._show(mesh, False)]
            self.left_in_view += [self.HOST.name(mesh) for mesh in stay]
            for tween, _status in self.unapplied:
                self._show(tween.obj, True)
        if delete_construction_history:
            self.HOST.clean_history(self._setup)
        try:
            self.HOST.try_weight(self._setup, 0.5)
        except RuntimeError as e:
            self.logger.warning(f"  The morph could not be set: {e}")

        self._say_unapplied()
        if self.kept:
            self.logger.warning(
                f"Kept, hidden: {', '.join(self.kept)}. That they are of '{self.blendshape}' "
                "is a guess: play it to check. If they are another morph's, that one has not "
                "their shapes, and the meshes are the only copies for it"
            )
        if self.left_in_view:
            self.logger.warning(f"Still in view: {', '.join(self.left_in_view)}")
        self.logger.info(
            f"=== {'EXPORT READY' if whole else 'EXPORT NOT WHOLE'} === "
            f"{self.base_mesh}, {self.blendshape}: "
            f"{len(self.HOST.keys(self._setup))} keys"
        )
        return whole

    @_BlendshapeAnimatorInternal._one_step("Remove Target Mesh")
    def remove_target_for_export(self) -> bool:
        """Delete the target mesh, once the morph holds its shape: one it does not
        stays (logged).

        Returns:
            True with no target left in the scene.
        """
        if not self._validate_setup():
            return False
        target = self._target()
        if target is not None:
            if self._target_stays():
                return False
            if not self.HOST.delete([target]):
                return False
            self.logger.info("Target mesh removed: the morph and its keys stay")
        return True
